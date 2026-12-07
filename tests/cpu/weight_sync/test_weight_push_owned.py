"""CPU tests verifying ownership transfer (``owned=True``) for fresh weight-push tensors and copy safety for live ones."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import halo.trainers.grpo.rollout.weight_push as wp
from halo.runtime.consensus import DeferredRankFailure
from halo.trainers.grpo.rollout.weight_push import _HubForwarder, gather_and_send_weights
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from tests.common.weight_sync import Wire, offline_client


class _TinyLinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 8, bias=True)
        self.register_buffer("scale_buf", torch.ones(8))


class _TrackingClient:
    """Records ``owned`` flags and runs the real ``VLLMWeightSyncClient`` snapshot buffer."""

    supports_owned = True

    def __init__(self):
        self.client = offline_client(VLLMWeightSyncClient)
        self.wire = Wire()
        self.wire.attach(self.client)
        self.records: dict[str, tuple[bool, int]] = {}

    def scope_co_load_groups(self, module_names) -> None:
        self.client.scope_co_load_groups(module_names)

    def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> None:
        self.records[name] = (owned, weights.data_ptr())
        self.client.update_named_param(name, weights, owned=owned)

    def finish_weight_update(self) -> None:
        self.client.finish_weight_update()

    def abort_weight_update(self) -> None:
        self.client.abort_weight_update()


def test_fresh_tensors_transfer_ownership_without_copy_while_live_aliases_clone():
    torch.manual_seed(0)
    model = _TinyLinearModel()
    tracker = _TrackingClient()
    guard = DeferredRankFailure("test")
    forwarder = _HubForwarder(tracker, model, {}, None, guard)

    # 1) Live parameter and a view of it must pass owned=False and be cloned into the snapshot buffer.
    live_param = model.proj.weight
    live_view = live_param.detach().view(-1)
    live_buf = model.scale_buf
    original_param = live_param.detach().clone()
    original_buf = live_buf.detach().clone()

    forwarder.send("proj.weight", live_param)
    forwarder.send("proj.weight_view", live_view)
    forwarder.send("scale_buf", live_buf)

    # 2) Freshly allocated tensor transfers ownership only when its producer proves that it made the allocation.
    fresh = (live_param.detach() + 0.5).contiguous()
    fresh_ptr = fresh.data_ptr()
    forwarder.send("proj.folded", fresh, owned=True)

    # 3) A small slice viewing a larger fresh allocation stays owned=False so it does not pin the parent block.
    parent = torch.randn(64, 64)
    small_owned = parent[:4].clone()
    slice_view = parent[:4]
    forwarder.send("proj.slice_view", slice_view)
    forwarder.send("proj.small_owned", small_owned, owned=True)

    # An external staging/scratch tensor is unknown to the forwarder. Its default send must snapshot before a
    # delayed receiver consumes it; ownership cannot be inferred from the absence of a model alias.
    external_staging = torch.randn(8, 8)
    original_staging = external_staging.clone()
    forwarder.send("external.staging", external_staging)

    assert tracker.records["proj.weight"][0] is False
    assert tracker.records["proj.weight_view"][0] is False
    assert tracker.records["scale_buf"][0] is False
    assert tracker.records["proj.slice_view"][0] is False
    assert tracker.records["proj.folded"][0] is True
    assert tracker.records["proj.small_owned"][0] is True
    assert tracker.records["external.staging"][0] is False

    buffered = dict(tracker.client._param_buffer)
    # Fresh contiguous tensor is reused in-place as its own snapshot (zero copy).
    assert buffered["proj.folded"].data_ptr() == fresh_ptr
    assert buffered["proj.small_owned"].data_ptr() == small_owned.data_ptr()
    # Live tensors were copied to separate storage.
    assert buffered["proj.weight"].data_ptr() != live_param.data_ptr()
    assert buffered["proj.weight_view"].data_ptr() != live_param.data_ptr()
    assert buffered["scale_buf"].data_ptr() != live_buf.data_ptr()
    assert buffered["external.staging"].data_ptr() != external_staging.data_ptr()

    # Simulate delayed receiver: mutate live model weights while snapshots are still buffered!
    with torch.no_grad():
        live_param.add_(100.0)
        live_buf.mul_(50.0)

    assert torch.equal(buffered["proj.weight"], original_param)
    assert torch.equal(buffered["proj.weight_view"], original_param.view(-1))
    assert torch.equal(buffered["scale_buf"], original_buf)
    external_staging.add_(100.0)
    assert torch.equal(buffered["external.staging"], original_staging)


def test_legacy_sender_without_owned_keyword_keeps_receiving_two_arguments():
    class _LegacyClient:
        def __init__(self):
            self.sent: list[tuple[str, torch.Tensor]] = []

        def update_named_param(self, name, weights):
            self.sent.append((name, weights))

    client = _LegacyClient()
    forwarder = _HubForwarder(client, _TinyLinearModel(), {}, None, DeferredRankFailure("test"))

    forwarder.send("legacy.weight", torch.ones(8, 8), owned=True)

    assert [name for name, _ in client.sent] == ["legacy.weight"]


def test_gather_and_send_weights_does_not_infer_ownership_from_an_arbitrary_materializer(monkeypatch):
    torch.manual_seed(3)
    model = _TinyLinearModel()
    tracker = _TrackingClient()
    snapshot_before = {name: p.detach().clone() for name, p in model.named_parameters()}

    # Plain unsharded model: live params alias model storage -> owned=False -> safe under concurrent step mutation.
    gather_and_send_weights(model, tracker)
    assert all(not owned for owned, _ in tracker.records.values())
    buffered = dict(tracker.client._param_buffer)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(7.0)
    for name, expected in snapshot_before.items():
        assert torch.equal(buffered[name], expected)

    # A materializer may return fresh storage, but the caller has not proved that it owns the result. The safe default
    # remains owned=False; known DTensor and fold producers pass their proof explicitly in production.
    tracker2 = _TrackingClient()
    orig_materialize = wp.materialize_dtensor

    def fake_materialize(tensor):
        return orig_materialize(tensor).detach().clone()

    monkeypatch.setattr(wp, "materialize_dtensor", fake_materialize)
    gather_and_send_weights(model, tracker2)
    assert tracker2.records and all(not owned for owned, _ in tracker2.records.values())
    for name, stored in tracker2.client._param_buffer:
        assert stored.data_ptr() != tracker2.records[name][1]


def test_non_forwarding_rank_waits_on_pending_gather_finish(monkeypatch):
    """T2-10 (F-46(2)): non-forwarding ranks must call pending.finish() so current_stream waits on _ready."""
    finished: list[str] = []

    class _Pending:
        def __init__(self, name: str):
            self.name = name

        def finish(self):
            finished.append(self.name)
            return {}

    class _FakeLayer:
        def __init__(self, name: str):
            self.name = name

        def start_gather_expert_state_dict(self, **kwargs):
            assert kwargs["retain"] is False
            return _Pending(self.name)

    monkeypatch.setenv("HALO_WEIGHT_SYNC_GATHER_AHEAD", "1")
    ep_layers = {f"layers.{i}": _FakeLayer(f"layers.{i}") for i in range(3)}
    guard = wp.DeferredRankFailure("test")
    wp._send_ep_expert_weights(ep_layers, forwarder=None, guard=guard)
    assert finished == ["layers.0", "layers.1", "layers.2"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
