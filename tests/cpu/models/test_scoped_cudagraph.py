"""CPU unit tests for scoped per-layer CUDA graph gating, env flags, and packed-sequence memo."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.models.attention import backend_setup
from halo.models.scoped_cudagraph import (
    DEFAULT_SCOPED_CUDA_GRAPH_MAX_TOKENS,
    ScopedGraphGroup,
    _collect_param_slots,
    _swap_params,
    _view,
    attach_scoped_graph_group,
    device_supports_scoped_cuda_graphs,
    reset_scoped_graphs,
    run_scoped_graph_region,
    scoped_cuda_graphs_enabled,
    scoped_graph_stats,
    submodules_graph_eligible,
)


def test_env_kill_switch_and_rank_uniform_registration(monkeypatch):
    monkeypatch.delenv("HALO_SCOPED_CUDA_GRAPHS", raising=False)
    assert scoped_cuda_graphs_enabled() is True
    assert rank_uniform_settings()["HALO_SCOPED_CUDA_GRAPHS"] is True

    monkeypatch.setenv("HALO_SCOPED_CUDA_GRAPHS", "0")
    assert scoped_cuda_graphs_enabled() is False
    assert rank_uniform_settings()["HALO_SCOPED_CUDA_GRAPHS"] is False


@pytest.mark.parametrize(
    ("cap", "expected"),
    [
        ((9, 0), True),
        ((10, 0), True),
        ((10, 3), True),
        ((12, 0), False),
        ((12, 1), False),
        ((8, 0), False),
        ((11, 0), False),
    ],
)
def test_architecture_capability_gate(monkeypatch, cap, expected):
    monkeypatch.setattr("halo.models.scoped_cudagraph.device_capability", lambda _dev: cap)
    assert device_supports_scoped_cuda_graphs(torch.device("cuda", 0)) is expected
    assert device_supports_scoped_cuda_graphs(torch.device("cpu")) is False


def test_independent_storage_view_isolates_version_counters():
    buf = torch.zeros(8, dtype=torch.float32)
    reader = _view(buf, 2, torch.Size((2, 2))).requires_grad_(True)
    writer = _view(buf, 2, torch.Size((2, 2)))

    assert reader.data_ptr() == writer.data_ptr()
    v_before = reader._version
    with torch.no_grad():
        writer.fill_(3.0)
    assert reader._version == v_before
    assert torch.all(reader == 3.0)


def test_collect_and_swap_params_restores_on_exception():
    mod = nn.Linear(4, 4, bias=True)
    orig_w, orig_b = mod.weight, mod.bias
    slots, params = _collect_param_slots((mod,))
    assert len(slots) == 2
    assert params == [orig_w, orig_b]

    repl = [torch.zeros_like(orig_w), torch.zeros_like(orig_b)]
    with pytest.raises(RuntimeError, match="boom"), _swap_params(slots, repl):
        assert mod.weight is repl[0]
        assert mod.bias is repl[1]
        raise RuntimeError("boom")

    assert mod.weight is orig_w
    assert mod.bias is orig_b


def test_submodule_hook_and_dropout_eligibility():
    lin = nn.Linear(4, 4)
    assert submodules_graph_eligible((lin,)) is True

    # Active dropout disables capture; eval mode allows it.
    drop = nn.Dropout(p=0.1)
    drop.train()
    assert submodules_graph_eligible((lin, drop)) is False
    drop.eval()
    assert submodules_graph_eligible((lin, drop)) is True

    # Plain user forward hook disables capture unless it is a transformers OutputRecorder on an allowed module.
    def user_hook(_m, _inp, _out):
        return None

    h = lin.register_forward_hook(user_hook)
    try:
        assert submodules_graph_eligible((lin,)) is False
        assert submodules_graph_eligible((lin,), allowed_forward_hook_modules=(lin,)) is False
    finally:
        h.remove()

    def fake_recorder(_m, _inp, _out):
        return None

    fake_recorder.__module__ = "transformers.utils.output_capturing"
    h2 = lin.register_forward_hook(fake_recorder)
    try:
        assert submodules_graph_eligible((lin,)) is False
        assert submodules_graph_eligible((lin,), allowed_forward_hook_modules=(lin,)) is True
    finally:
        h2.remove()


def test_group_attachment_stats_and_reset():
    model = nn.Module()
    layers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
    model.layers = layers
    group = attach_scoped_graph_group(model, list(layers))
    assert isinstance(group, ScopedGraphGroup)
    group.capture_count = 2
    group.replay_count = 10
    assert scoped_graph_stats(model)["capture_count"] == 2
    reset_scoped_graphs(model)
    assert scoped_graph_stats(model)["capture_count"] == 0


def test_run_scoped_graph_region_gates_out_cpu_and_gc():
    layer = nn.Linear(4, 4)
    x = torch.randn(1, 8, 4, requires_grad=True)
    assert (
        run_scoped_graph_region(
            layer=layer,
            shape_key=(1, 8),
            num_tokens=8,
            batch_size=1,
            inputs=(x,),
            submodules=(layer,),
            region_fn=lambda t: (layer(t),),
        )
        is None
    )
    assert DEFAULT_SCOPED_CUDA_GRAPH_MAX_TOKENS == 4096


def test_packed_sequence_memo_caches_per_tensor_version(monkeypatch):
    calls = {"n": 0}

    def fake_is_packed(pos_ids, batch_size):
        calls["n"] += 1
        return bool((pos_ids[0, 1:] < pos_ids[0, :-1]).any())

    monkeypatch.setattr(backend_setup.flash_utils, "_is_packed_sequence", fake_is_packed)
    backend_setup.patch_transformers_flash_packed_memo()

    pos = torch.arange(8, dtype=torch.long).unsqueeze(0)
    assert backend_setup.is_position_ids_packed(pos, 1) is False
    assert backend_setup.is_position_ids_packed(pos, 1) is False
    assert backend_setup.flash_utils._is_packed_sequence(pos, 1) is False
    assert calls["n"] == 1

    # In-place mutation bumps _version and invalidates the memo.
    pos[0, 4:] = torch.arange(4, dtype=torch.long)
    assert backend_setup.is_position_ids_packed(pos, 1) is True
    assert backend_setup.flash_utils._is_packed_sequence(pos, 1) is True
    assert calls["n"] == 2
    assert backend_setup.is_position_ids_packed(pos, 2) is False
    assert backend_setup.is_position_ids_packed(None, 1) is False
