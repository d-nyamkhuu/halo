#!/usr/bin/env python
"""Single-RPC streamed packed broadcast, overlapped async open, and persistent direct HTTP session on vLLM."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from halo.weight_sync.clients import base as client_base
from halo.weight_sync.clients import vllm as vllm_mod
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.transport import bounded_waits as bw_mod
from halo.weight_sync.transport import packed_broadcast as pb_mod
from halo.weight_sync.transport.packed_broadcast import (
    PackedBroadcastStream,
    pack_tensors,
    resolve_packed_buffer_bytes,
    resolve_packed_num_buffers,
)
from tests.common.fake_engines import FakeVLLMServer
from tests.common.weight_sync import push


class _RecordingCommunicator:
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.aborted = False
        self.broadcasts: list[torch.Tensor] = []

    def abort(self) -> None:
        self.aborted = True

    def broadcast(self, tensor: torch.Tensor) -> None:
        if self.aborted:
            raise RuntimeError("Communicator was aborted")
        self.broadcasts.append(tensor.clone())


@pytest.fixture
def server():
    fake = FakeVLLMServer()
    yield fake
    fake.close()


def _make_client(server: FakeVLLMServer) -> tuple[VLLMWeightSyncClient, _RecordingCommunicator]:
    client = VLLMWeightSyncClient(base_url=server.url, connection_timeout=5.0)
    comm = _RecordingCommunicator("cpu")
    client._transport = comm
    client._sync_device = torch.device("cpu")
    return client, comm


def test_packed_broadcast_stream_matches_pack_tensors_boundaries():
    """Incremental streaming must cut buffers at the exact same strict-``>`` byte boundary as ``pack_tensors`` and
    vLLM's ``packed_nccl_broadcast_consumer``."""
    tensors = [
        torch.arange(64, dtype=torch.bfloat16),  # 128 B
        torch.arange(64, 192, dtype=torch.bfloat16),  # 256 B (total 384 > 256 -> flush buf 0)
        torch.arange(192, 448, dtype=torch.bfloat16),  # 512 B (single tensor > 256 -> flush buf 1)
        torch.arange(448, 512, dtype=torch.bfloat16),  # 128 B (tail -> flush buf 2 on finish)
    ]
    expected = pack_tensors(tensors, buffer_size_bytes=256)

    comm = _RecordingCommunicator("cpu")
    stream = PackedBroadcastStream(comm, [], buffer_size_bytes=256)
    flushed = [stream.add(t) for t in tensors]
    assert flushed == [False, True, True, False]
    assert stream.finish() == len(expected)
    assert len(comm.broadcasts) == len(expected)
    for got, ref in zip(comm.broadcasts, expected, strict=True):
        assert torch.equal(got, ref)


def test_second_sync_streams_all_params_in_one_update_weights_rpc(server, monkeypatch):
    """Sync 1 runs chunked and learns the schema; Sync 2+ declares the whole model in ONE ``/update_weights`` RPC,
    overlaps ``begin_weight_update``, and streams identical packed bytes."""
    budget = 256
    monkeypatch.setattr(client_base, "WEIGHT_SYNC_CHUNK_BYTES", budget)
    monkeypatch.setattr(vllm_mod, "PACKED_BUFFER_BYTES", budget)
    monkeypatch.setattr(pb_mod, "PACKED_BUFFER_BYTES", budget)
    monkeypatch.setattr(
        vllm_mod, "broadcast_packed", lambda bufs, group, streams, ready: [group.broadcast(b) for b in bufs]
    )

    client, comm = _make_client(server)
    params = [
        ("layers.0.weight", torch.arange(100, dtype=torch.bfloat16)),  # 200 B
        ("layers.1.weight", torch.arange(100, 200, dtype=torch.bfloat16)),  # 200 B
        ("layers.2.weight", torch.arange(200, 300, dtype=torch.bfloat16)),  # 200 B
        ("layers.3.weight", torch.arange(300, 350, dtype=torch.bfloat16)),  # 100 B
    ]

    # Sync 1: chunked (4 params of 200+200+200+100 B at 256 B budget -> multiple /update_weights calls)
    push(client, params)
    sync1_updates = server.count("POST /update_weights")
    assert sync1_updates > 1
    assert client.can_stream_update

    # Sync 2: overlapped begin_weight_update + single /update_weights RPC
    comm.broadcasts.clear()
    before_updates = server.count("POST /update_weights")
    client.begin_weight_update()
    push(client, params)

    assert server.count("POST /update_weights") - before_updates == 1
    update_info = server.bodies["/update_weights"]["update_info"]
    assert update_info["names"] == [name for name, _ in params]
    expected = pack_tensors([tensor for _, tensor in params], buffer_size_bytes=budget)
    assert len(comm.broadcasts) == len(expected)
    for got, ref in zip(comm.broadcasts, expected, strict=True):
        assert torch.equal(got, ref)
    assert server.paused is False
    assert server.update_open is False


def test_schema_mismatch_before_declare_falls_back_to_chunked(server, monkeypatch):
    budget = 256
    monkeypatch.setattr(client_base, "WEIGHT_SYNC_CHUNK_BYTES", budget)
    monkeypatch.setattr(vllm_mod, "PACKED_BUFFER_BYTES", budget)
    monkeypatch.setattr(pb_mod, "PACKED_BUFFER_BYTES", budget)
    monkeypatch.setattr(
        vllm_mod, "broadcast_packed", lambda bufs, group, streams, ready: [group.broadcast(b) for b in bufs]
    )

    client, _ = _make_client(server)
    params = [
        ("a", torch.zeros(100, dtype=torch.bfloat16)),
        ("b", torch.zeros(100, dtype=torch.bfloat16)),
        ("c", torch.zeros(100, dtype=torch.bfloat16)),
    ]
    push(client, params)
    assert client.can_stream_update

    before = server.count("POST /update_weights")
    push(
        client, [("different", torch.zeros(100, dtype=torch.bfloat16)), ("b", torch.zeros(100, dtype=torch.bfloat16))]
    )
    assert server.count("POST /update_weights") - before == 2
    assert client.can_stream_update
    assert client._stream_schema.update_info["names"] == ["different", "b"]
    assert server.paused is False


def test_abort_after_begin_weight_update_resumes_server(server, monkeypatch):
    budget = 256
    monkeypatch.setattr(client_base, "WEIGHT_SYNC_CHUNK_BYTES", budget)
    monkeypatch.setattr(vllm_mod, "PACKED_BUFFER_BYTES", budget)
    monkeypatch.setattr(pb_mod, "PACKED_BUFFER_BYTES", budget)
    monkeypatch.setattr(
        vllm_mod, "broadcast_packed", lambda bufs, group, streams, ready: [group.broadcast(b) for b in bufs]
    )

    client, _ = _make_client(server)
    params = [("a", torch.zeros(100, dtype=torch.bfloat16)), ("b", torch.zeros(100, dtype=torch.bfloat16))]
    push(client, params)
    assert client.can_stream_update

    client.begin_weight_update()
    client.abort_weight_update()
    assert server.paused is False
    assert server.update_open is False
    assert client._unusable_reason is None


def test_server_error_during_streamed_update_marks_client_unusable(server, monkeypatch):
    budget = 256
    monkeypatch.setattr(client_base, "WEIGHT_SYNC_CHUNK_BYTES", budget)
    monkeypatch.setattr(vllm_mod, "PACKED_BUFFER_BYTES", budget)
    monkeypatch.setattr(pb_mod, "PACKED_BUFFER_BYTES", budget)
    monkeypatch.setattr(
        vllm_mod, "broadcast_packed", lambda bufs, group, streams, ready: [group.broadcast(b) for b in bufs]
    )

    client, comm = _make_client(server)
    params = [("a", torch.zeros(100, dtype=torch.bfloat16)), ("b", torch.zeros(100, dtype=torch.bfloat16))]
    push(client, params)
    assert client.can_stream_update

    server.status["/update_weights"] = 500
    with pytest.raises(Exception, match="500"):
        push(client, params)

    assert comm.aborted is True
    assert client._unusable_reason is not None
    assert server.paused is True


def test_fp8_schema_stays_on_chunked_path(server, monkeypatch):
    budget = 64
    monkeypatch.setattr(client_base, "WEIGHT_SYNC_CHUNK_BYTES", budget)
    monkeypatch.setattr(vllm_mod, "PACKED_BUFFER_BYTES", budget)
    monkeypatch.setattr(pb_mod, "PACKED_BUFFER_BYTES", budget)
    monkeypatch.setattr(
        vllm_mod, "broadcast_packed", lambda bufs, group, streams, ready: [group.broadcast(b) for b in bufs]
    )

    client, _ = _make_client(server)
    params = [
        ("layer.0.weight", torch.zeros((16, 16), dtype=torch.float8_e4m3fn)),
        ("layer.0.weight_scale_inv", torch.ones((1, 1), dtype=torch.float32)),
    ]
    push(client, params)
    assert not client.can_stream_update


def test_packed_buffer_env_knobs(monkeypatch):
    monkeypatch.delenv("HALO_WEIGHT_SYNC_PACKED_BUFFER_MB", raising=False)
    monkeypatch.delenv("HALO_WEIGHT_SYNC_PACKED_NUM_BUFFERS", raising=False)
    assert resolve_packed_buffer_bytes(1024 * 1024) == 1024 * 1024
    assert resolve_packed_num_buffers(2) == 2

    monkeypatch.setenv("HALO_WEIGHT_SYNC_PACKED_BUFFER_MB", "256")
    monkeypatch.setenv("HALO_WEIGHT_SYNC_PACKED_NUM_BUFFERS", "4")
    assert resolve_packed_buffer_bytes() == 256 * 1024 * 1024
    assert resolve_packed_num_buffers() == 4

    # Zero or invalid values fall back to the caller/default values via env_non_negative_int.
    monkeypatch.setenv("HALO_WEIGHT_SYNC_PACKED_BUFFER_MB", "0")
    assert resolve_packed_buffer_bytes(512 * 1024) == 512 * 1024

    monkeypatch.setenv("HALO_WEIGHT_SYNC_PACKED_NUM_BUFFERS", "bad")
    assert resolve_packed_num_buffers(3) == 3


def test_stream_kill_switch_keeps_every_sync_chunked(server, monkeypatch):
    """``HALO_WEIGHT_SYNC_STREAM=0`` never adopts a schema, so sync 2 goes out chunked like sync 1."""
    monkeypatch.setenv("HALO_WEIGHT_SYNC_STREAM", "0")
    budget = 256
    monkeypatch.setattr(client_base, "WEIGHT_SYNC_CHUNK_BYTES", budget)
    monkeypatch.setattr(vllm_mod, "PACKED_BUFFER_BYTES", budget)
    monkeypatch.setattr(pb_mod, "PACKED_BUFFER_BYTES", budget)
    monkeypatch.setattr(
        vllm_mod, "broadcast_packed", lambda bufs, group, streams, ready: [group.broadcast(b) for b in bufs]
    )
    client, _ = _make_client(server)
    params = [(f"layers.{i}.weight", torch.arange(100 * i, 100 * i + 100, dtype=torch.bfloat16)) for i in range(4)]

    push(client, params)
    sync1_updates = server.count("POST /update_weights")
    assert not client.can_stream_update
    client.begin_weight_update()
    push(client, params)

    assert server.count("POST /update_weights") - sync1_updates == sync1_updates


def test_stream_sync_timeout_scales_with_buffers_and_honors_override(monkeypatch):
    monkeypatch.delenv("HALO_WEIGHT_SYNC_STREAM_TIMEOUT_SECONDS", raising=False)
    update_info = {
        "names": ["a", "b"],
        "dtype_names": ["bfloat16", "float32"],
        "shapes": [[256], [256]],  # 512 B + 1024 B = 1536 B
    }
    assert bw_mod.expected_packed_buffers(update_info, 512) == 3
    assert bw_mod.stream_sync_timeout_s(3, base_timeout_s=600.0) == 1800.0
    assert bw_mod.stream_sync_timeout_s(0, base_timeout_s=600.0) == 600.0

    monkeypatch.setenv("HALO_WEIGHT_SYNC_STREAM_TIMEOUT_SECONDS", "900")
    assert bw_mod.stream_sync_timeout_s(10, base_timeout_s=600.0) == 900.0


def test_packed_buffer_scales_on_small_gpu_and_clones_sliced_storage(monkeypatch):
    monkeypatch.delenv("HALO_WEIGHT_SYNC_PACKED_BUFFER_MB", raising=False)
    for mem_gib, expected_mib in ((16, 256), (24, 256), (32, 512), (48, 512), (80, 1024), (141, 1024)):
        props = SimpleNamespace(total_memory=mem_gib * 1024**3)
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "get_device_properties", return_value=props),
        ):
            assert resolve_packed_buffer_bytes() == expected_mib << 20
            assert resolve_packed_buffer_bytes(pb_mod.PACKED_BUFFER_BYTES) == expected_mib << 20
            # Explicit custom default_bytes (e.g. unit-test budget) is preserved verbatim.
            assert resolve_packed_buffer_bytes(4096) == 4096

    # Single-tensor flush of a contiguous slice into a larger parent storage must clone so the parent isn't pinned.
    sent: list[torch.Tensor] = []

    class _CaptureGroup:
        def broadcast(self, buf: torch.Tensor) -> None:
            sent.append(buf)

        def abort(self) -> None:
            pass

    parent = torch.arange(1024, dtype=torch.float32)
    view_slice = parent[:16]
    assert view_slice.is_contiguous()
    assert view_slice.untyped_storage().nbytes() > view_slice.nbytes

    stream = pb_mod.PackedBroadcastStream(_CaptureGroup(), [], buffer_size_bytes=1024 * 1024)
    stream.add(view_slice, owned=True)
    stream.finish()
    assert len(sent) == 1
    assert sent[0].untyped_storage().nbytes() == view_slice.nbytes
    assert sent[0].untyped_storage().data_ptr() != parent.untyped_storage().data_ptr()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
