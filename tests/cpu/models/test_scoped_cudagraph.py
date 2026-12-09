"""CPU unit tests for scoped per-layer CUDA graph gating, C1/M3 fallbacks, wire pad, and packed memo."""

from __future__ import annotations

import contextlib

import pytest
import torch
import torch.nn as nn

from halo.distributed.expert_parallel.deepep.dispatcher import _WirePad
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.models.attention import backend_setup
from halo.models.scoped_cudagraph import (
    DEFAULT_SCOPED_CUDA_GRAPH_MAX_TOKENS,
    _collect_param_slots,
    _scan_submodules,
    _swap_params,
    _view,
    attach_scoped_graph_group,
    device_supports_scoped_cuda_graphs,
    run_scoped_graph_region,
    scoped_cuda_graphs_enabled,
)


def _install_mock_cuda_graph(monkeypatch, *, mem_info=(16 * 2**30, 80 * 2**30), fail_end_on_call=None):
    """Patch ``torch.cuda`` stream/graph APIs so ``run_scoped_graph_region`` runs on CPU tensors."""
    state = {"begin": 0, "end": 0, "replay": 0, "mem_calls": 0}

    class _FakeStream:
        def __init__(self, device=None):
            self.device = device

        def wait_stream(self, _other):
            pass

        def synchronize(self):
            pass

    class _FakeGraph:
        def capture_begin(self, pool=None, capture_error_mode=None):
            state["begin"] += 1

        def capture_end(self):
            state["end"] += 1
            if fail_end_on_call is not None and state["end"] == fail_end_on_call:
                raise RuntimeError("mock cudaErrorStreamCaptureInvalidated")

        def replay(self):
            state["replay"] += 1

    def _mem_get_info(_device=None):
        state["mem_calls"] += 1
        return mem_info() if callable(mem_info) else mem_info

    monkeypatch.setattr("halo.models.scoped_cudagraph.device_supports_scoped_cuda_graphs", lambda _d: True)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _FakeStream(device))
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: ("mock_pool", 1))
    monkeypatch.setattr(torch.cuda, "mem_get_info", _mem_get_info)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    return state


def test_env_kill_switch_and_rank_uniform_registration(monkeypatch):
    monkeypatch.delenv("HALO_SCOPED_CUDA_GRAPHS", raising=False)
    assert scoped_cuda_graphs_enabled() is True
    assert rank_uniform_settings()["HALO_SCOPED_CUDA_GRAPHS"] is True

    monkeypatch.setenv("HALO_SCOPED_CUDA_GRAPHS", "0")
    assert scoped_cuda_graphs_enabled() is False
    assert rank_uniform_settings()["HALO_SCOPED_CUDA_GRAPHS"] is False


@pytest.mark.parametrize(
    ("cap", "expected"),
    [((9, 0), True), ((10, 0), True), ((10, 3), True), ((12, 0), False), ((12, 1), False), ((8, 0), False)],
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
    assert len(slots) == 2 and params == [orig_w, orig_b]

    repl = [torch.zeros_like(orig_w), torch.zeros_like(orig_b)]
    with pytest.raises(RuntimeError, match="boom"), _swap_params(slots, repl):
        assert mod.weight is repl[0] and mod.bias is repl[1]
        raise RuntimeError("boom")
    assert mod.weight is orig_w and mod.bias is orig_b


def test_submodule_hook_and_dropout_eligibility():
    lin = nn.Linear(4, 4)
    assert _scan_submodules((lin,)) is True

    drop = nn.Dropout(p=0.1)
    drop.train()
    assert _scan_submodules((lin, drop)) is False
    drop.eval()
    assert _scan_submodules((lin, drop)) is True

    h = lin.register_forward_hook(lambda _m, _i, _o: None)
    try:
        assert _scan_submodules((lin,)) is False
        assert _scan_submodules((lin,), allowed=(lin,)) is False
    finally:
        h.remove()

    def fake_recorder(_m, _inp, _out):
        return None

    fake_recorder.__module__ = "transformers.utils.output_capturing"
    h2 = lin.register_forward_hook(fake_recorder)
    try:
        assert _scan_submodules((lin,)) is False
        assert _scan_submodules((lin,), allowed=(lin,)) is True
    finally:
        h2.remove()


def test_run_scoped_graph_region_gates_out_cpu():
    layer = nn.Linear(4, 4)
    attach_scoped_graph_group(layer, (layer,))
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


def test_c1_backward_capture_failure_falls_back_to_exact_eager_grads(monkeypatch):
    """Inject a mid-backward capture failure on layer 1 of a 2-layer stack; assert capture_end runs,
    group disables and frees pools, both layers finish eagerly with reference-identical grads."""
    state = _install_mock_cuda_graph(monkeypatch)
    torch.manual_seed(0)
    layers = nn.ModuleList([nn.Sequential(nn.Linear(4, 4), nn.SiLU(), nn.Linear(4, 4)) for _ in range(2)])
    ref = nn.ModuleList([nn.Sequential(nn.Linear(4, 4), nn.SiLU(), nn.Linear(4, 4)) for _ in range(2)])
    ref.load_state_dict(layers.state_dict())
    group = attach_scoped_graph_group(layers, list(layers))

    fail_bwd = {"armed": False}

    class _BoomInBwd(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x

        @staticmethod
        def backward(ctx, grad_out):
            if fail_bwd["armed"] and state["begin"] > state["end"]:
                fail_bwd["armed"] = False
                raise ValueError("simulated CuTe-DSL backward capture failure")
            return grad_out

    def _run_two_layers(x):
        h = x
        for idx, layer in enumerate(layers):
            out = run_scoped_graph_region(
                layer=layer,
                shape_key=(h.shape, h.dtype),
                num_tokens=4,
                batch_size=1,
                inputs=(h,),
                submodules=(layer,),
                region_fn=lambda t, m=layer, i=idx: (m[2](m[1](_BoomInBwd.apply(m[0](t)))) if i == 1 else m(t),),
                warmup_eager_calls=0,
            )
            h = out[0] if out is not None else layer(h)
        return h

    x_g = torch.randn(1, 4, 4, requires_grad=True)
    x_e = x_g.detach().clone().requires_grad_(True)
    fail_bwd["armed"] = True
    loss_g = _run_two_layers(x_g).pow(2).sum()
    loss_g.backward()

    loss_e = ref[1](ref[0](x_e)).pow(2).sum()
    loss_e.backward()

    assert group.disabled is True
    assert group.disable_reason == "bwd_capture_failed"
    assert state["begin"] == state["end"], "capture_end must match capture_begin in finally"
    assert len(group.regions) == 0 and group.pool is None and group.capture_stream is None
    assert torch.allclose(x_g.grad, x_e.grad, atol=1e-6, rtol=1e-6)
    for pg, pe in zip(layers.parameters(), ref.parameters(), strict=True):
        assert torch.allclose(pg.grad, pe.grad, atol=1e-6, rtol=1e-6)

    # Next step stays pure eager (no further capture attempts).
    begins_after = state["begin"]
    layers.zero_grad()
    x2 = torch.randn(1, 4, 4, requires_grad=True)
    _run_two_layers(x2).sum().backward()
    assert state["begin"] == begins_after


def test_c1_forward_non_runtime_error_disables_and_unwinds_earlier_layer(monkeypatch):
    """A non-RuntimeError (ValueError) in layer 1 forward capture disables the group cleanly and
    lets layer 0's pending _CaptureBwdScopedRegion compute exact eager grads without capturing."""
    state = _install_mock_cuda_graph(monkeypatch)
    torch.manual_seed(1)
    layers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
    ref = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
    ref.load_state_dict(layers.state_dict())
    group = attach_scoped_graph_group(layers, list(layers))

    def _run_two(x):
        h = x
        for idx, layer in enumerate(layers):

            def _fn(t, m=layer, i=idx):
                if i == 1:
                    raise ValueError("DSL compile error in forward capture")
                return (m(t),)

            out = run_scoped_graph_region(
                layer=layer,
                shape_key=(h.shape, h.dtype),
                num_tokens=4,
                batch_size=1,
                inputs=(h,),
                submodules=(layer,),
                region_fn=_fn,
                warmup_eager_calls=0,
            )
            h = out[0] if out is not None else layer(h)
        return h

    x_g = torch.randn(1, 4, 4, requires_grad=True)
    x_e = x_g.detach().clone().requires_grad_(True)
    _run_two(x_g).pow(2).sum().backward()
    ref[1](ref[0](x_e)).pow(2).sum().backward()

    assert group.disabled is True and group.disable_reason == "capture_failed"
    assert len(group.regions) == 0 and group.capture_count == 0
    assert state["begin"] == state["end"]
    assert torch.allclose(x_g.grad, x_e.grad, atol=1e-6, rtol=1e-6)
    for pg, pe in zip(layers.parameters(), ref.parameters(), strict=True):
        assert torch.allclose(pg.grad, pe.grad, atol=1e-6, rtol=1e-6)


def test_m3_low_memory_headroom_decides_once_and_disables(monkeypatch):
    """Low memory headroom disables the group on first check and never re-probes on later steps."""
    calls = {"n": 0}

    def _mem():
        calls["n"] += 1
        return (512 * 2**20, 80 * 2**30) if calls["n"] == 1 else (40 * 2**30, 80 * 2**30)

    state = _install_mock_cuda_graph(monkeypatch, mem_info=_mem)
    layer = nn.Linear(4, 4)
    group = attach_scoped_graph_group(layer, (layer,))
    x = torch.randn(1, 4, 4, requires_grad=True)
    for _ in range(3):
        out = run_scoped_graph_region(
            layer=layer,
            shape_key=(x.shape, x.dtype),
            num_tokens=4,
            batch_size=1,
            inputs=(x,),
            submodules=(layer,),
            region_fn=lambda t: (layer(t),),
            warmup_eager_calls=0,
        )
        assert out is None
    assert group.disabled is True and group.disable_reason == "low_memory_headroom"
    assert state["mem_calls"] == 1 and state["begin"] == 0


def test_wire_pad_autograd_roundtrip():
    class _StubBackend:
        def pad_wire(self, t):
            out = t.new_zeros((t.shape[0], 16))
            out[:, : t.shape[-1]] = t
            return out

    x = torch.randn(3, 10, requires_grad=True)
    padded = _WirePad.apply(x, _StubBackend())
    assert padded.shape == (3, 16)
    assert torch.equal(padded[:, :10], x)
    assert torch.all(padded[:, 10:] == 0)
    grad_out = torch.randn(3, 16)
    padded.backward(grad_out)
    assert torch.equal(x.grad, grad_out[:, :10])


def test_packed_sequence_memo_caches_per_tensor_version(monkeypatch):
    calls = {"n": 0}

    def fake_is_packed(pos_ids, batch_size):
        calls["n"] += 1
        return bool((pos_ids[0, 1:] < pos_ids[0, :-1]).any())

    monkeypatch.setattr(backend_setup, "_orig_is_packed_sequence", None)
    monkeypatch.setattr(backend_setup.flash_utils, "_is_packed_sequence", fake_is_packed)

    # Unpatched behavior still delegates to flash_utils._is_packed_sequence without recursion.
    pos_unpatched = torch.arange(8, dtype=torch.long).unsqueeze(0)
    assert backend_setup.is_position_ids_packed(pos_unpatched, 1) is False
    assert calls["n"] == 1

    backend_setup.patch_transformers_flash_packed_memo()

    pos = torch.arange(8, dtype=torch.long).unsqueeze(0)
    assert backend_setup.is_position_ids_packed(pos, 1) is False
    assert backend_setup.is_position_ids_packed(pos, 1) is False
    assert backend_setup.flash_utils._is_packed_sequence(pos, 1) is False
    assert calls["n"] == 2

    # Wrapping flash_utils._is_packed_sequence after the patch (e.g. test call counters) must not recurse.
    outer = {"n": 0}
    patched = backend_setup.flash_utils._is_packed_sequence

    def counted(*args, **kwargs):
        outer["n"] += 1
        return patched(*args, **kwargs)

    monkeypatch.setattr(backend_setup.flash_utils, "_is_packed_sequence", counted)
    assert backend_setup.flash_utils._is_packed_sequence(pos, 1) is False
    assert backend_setup.is_position_ids_packed(pos, 1) is False
    assert outer["n"] == 1 and calls["n"] == 2

    pos[0, 4:] = torch.arange(4, dtype=torch.long)
    assert backend_setup.is_position_ids_packed(pos, 1) is True
    assert backend_setup.flash_utils._is_packed_sequence(pos, 1) is True
    assert outer["n"] == 2 and calls["n"] == 3
    assert backend_setup.is_position_ids_packed(pos, 2) is False
    assert backend_setup.is_position_ids_packed(None, 1) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
