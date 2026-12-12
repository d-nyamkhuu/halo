"""CPU unit tests for ``halo.models.attention.fa4_fast_dispatch`` capture, self-check, headroom, and guards."""

from __future__ import annotations

import inspect
import sys
import types
from typing import Any, NamedTuple

import pytest
import torch
from transformers import modeling_flash_attention_utils as flash_utils

from halo.models.attention import fa4_entry_points
from halo.models.attention import fa4_fast_dispatch as ffd
from halo.models.attention.backend_setup import install_fa4_varlen_softcap_refusal
from halo.models.attention.gpt_oss_sinks import install_fa4_trainable_sink_rescale


class _FakeAuxData(NamedTuple):
    tensors: Any
    scalars: Any


class _MiniCache:
    def __init__(self):
        self._d: dict = {}

    def __contains__(self, k):
        return k in self._d

    def __getitem__(self, k):
        return self._d[k]

    def __setitem__(self, k, v):
        self._d[k] = v


def _build_fake_fa4_interface(*, unrecorded_bwd_add: float = 0.0):
    """Minimal stand-in for ``flash_attn.cute.interface`` with TVM-FFI-style cached callables."""
    iface = types.ModuleType("flash_attn.cute.interface")
    counters = {"fwd_wrapper": 0, "bwd_wrapper": 0}

    def _fwd_kernel(q, k, v, out, lse, scale, cu_q, cu_k, w_left, w_right, sink, aux):
        s = float(scale if scale is not None else 1.0)
        val = (q + k + v) * s
        if sink is not None:
            val = val + sink.to(q.dtype).view(*((1,) * (q.ndim - 2)), -1, 1)
        out.copy_(val)
        if lse is not None:
            lse.fill_(s + (0.0 if w_left is None else float(w_left)))

    def _pre_kernel(out, dout, dpsum, lse, lse_log2, dq_accum):
        dpsum.fill_(1.0)
        lse_log2.copy_(lse)
        dq_accum.zero_()

    def _bwd_kernel(q, k, v, dout, lse_log2, dpsum, dq_accum, dk_accum, dv_accum, scale, aux):
        s = float(scale if scale is not None else 1.0)
        dq_accum.add_(dout.float() * s)
        dk_accum.add_(dout.float() * (s * 2.0))
        dv_accum.add_(dout.float() * (s * 3.0))

    def _post_kernel(accum, target, scale):
        target.copy_(accum.to(target.dtype))

    def _flash_attn_fwd(
        q,
        k,
        v,
        *,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        max_seqlen_q=None,
        max_seqlen_k=None,
        softmax_scale=None,
        causal=False,
        window_size_left=None,
        window_size_right=None,
        learnable_sink=None,
        pack_gqa=None,
        return_lse=False,
    ):
        counters["fwd_wrapper"] += 1
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        lse_shape = (q.shape[0], q.shape[2], q.shape[1]) if cu_seqlens_q is None else (q.shape[1], q.shape[0])
        lse = torch.empty(lse_shape, dtype=torch.float32, device=q.device) if return_lse else None
        key = (
            q.dtype,
            cu_seqlens_q is not None,
            causal,
            window_size_left,
            window_size_right,
            learnable_sink is not None,
        )
        if key not in _flash_attn_fwd.compile_cache:
            _flash_attn_fwd.compile_cache[key] = _fwd_kernel
        _flash_attn_fwd.compile_cache[key](
            q.detach(),
            k.detach(),
            v.detach(),
            out.detach(),
            lse,
            softmax_scale,
            cu_seqlens_q,
            cu_seqlens_k,
            window_size_left,
            window_size_right,
            learnable_sink,
            _FakeAuxData(None, None),
        )
        return out, lse, None, None, None

    _flash_attn_fwd.compile_cache = _MiniCache()

    def _bwd_preprocess(out, dout, dpsum, lse, lse_log2, dq_accum):
        key = (out.dtype,)
        if key not in _bwd_preprocess.compile_cache:
            _bwd_preprocess.compile_cache[key] = _pre_kernel
        _bwd_preprocess.compile_cache[key](out, dout, dpsum, lse, lse_log2, dq_accum)

    _bwd_preprocess.compile_cache = _MiniCache()

    def _bwd_postprocess_convert(accum, target, scale):
        key = (target.dtype,)
        if key not in _bwd_postprocess_convert.compile_cache:
            _bwd_postprocess_convert.compile_cache[key] = _post_kernel
        _bwd_postprocess_convert.compile_cache[key](accum, target, scale)

    _bwd_postprocess_convert.compile_cache = _MiniCache()

    def _flash_attn_bwd(
        q,
        k,
        v,
        out,
        dout,
        lse,
        softmax_scale=None,
        causal=False,
        softcap=0.0,
        *,
        window_size_left=None,
        window_size_right=None,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        max_seqlen_q=None,
        max_seqlen_k=None,
        deterministic=False,
        dlse=None,
        learnable_sink=None,
    ):
        counters["bwd_wrapper"] += 1
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        dq_accum = torch.empty(q.shape, dtype=torch.float32, device=q.device)
        dk_accum = torch.zeros(k.shape, dtype=torch.float32, device=k.device)
        dv_accum = torch.zeros(v.shape, dtype=torch.float32, device=v.device)
        dpsum, lse_log2 = torch.empty_like(lse), torch.empty_like(lse)
        _bwd_preprocess(out, dout, dpsum, lse, lse_log2, dq_accum)
        key = (
            q.dtype,
            cu_seqlens_q is not None,
            causal,
            window_size_left,
            window_size_right,
            learnable_sink is not None,
        )
        if key not in _flash_attn_bwd.compile_cache:
            _flash_attn_bwd.compile_cache[key] = _bwd_kernel
        _flash_attn_bwd.compile_cache[key](
            q.detach(),
            k.detach(),
            v.detach(),
            dout,
            lse_log2,
            dpsum,
            dq_accum,
            dk_accum,
            dv_accum,
            softmax_scale,
            _FakeAuxData(None, None),
        )
        _bwd_postprocess_convert(dq_accum, dq, softmax_scale)
        _bwd_postprocess_convert(dk_accum, dk, softmax_scale)
        _bwd_postprocess_convert(dv_accum, dv, 1.0)
        if unrecorded_bwd_add != 0.0:
            with torch._C.DisableTorchFunction():
                dk.add_(unrecorded_bwd_add)
        return dq, dk, dv

    _flash_attn_bwd.compile_cache = _MiniCache()
    iface._flash_attn_fwd = _flash_attn_fwd
    iface._flash_attn_bwd = _flash_attn_bwd
    iface._bwd_preprocess = _bwd_preprocess
    iface._bwd_postprocess_convert = _bwd_postprocess_convert
    return iface, counters


def _make_fake_entry_points(iface):
    def flash_attn_func(
        q,
        k,
        v,
        softmax_scale=None,
        causal=False,
        window_size=(None, None),
        learnable_sink=None,
        softcap=0.0,
        num_splits=1,
        pack_gqa=None,
        deterministic=False,
        return_lse=False,
    ):
        return iface._flash_attn_fwd(
            q,
            k,
            v,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            learnable_sink=learnable_sink,
            pack_gqa=pack_gqa,
            return_lse=return_lse or q.requires_grad,
        )[:2]

    def flash_attn_varlen_func(
        q,
        k,
        v,
        qv=None,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        max_seqlen_q=None,
        max_seqlen_k=None,
        softmax_scale=None,
        causal=False,
        window_size=(None, None),
        learnable_sink=None,
        softcap=0.0,
        num_splits=1,
        pack_gqa=None,
        deterministic=False,
        return_lse=False,
    ):
        return iface._flash_attn_fwd(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            learnable_sink=learnable_sink,
            pack_gqa=pack_gqa,
            return_lse=return_lse or q.requires_grad,
        )[:2]

    return flash_attn_func, flash_attn_varlen_func


def _setup_fake_env(monkeypatch, *, unrecorded_bwd_add: float = 0.0):
    ffd.clear_fa4_fast_dispatch_cache()
    monkeypatch.delenv("HALO_FAST_DISPATCH", raising=False)
    monkeypatch.delenv("FLASH_ATTENTION_DETERMINISTIC", raising=False)
    iface, counters = _build_fake_fa4_interface(unrecorded_bwd_add=unrecorded_bwd_add)
    dense_orig, varlen_orig = _make_fake_entry_points(iface)
    monkeypatch.setattr(ffd, "_resolve_interface_module", lambda: iface)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    monkeypatch.setattr(ffd, "_aligned_16", lambda _t, _m: True)
    return iface, counters, dense_orig, varlen_orig


@pytest.mark.parametrize(
    ("varlen", "has_frozen_sink"),
    [(False, False), (True, False), (True, True)],
    ids=["dense", "varlen", "varlen-frozen-sink"],
)
def test_fa4_fast_dispatch_captures_verifies_replays_and_matches_bitwise(monkeypatch, varlen, has_frozen_sink):
    _, counters, dense_orig, varlen_orig = _setup_fake_env(monkeypatch)
    # F7: FLASH_ATTENTION_DETERMINISTIC="0" must keep fast dispatch active.
    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", "0")
    wrapped = ffd._with_fast_dispatch(varlen_orig if varlen else dense_orig, varlen=varlen)
    assert inspect.signature(wrapped) == inspect.signature(varlen_orig if varlen else dense_orig)

    shape = (8, 4, 8) if varlen else (1, 8, 4, 8)
    cu = torch.tensor([0, 8], dtype=torch.int32) if varlen else None
    extra = {"cu_seqlens_q": cu, "cu_seqlens_k": cu, "max_seqlen_q": 8, "max_seqlen_k": 8} if varlen else {}

    def _run_step(seed: int):
        g = torch.Generator().manual_seed(seed)
        q, k, v = (torch.randn(shape, generator=g, dtype=torch.bfloat16).requires_grad_(True) for _ in range(3))
        sink = (
            torch.nn.Parameter(torch.randn((4,), generator=g, dtype=torch.bfloat16), requires_grad=False)
            if has_frozen_sink
            else None
        )
        call_extra = {**extra, **({"learnable_sink": sink} if sink is not None else {})}
        out, lse = wrapped(q, k, v, softmax_scale=0.25, causal=True, window_size=(127, 0), **call_extra)
        out.backward(torch.randn(shape, generator=g, dtype=torch.bfloat16))
        return out.detach(), lse.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach()

    _run_step(1)  # compile
    assert counters["fwd_wrapper"] == 1 and counters["bwd_wrapper"] == 1
    ref = _run_step(2)  # capture
    assert counters["fwd_wrapper"] == 2 and counters["bwd_wrapper"] == 2
    verified = _run_step(2)  # first replay + single-call self-check
    assert counters["fwd_wrapper"] == 3 and counters["bwd_wrapper"] == 3
    for r, v_out in zip(ref, verified, strict=True):
        torch.testing.assert_close(v_out, r, rtol=0, atol=0)
    fast = _run_step(2)  # steady-state replay
    assert counters["fwd_wrapper"] == 3 and counters["bwd_wrapper"] == 3
    for r, f_out in zip(ref, fast, strict=True):
        torch.testing.assert_close(f_out, r, rtol=0, atol=0)

    # Kill-switch HALO_FAST_DISPATCH=0 restores stock entry point.
    monkeypatch.setenv("HALO_FAST_DISPATCH", "0")
    g = torch.Generator().manual_seed(2)
    q, k, v = (torch.randn(shape, generator=g, dtype=torch.bfloat16) for _ in range(3))
    sink = torch.randn((4,), generator=g, dtype=torch.bfloat16) if has_frozen_sink else None
    call_extra = {**extra, **({"learnable_sink": sink} if sink is not None else {})}
    off_out, off_lse = wrapped(
        q, k, v, softmax_scale=0.25, causal=True, window_size=(127, 0), return_lse=True, **call_extra
    )
    torch.testing.assert_close(off_out, ref[0], rtol=0, atol=0)
    torch.testing.assert_close(off_lse, ref[1], rtol=0, atol=0)
    assert counters["fwd_wrapper"] == 4


def test_fa4_fast_dispatch_self_check_demotes_unrecorded_kernel_and_exceptions(monkeypatch):
    _, counters, dense_orig, _ = _setup_fake_env(monkeypatch, unrecorded_bwd_add=1.0)
    warnings_seen: list[str] = []
    monkeypatch.setattr(ffd.logger, "warning", lambda msg, *a, **kw: warnings_seen.append(str(msg)))
    wrapped = ffd._with_fast_dispatch(dense_orig, varlen=False)
    shape = (1, 8, 4, 8)

    def _run_step():
        g = torch.Generator().manual_seed(7)
        q, k, v = (torch.randn(shape, generator=g, dtype=torch.bfloat16).requires_grad_(True) for _ in range(3))
        out, _ = wrapped(q, k, v, softmax_scale=0.25, causal=True)
        out.backward(torch.ones_like(out))
        return k.grad.detach()

    _run_step()  # compile
    ref_dk = _run_step()  # capture
    step3_dk = _run_step()  # self-check catches mismatch, warns, demotes, returns stock ref
    torch.testing.assert_close(step3_dk, ref_dk, rtol=0, atol=0)
    assert any("backward self-check mismatch" in w for w in warnings_seen)
    assert all(plan is ffd._UNSUPPORTED for plan in ffd._fa4_bwd_cache.values())
    bwd_before = counters["bwd_wrapper"]
    torch.testing.assert_close(_run_step(), ref_dk, rtol=0, atol=0)
    assert counters["bwd_wrapper"] == bwd_before + 1

    # F3: exception inside unverified replay demotes to stock without failing the step.
    _, _, dense_orig2, _ = _setup_fake_env(monkeypatch)
    warnings_seen.clear()
    wrapped2 = ffd._with_fast_dispatch(dense_orig2, varlen=False)
    g = torch.Generator().manual_seed(11)
    q, k, v = (torch.randn(shape, generator=g, dtype=torch.bfloat16).requires_grad_(True) for _ in range(3))
    wrapped2(q, k, v, softmax_scale=0.25, causal=True)[0].backward(torch.ones(shape, dtype=torch.bfloat16))
    wrapped2(q, k, v, softmax_scale=0.25, causal=True)[0].backward(torch.ones(shape, dtype=torch.bfloat16))
    monkeypatch.setattr(ffd, "_execute_plan", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    out, _ = wrapped2(q, k, v, softmax_scale=0.25, causal=True)
    out.backward(torch.ones_like(out))
    assert any("forward replay raised RuntimeError" in w for w in warnings_seen)
    assert any("backward replay raised RuntimeError" in w for w in warnings_seen)
    assert all(p is ffd._UNSUPPORTED for p in ffd._fa4_fwd_cache.values())
    assert all(p is ffd._UNSUPPORTED for p in ffd._fa4_bwd_cache.values())


def test_fa4_fast_dispatch_f1_headroom_f2_ulp_f6_cap_and_f9_aliasing(monkeypatch):
    # F2: scale-aware ULP tolerance accepts 2-ulp drift, rejects 1e-5 error on 1e-6 grads, rejects NaN.
    ref_o1 = torch.full((4, 4), 1.0, dtype=torch.bfloat16)
    got_2ulp = torch.full((4, 4), 1.0 + 2.0 * (2.0**-7), dtype=torch.bfloat16)
    ok, _, _ = ffd._grad_within_ulp(got_2ulp, ref_o1)
    assert ok is True

    ref_small = torch.full((4, 4), 1e-6, dtype=torch.bfloat16)
    got_bad = torch.full((4, 4), 1.1e-5, dtype=torch.bfloat16)
    ok_small, _, _ = ffd._grad_within_ulp(got_bad, ref_small)
    assert ok_small is False

    got_nan = ref_o1.clone()
    got_nan[0, 0] = float("nan")
    assert ffd._grad_within_ulp(got_nan, ref_o1)[0] is False

    # F1: tight headroom skips self-check and falls back to stock without demoting.
    _, counters, dense_orig, _ = _setup_fake_env(monkeypatch)
    wrapped = ffd._with_fast_dispatch(dense_orig, varlen=False)
    shape = (1, 8, 4, 8)
    q, k, v = (torch.randn(shape, dtype=torch.bfloat16).requires_grad_(True) for _ in range(3))
    wrapped(q, k, v, softmax_scale=0.25, causal=True)[0].backward(torch.ones(shape, dtype=torch.bfloat16))
    wrapped(q, k, v, softmax_scale=0.25, causal=True)[0].backward(torch.ones(shape, dtype=torch.bfloat16))
    monkeypatch.setattr(ffd, "_has_self_check_headroom", lambda _d, _b: False)
    wrapped(q, k, v, softmax_scale=0.25, causal=True)[0].backward(torch.ones(shape, dtype=torch.bfloat16))
    assert ffd._self_check_skips == {"fwd": 1, "bwd": 1}
    assert len(ffd._verified_fwd_keys) == 0 and len(ffd._verified_bwd_keys) == 0
    assert all(isinstance(p, ffd._ReplayPlan) for p in ffd._fa4_fwd_cache.values())

    # F6: full cache stops inserting instead of clearing existing entries.
    monkeypatch.setattr(ffd, "_MAX_PLAN_CACHE", 1)
    existing_keys = set(ffd._fa4_fwd_cache)
    wrapped(q, k, v, softmax_scale=0.5, causal=True)
    assert set(ffd._fa4_fwd_cache) == existing_keys

    # F9: unexpected input aliasing (q is k) fails closed to _UNSUPPORTED.
    _, _, dense_orig3, _ = _setup_fake_env(monkeypatch)
    wrapped3 = ffd._with_fast_dispatch(dense_orig3, varlen=False)
    q3, v3 = (torch.randn(shape, dtype=torch.bfloat16) for _ in range(2))
    wrapped3(q3, q3, v3, softmax_scale=0.25, causal=True)  # compile
    wrapped3(q3, q3, v3, softmax_scale=0.25, causal=True)  # capture sees q is k alias -> _UNSUPPORTED
    assert all(p is ffd._UNSUPPORTED for p in ffd._fa4_fwd_cache.values())


def test_fa4_fast_dispatch_trainable_sink_falls_back_to_stock(monkeypatch):
    _setup_fake_env(monkeypatch)
    stock_calls = []
    wrapped = ffd._with_fast_dispatch(
        lambda q, k, v, **kw: (stock_calls.append(kw.get("learnable_sink")) or q, None),
        varlen=True,
    )
    q, k, v = (torch.randn(8, 4, 8, dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
    cu = torch.tensor([0, 8], dtype=torch.int32)
    wrapped(
        q,
        k,
        v,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        max_seqlen_q=8,
        max_seqlen_k=8,
        learnable_sink=torch.randn(4, dtype=torch.bfloat16, requires_grad=True),
    )
    assert len(stock_calls) == 1 and len(ffd._fa4_fwd_cache) == 0


def test_fa4_fast_dispatch_arch_gate_version_pin_and_wrapper_stacking(monkeypatch):
    ffd.clear_fa4_fast_dispatch_cache()
    iface, _ = _build_fake_fa4_interface()
    dense_orig, varlen_orig = _make_fake_entry_points(iface)
    cute = types.ModuleType("flash_attn.cute")
    cute.flash_attn_func, cute.flash_attn_varlen_func = dense_orig, varlen_orig
    pkg = types.ModuleType("flash_attn")
    pkg.cute = cute
    monkeypatch.setitem(sys.modules, "flash_attn", pkg)
    monkeypatch.setitem(sys.modules, "flash_attn.cute", cute)
    monkeypatch.setattr(fa4_entry_points, "ensure_fa4_kernel_cache_env", lambda: None)
    monkeypatch.setattr(ffd, "_resolve_interface_module", lambda: iface)
    monkeypatch.setattr(flash_utils, "_flash_fn", dense_orig)
    monkeypatch.setattr(flash_utils, "_flash_varlen_fn", varlen_orig)

    # F4: exact (major, minor) gate rejects SM90, SM110, SM120; accepts SM100 and SM103.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(ffd, "_installed_fa4_version", lambda: "4.0.0b37")
    for cap in ((9, 0), (11, 0), (12, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda c=cap: c)
        assert ffd.install_fa4_fast_dispatch() is False
    assert cute.flash_attn_func is dense_orig

    # F11: unverified FA4 version logs WARNING on rank 0 and stays disabled.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 3))
    monkeypatch.setattr(ffd, "_installed_fa4_version", lambda: "4.0.0b99")
    monkeypatch.setattr(ffd, "is_global_main_process", lambda: True)
    warns: list[str] = []
    monkeypatch.setattr(ffd.logger, "warning", lambda msg, *a, **kw: warns.append(str(msg)))
    assert ffd.install_fa4_fast_dispatch() is False
    assert any("4.0.0b99" in w for w in warns)
    assert cute.flash_attn_func is dense_orig

    # Verified SM100/SM103 + b37 installs cleanly and stacks with other entry-point wrappers.
    monkeypatch.setattr(ffd, "_installed_fa4_version", lambda: "4.0.0b37")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))
    assert ffd.install_fa4_fast_dispatch() is True
    assert ffd.install_fa4_fast_dispatch() is True
    assert install_fa4_trainable_sink_rescale()
    assert install_fa4_varlen_softcap_refusal()
    assert inspect.signature(cute.flash_attn_varlen_func) == inspect.signature(varlen_orig)
    assert inspect.signature(cute.flash_attn_func) == inspect.signature(dense_orig)
    assert flash_utils._flash_varlen_fn is cute.flash_attn_varlen_func
    assert flash_utils._flash_fn is cute.flash_attn_func


def test_fa4_varlen_retires_self_check_and_evicts_fifo(monkeypatch):
    _, counters, _, varlen_orig = _setup_fake_env(monkeypatch)
    wrapped = ffd._with_fast_dispatch(varlen_orig, varlen=True)

    def _step(total_q: int, docs: list[int], seed: int, window=(127, 0)):
        g = torch.Generator().manual_seed(seed)
        q, k, v = (
            torch.randn((total_q, 4, 8), generator=g, dtype=torch.bfloat16).requires_grad_(True) for _ in range(3)
        )
        cu = torch.tensor([0, *torch.tensor(docs).cumsum(0).tolist()], dtype=torch.int32)
        out, _ = wrapped(
            q,
            k,
            v,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=max(docs),
            max_seqlen_k=max(docs),
            softmax_scale=0.25,
            causal=True,
            window_size=window,
        )
        out.backward(torch.ones((total_q, 4, 8), dtype=torch.bfloat16))

    _step(8, [8], 1)  # compile
    _step(8, [8], 2)  # capture shape 1
    _step(8, [8], 3)  # self-check shape 1
    _step(12, [6, 6], 4)  # capture shape 2
    _step(12, [6, 6], 5)  # self-check shape 2 -> retires family self-check
    assert counters["fwd_wrapper"] == 5 and counters["bwd_wrapper"] == 5

    headroom_calls: list[int] = []
    monkeypatch.setattr(ffd, "_has_self_check_headroom", lambda *_a: headroom_calls.append(1) or True)
    _step(16, [8, 8], 6)  # shape 3 layer 0: capture
    _step(16, [8, 8], 7)  # shape 3 layer 1: immediate fast replay, no self-check
    assert counters["fwd_wrapper"] == 6 and counters["bwd_wrapper"] == 6 and not headroom_calls

    monkeypatch.setattr(ffd, "_MAX_PLAN_CACHE", 3)
    _step(20, [10, 10], 8)  # evicts oldest varlen plan and caches shape 4
    _step(20, [10, 10], 9)  # replays shape 4 without extra wrapper call
    assert counters["fwd_wrapper"] == 7 and counters["bwd_wrapper"] == 7 and len(ffd._fa4_fwd_cache) == 3

    # M1: a demoted _UNSUPPORTED marker must never be evicted by FIFO and keeps routing to stock.
    demoted_key = next(iter(ffd._fa4_fwd_cache))
    ffd._fa4_fwd_cache[demoted_key] = ffd._UNSUPPORTED
    for step_idx, tq in enumerate((24, 28, 32), start=10):
        _step(tq, [tq // 2, tq // 2], step_idx)
    assert ffd._fa4_fwd_cache.get(demoted_key) is ffd._UNSUPPORTED

    # A new structural family (different window) still runs its own self-checks after (127, 0) retired.
    headroom_calls.clear()
    for step_idx in (13, 14, 15):  # compile, capture, self-check
        _step(16, [8, 8], step_idx, window=(63, 0))
    assert len(headroom_calls) == 2


@pytest.mark.parametrize(("dq_delta", "expect_ok"), [(2**-9, True), (50.0, False)], ids=["1ulp-ok", "large-demote"])
def test_fa4_bwd_dq_ulp_self_check(monkeypatch, dq_delta, expect_ok):
    _, _, dense_orig, _ = _setup_fake_env(monkeypatch)
    warns: list[str] = []
    monkeypatch.setattr(ffd.logger, "warning", lambda msg, *a, **kw: warns.append(str(msg)))
    wrapped = ffd._with_fast_dispatch(dense_orig, varlen=False)
    shape = (1, 8, 4, 8)

    def _run():
        q, k, v = (torch.ones(shape, dtype=torch.bfloat16).requires_grad_(True) for _ in range(3))
        wrapped(q, k, v, softmax_scale=0.25, causal=True)[0].backward(torch.ones(shape, dtype=torch.bfloat16))

    _run()  # compile
    _run()  # capture
    for key, plan in list(ffd._fa4_bwd_cache.items()):
        if isinstance(plan, ffd._ReplayPlan):

            def _wrap(fn):
                def _perturbed(*a):
                    fn(*a)
                    a[6].add_(dq_delta)

                return _perturbed

            calls = tuple((_wrap(fn) if len(specs) == 11 else fn, specs) for fn, specs in plan.calls)
            ffd._fa4_bwd_cache[key] = ffd._ReplayPlan(plan.buffers, calls, plan.output_bufs)
    _run()  # self-check against unperturbed stock reference
    assert (len(ffd._verified_bwd_keys) == 1) is expect_ok
    assert (not warns) is expect_ok
    assert all((p is not ffd._UNSUPPORTED) is expect_ok for p in ffd._fa4_bwd_cache.values())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
