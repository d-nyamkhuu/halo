"""CPU unit tests for ``halo.models.attention.fa4_fast_dispatch`` cold capture, first-replay self-check, and guards."""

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

    def get(self, k, default=None):
        return self._d.get(k, default)


def _build_fake_fa4_interface(*, unrecorded_bwd_add: float = 0.0):
    """Minimal stand-in for ``flash_attn.cute.interface`` with TVM-FFI-style cached callables."""
    iface = types.ModuleType("flash_attn.cute.interface")
    counters = {
        "fwd_wrapper": 0,
        "bwd_wrapper": 0,
        "fwd_kernel": 0,
        "pre_kernel": 0,
        "bwd_kernel": 0,
        "post_kernel": 0,
    }

    def _fwd_kernel(q, k, v, out, lse, scale, cu_q, cu_k, w_left, w_right, sink, aux):
        counters["fwd_kernel"] += 1
        s = float(scale if scale is not None else 1.0)
        val = (q + k + v) * s
        if sink is not None:
            val = val + sink.to(q.dtype).view(*((1,) * (q.ndim - 2)), -1, 1)
        out.copy_(val)
        if lse is not None:
            lse.fill_(s + (0.0 if w_left is None else float(w_left)))

    def _pre_kernel(out, dout, dpsum, lse, lse_log2, dq_accum):
        counters["pre_kernel"] += 1
        dpsum.fill_(1.0)
        lse_log2.copy_(lse)
        dq_accum.zero_()

    def _bwd_kernel(q, k, v, dout, lse_log2, dpsum, dq_accum, dk_accum, dv_accum, scale, aux):
        counters["bwd_kernel"] += 1
        s = float(scale if scale is not None else 1.0)
        dq_accum.add_(dout.float() * s)
        dk_accum.add_(dout.float() * (s * 2.0))
        dv_accum.add_(dout.float() * (s * 3.0))

    def _post_kernel(accum, target, scale):
        counters["post_kernel"] += 1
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

    # Simulates an unrecorded C/TVM-FFI kernel invoked outside any swapped ``compile_cache`` (review C1).
    def _hidden_bwd_helper(dk):
        if unrecorded_bwd_add != 0.0:
            with torch._C.DisableTorchFunction():
                dk.add_(unrecorded_bwd_add)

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
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        dq_accum = torch.empty(q.shape, dtype=torch.float32, device=q.device)
        dk_accum = torch.zeros(k.shape, dtype=torch.float32, device=k.device)
        dv_accum = torch.zeros(v.shape, dtype=torch.float32, device=v.device)
        dpsum = torch.empty_like(lse)
        lse_log2 = torch.empty_like(lse)
        _bwd_preprocess(out, dout, dpsum, lse, lse_log2, dq_accum)
        key = (
            q.dtype,
            cu_seqlens_q is not None,
            causal,
            window_size_left,
            window_size_right,
            learnable_sink is not None,
        )
        compiled_bwd = _flash_attn_bwd.compile_cache.get(key)
        if compiled_bwd is None:
            compiled_bwd = _bwd_kernel
            _flash_attn_bwd.compile_cache[key] = compiled_bwd
        compiled_bwd(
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
        _hidden_bwd_helper(dk)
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
        out, lse, _, _, _ = iface._flash_attn_fwd(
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
        )
        return out, lse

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
        out, lse, _, _, _ = iface._flash_attn_fwd(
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
        )
        return out, lse

    return flash_attn_func, flash_attn_varlen_func


@pytest.mark.parametrize(
    ("varlen", "has_frozen_sink"),
    [
        (False, False),
        (True, False),
        (True, True),
    ],
    ids=["dense", "varlen", "varlen-frozen-sink"],
)
def test_fa4_fast_dispatch_captures_verifies_replays_and_matches_bitwise(monkeypatch, varlen, has_frozen_sink):
    ffd.clear_fa4_fast_dispatch_cache()
    monkeypatch.delenv("HALO_FAST_DISPATCH", raising=False)
    monkeypatch.delenv("FLASH_ATTENTION_DETERMINISTIC", raising=False)
    iface, counters = _build_fake_fa4_interface()
    dense_orig, varlen_orig = _make_fake_entry_points(iface)

    monkeypatch.setattr(ffd, "_resolve_interface_module", lambda: iface)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    monkeypatch.setattr(ffd, "_aligned_16", lambda _t, _m: True)

    wrapped = ffd._with_fast_dispatch(varlen_orig if varlen else dense_orig, varlen=varlen)
    assert inspect.signature(wrapped) == inspect.signature(varlen_orig if varlen else dense_orig)

    shape = (8, 4, 8) if varlen else (1, 8, 4, 8)
    cu = torch.tensor([0, 8], dtype=torch.int32) if varlen else None
    extra = {"cu_seqlens_q": cu, "cu_seqlens_k": cu, "max_seqlen_q": 8, "max_seqlen_k": 8} if varlen else {}

    def _run_step(seed: int):
        g = torch.Generator().manual_seed(seed)
        q = torch.randn(shape, generator=g, dtype=torch.bfloat16).requires_grad_(True)
        k = torch.randn(shape, generator=g, dtype=torch.bfloat16).requires_grad_(True)
        v = torch.randn(shape, generator=g, dtype=torch.bfloat16).requires_grad_(True)
        sink = (
            torch.nn.Parameter(torch.randn((4,), generator=g, dtype=torch.bfloat16), requires_grad=False)
            if has_frozen_sink
            else None
        )
        call_extra = {**extra, **({"learnable_sink": sink} if sink is not None else {})}
        out, lse = wrapped(q, k, v, softmax_scale=0.25, causal=True, window_size=(127, 0), **call_extra)
        dout = torch.randn(shape, generator=g, dtype=torch.bfloat16)
        out.backward(dout)
        return out.detach(), lse.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach()

    # Step 1: cold compile (populates compile_cache).
    _run_step(1)
    assert counters["fwd_wrapper"] == 1 and counters["bwd_wrapper"] == 1
    # Step 2: captures replay plans from compile_cache hits.
    ref = _run_step(2)
    assert counters["fwd_wrapper"] == 2 and counters["bwd_wrapper"] == 2
    # Step 3: first replay runs bitwise self-check against stock wrapper, then marks plan verified.
    verified = _run_step(2)
    assert counters["fwd_wrapper"] == 3 and counters["bwd_wrapper"] == 3
    for r, v_out in zip(ref, verified, strict=True):
        torch.testing.assert_close(v_out, r, rtol=0, atol=0)
    # Step 4: steady-state verified replay runs directly without re-entering interface wrappers.
    fast = _run_step(2)
    assert counters["fwd_wrapper"] == 3 and counters["bwd_wrapper"] == 3
    for r, f_out in zip(ref, fast, strict=True):
        torch.testing.assert_close(f_out, r, rtol=0, atol=0)

    # Kill-switch HALO_FAST_DISPATCH=0 restores stock entry point.
    monkeypatch.setenv("HALO_FAST_DISPATCH", "0")
    g = torch.Generator().manual_seed(2)
    q = torch.randn(shape, generator=g, dtype=torch.bfloat16)
    k = torch.randn(shape, generator=g, dtype=torch.bfloat16)
    v = torch.randn(shape, generator=g, dtype=torch.bfloat16)
    sink = torch.randn((4,), generator=g, dtype=torch.bfloat16) if has_frozen_sink else None
    call_extra = {**extra, **({"learnable_sink": sink} if sink is not None else {})}
    off_out, off_lse = wrapped(
        q, k, v, softmax_scale=0.25, causal=True, window_size=(127, 0), return_lse=True, **call_extra
    )
    torch.testing.assert_close(off_out, ref[0], rtol=0, atol=0)
    torch.testing.assert_close(off_lse, ref[1], rtol=0, atol=0)
    assert counters["fwd_wrapper"] == 4


def test_fa4_fast_dispatch_self_check_demotes_unrecorded_kernel_to_stock(monkeypatch):
    ffd.clear_fa4_fast_dispatch_cache()
    monkeypatch.delenv("HALO_FAST_DISPATCH", raising=False)
    monkeypatch.delenv("FLASH_ATTENTION_DETERMINISTIC", raising=False)
    iface, counters = _build_fake_fa4_interface(unrecorded_bwd_add=1.0)
    dense_orig, _ = _make_fake_entry_points(iface)

    monkeypatch.setattr(ffd, "_resolve_interface_module", lambda: iface)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    monkeypatch.setattr(ffd, "_aligned_16", lambda _t, _m: True)
    warnings_seen: list[str] = []
    monkeypatch.setattr(ffd.logger, "warning", lambda msg, *a, **kw: warnings_seen.append(str(msg)))

    wrapped = ffd._with_fast_dispatch(dense_orig, varlen=False)
    shape = (1, 8, 4, 8)

    def _run_step():
        g = torch.Generator().manual_seed(7)
        q = torch.randn(shape, generator=g, dtype=torch.bfloat16).requires_grad_(True)
        k = torch.randn(shape, generator=g, dtype=torch.bfloat16).requires_grad_(True)
        v = torch.randn(shape, generator=g, dtype=torch.bfloat16).requires_grad_(True)
        out, _ = wrapped(q, k, v, softmax_scale=0.25, causal=True)
        out.backward(torch.ones_like(out))
        return k.grad.detach()

    _run_step()  # compile
    ref_dk = _run_step()  # capture (unrecorded C kernel missed by capture -> captured _ReplayPlan)
    assert any(isinstance(plan, ffd._ReplayPlan) for plan in ffd._fa4_bwd_cache.values())
    step3_dk = _run_step()  # first replay catches mismatch, warns, demotes, and returns stock ref
    torch.testing.assert_close(step3_dk, ref_dk, rtol=0, atol=0)
    assert any("backward self-check mismatch" in w for w in warnings_seen)
    assert all(plan is ffd._UNSUPPORTED for plan in ffd._fa4_bwd_cache.values())
    bwd_before = counters["bwd_wrapper"]
    step4_dk = _run_step()  # permanently on stock path
    assert counters["bwd_wrapper"] == bwd_before + 1
    torch.testing.assert_close(step4_dk, ref_dk, rtol=0, atol=0)


def test_fa4_fast_dispatch_trainable_sink_falls_back_to_stock(monkeypatch):
    ffd.clear_fa4_fast_dispatch_cache()
    monkeypatch.delenv("HALO_FAST_DISPATCH", raising=False)
    iface, _ = _build_fake_fa4_interface()
    stock_calls = []

    def _stock_varlen(q, k, v, **kwargs):
        stock_calls.append(kwargs.get("learnable_sink"))
        return q, None

    monkeypatch.setattr(ffd, "_resolve_interface_module", lambda: iface)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))
    monkeypatch.setattr(ffd, "_aligned_16", lambda _t, _m: True)
    wrapped = ffd._with_fast_dispatch(_stock_varlen, varlen=True)

    q = torch.randn(8, 4, 8, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(8, 4, 8, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(8, 4, 8, dtype=torch.bfloat16, requires_grad=True)
    cu = torch.tensor([0, 8], dtype=torch.int32)
    trainable_sink = torch.randn(4, dtype=torch.bfloat16, requires_grad=True)
    wrapped(
        q,
        k,
        v,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        max_seqlen_q=8,
        max_seqlen_k=8,
        learnable_sink=trainable_sink,
    )
    assert len(stock_calls) == 1
    assert len(ffd._fa4_fwd_cache) == 0


def test_fa4_fast_dispatch_version_pin_and_wrapper_stacking(monkeypatch):
    ffd.clear_fa4_fast_dispatch_cache()
    iface, _ = _build_fake_fa4_interface()
    dense_orig, varlen_orig = _make_fake_entry_points(iface)
    cute = types.ModuleType("flash_attn.cute")
    cute.flash_attn_func = dense_orig
    cute.flash_attn_varlen_func = varlen_orig
    pkg = types.ModuleType("flash_attn")
    pkg.cute = cute
    monkeypatch.setitem(sys.modules, "flash_attn", pkg)
    monkeypatch.setitem(sys.modules, "flash_attn.cute", cute)
    monkeypatch.setattr(fa4_entry_points, "ensure_fa4_kernel_cache_env", lambda: None)
    monkeypatch.setattr(ffd, "_resolve_interface_module", lambda: iface)
    monkeypatch.setattr(flash_utils, "_flash_fn", dense_orig)
    monkeypatch.setattr(flash_utils, "_flash_varlen_fn", varlen_orig)

    # Unverified FA4 version stays disabled.
    monkeypatch.setattr(ffd, "_installed_fa4_version", lambda: "4.0.0b99")
    assert ffd.install_fa4_fast_dispatch() is False
    assert cute.flash_attn_func is dense_orig
    assert cute.flash_attn_varlen_func is varlen_orig

    # Verified FA4 version installs cleanly and stacks with other entry-point wrappers.
    monkeypatch.setattr(ffd, "_installed_fa4_version", lambda: "4.0.0b37")
    assert ffd.install_fa4_fast_dispatch() is True
    assert ffd.install_fa4_fast_dispatch() is True
    assert install_fa4_trainable_sink_rescale()
    assert install_fa4_varlen_softcap_refusal()
    assert inspect.signature(cute.flash_attn_varlen_func) == inspect.signature(varlen_orig)
    assert inspect.signature(cute.flash_attn_func) == inspect.signature(dense_orig)
    assert flash_utils._flash_varlen_fn is cute.flash_attn_varlen_func
    assert flash_utils._flash_fn is cute.flash_attn_func


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
