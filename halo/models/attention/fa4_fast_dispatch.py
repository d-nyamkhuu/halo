"""Cached TVM-FFI fast dispatch for FlashAttention-4 (``flash_attn.cute``) dense and varlen entry points."""

from __future__ import annotations

import functools
import importlib.metadata
import logging
import os
import threading
from dataclasses import dataclass
from typing import Any

import torch
from torch.overrides import TorchFunctionMode

from halo.kernels.triton_fast_launch import fast_dispatch_enabled
from halo.models.attention.fa4_entry_points import install_fa4_entry_point_wrapper

logger = logging.getLogger(__name__)

_FA4_FAST_DISPATCH_ATTR = "_halo_fa4_fast_dispatch"
_VERIFIED_FA4_DIST = "flash-attn-4"
_VERIFIED_FA4_VERSIONS = frozenset({"4.0.0b37"})
_MAX_PLAN_CACHE = 256
# FA4 switches to dynamic tile-cumsum tables above this batch count; stay on the stock path past it.
_MAX_VARLEN_BATCH = 16

_ALLOWED_DENSE_KWARGS = frozenset(
    {
        "softmax_scale",
        "causal",
        "window_size",
        "softcap",
        "num_splits",
        "pack_gqa",
        "deterministic",
        "return_lse",
        "learnable_sink",
    }
)
_ALLOWED_VARLEN_KWARGS = _ALLOWED_DENSE_KWARGS | frozenset(
    {"cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k"}
)

_ALLOC_EMPTY_FUNCS = frozenset({torch.empty, torch.empty_like})
_ALLOC_ZERO_FUNCS = frozenset({torch.zeros, torch.zeros_like})
_SINK_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_PLAIN_TENSOR_TYPES = (torch.Tensor, torch.nn.Parameter)

_UNSUPPORTED = object()
_capture_lock = threading.RLock()
_fa4_fwd_cache: dict[tuple[Any, ...], Any] = {}
_fa4_bwd_cache: dict[tuple[Any, ...], Any] = {}
_verified_fwd_keys: set[tuple[Any, ...]] = set()
_verified_bwd_keys: set[tuple[Any, ...]] = set()
_warned_version_mismatch: set[str | None] = set()


def clear_fa4_fast_dispatch_cache() -> None:
    """Clear cached FA4 forward/backward replay plans and verification state (intended for tests)."""
    _fa4_fwd_cache.clear()
    _fa4_bwd_cache.clear()
    _verified_fwd_keys.clear()
    _verified_bwd_keys.clear()
    _warned_version_mismatch.clear()


def _installed_fa4_version() -> str | None:
    try:
        return importlib.metadata.version(_VERIFIED_FA4_DIST)
    except importlib.metadata.PackageNotFoundError:
        return None


def _aligned_16(tensor: torch.Tensor, elem_align_mask: int) -> bool:
    """True when ``tensor`` meets FA4's 16-byte pointer and leading-stride ABI without copying."""
    if (tensor.data_ptr() & 15) != 0:
        return False
    strides = tensor.stride()
    if strides[-1] != 1:
        return False
    ndim = len(strides)
    if ndim == 4:
        s0, s1, s2 = strides[0], strides[1], strides[2]
        return (
            (s0 == 0 or (s0 & elem_align_mask) == 0)
            and (s1 == 0 or (s1 & elem_align_mask) == 0)
            and (s2 == 0 or (s2 & elem_align_mask) == 0)
        )
    if ndim == 3:
        s0, s1 = strides[0], strides[1]
        return (s0 == 0 or (s0 & elem_align_mask) == 0) and (s1 == 0 or (s1 & elem_align_mask) == 0)
    if ndim == 2:
        s0 = strides[0]
        return s0 == 0 or (s0 & elem_align_mask) == 0
    return all(s == 0 or (s & elem_align_mask) == 0 for s in strides[:-1])


def _is_plain_const(val: Any) -> bool:
    return val is None or isinstance(val, (int, float, bool, str, bytes))


def _tensors_bitwise_equal(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)


def _tensor_max_abs(a: torch.Tensor | None, b: torch.Tensor | None) -> float:
    if a is None and b is None:
        return 0.0
    if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
        return float("inf")
    if a.numel() == 0:
        return 0.0
    return float((a.float() - b.float()).abs().max().item())


def _bwd_matches_within_stock_noise(
    got: torch.Tensor,
    ref1: torch.Tensor,
    ref2: torch.Tensor,
) -> tuple[bool, float, float]:
    """Compare replay vs stock grad; require exact bitwise when stock is deterministic, else bound by stock noise."""
    replay_diff = _tensor_max_abs(got, ref1)
    stock_diff = _tensor_max_abs(ref1, ref2)
    if _tensors_bitwise_equal(got, ref1):
        return True, 0.0, stock_diff
    if stock_diff == 0.0:
        return False, replay_diff, 0.0
    ok = (
        got.shape == ref1.shape
        and got.dtype == ref1.dtype
        and replay_diff <= max(2.0 * stock_diff, 1e-5)
        and replay_diff <= 1e-2
        and bool(torch.allclose(got, ref1, rtol=1e-2, atol=1e-2))
    )
    return ok, replay_diff, stock_diff


@dataclass(frozen=True)
class _BufSpec:
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype
    zeroed: bool
    contiguous: bool


@dataclass(frozen=True)
class _ReplayPlan:
    buffers: tuple[_BufSpec, ...]
    # Each call is ``(compiled_fn, arg_specs)`` with tags: 0=input, 1=buffer, 2=const, 3=tuple/NamedTuple.
    calls: tuple[tuple[Any, tuple[tuple[Any, ...], ...]], ...]
    output_bufs: tuple[int | None, ...]


class _AllocRecorder(TorchFunctionMode):
    """Records buffer allocations during a single cold FA4 call and flags any unexpected tensor op."""

    def __init__(self) -> None:
        self.allocs: dict[int, tuple[tuple[int, ...], tuple[int, ...], torch.dtype, bool, bool]] = {}
        self.unexpected_op = False
        self.paused = False

    def __torch_function__(self, func, types, args=(), kwargs=None):
        res = func(*args, **(kwargs or {}))
        if self.paused:
            return res
        if func in _ALLOC_EMPTY_FUNCS:
            if isinstance(res, torch.Tensor):
                ptr = res.data_ptr()
                if ptr in self.allocs:
                    self.unexpected_op = True
                else:
                    self.allocs[ptr] = (res.shape, res.stride(), res.dtype, False, res.is_contiguous())
        elif func in _ALLOC_ZERO_FUNCS:
            if isinstance(res, torch.Tensor):
                ptr = res.data_ptr()
                if ptr in self.allocs:
                    self.unexpected_op = True
                else:
                    self.allocs[ptr] = (res.shape, res.stride(), res.dtype, True, res.is_contiguous())
        elif func is torch.Tensor.detach or (func is torch.Tensor.contiguous and args and res is args[0]):
            pass
        elif isinstance(res, torch.Tensor) or (
            isinstance(res, tuple) and any(isinstance(x, torch.Tensor) for x in res)
        ):
            self.unexpected_op = True
        return res


class _RecordingCacheProxy:
    """Process-global capture proxy guarded by ``_capture_lock`` around a FA4 ``JITCache`` during one cold capture."""

    def __init__(self, wrapped: Any, state: _CaptureState) -> None:
        self._wrapped = wrapped
        self._state = state

    def __contains__(self, key: Any) -> bool:
        return key in self._wrapped

    def __setitem__(self, key: Any, fn: Any) -> None:
        self._state.did_compile = True
        self._wrapped[key] = fn

    def _wrap_fn(self, fn: Any) -> Any:
        state = self._state

        def _traced(*args, **kwargs):
            if kwargs:
                state.has_kwargs = True
            state.calls.append((fn, args))
            prev = state.alloc_rec.paused
            state.alloc_rec.paused = True
            try:
                return fn(*args, **kwargs)
            finally:
                state.alloc_rec.paused = prev

        return _traced

    def __getitem__(self, key: Any) -> Any:
        fn = self._wrapped[key]
        return self._wrap_fn(fn) if callable(fn) else fn

    def get(self, key: Any, default: Any = None) -> Any:
        fn = self._wrapped.get(key)
        if fn is None:
            return default
        return self._wrap_fn(fn) if callable(fn) else fn

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class _CaptureState:
    def __init__(self, alloc_rec: _AllocRecorder) -> None:
        self.calls: list[tuple[Any, tuple[Any, ...]]] = []
        self.did_compile = False
        self.has_kwargs = False
        self.alloc_rec = alloc_rec


def _run_with_capture(interface_mod: Any, call_fn: Any):
    """Run ``call_fn()`` while capturing all FA4 ``compile_cache`` launches and buffer allocations."""
    alloc_rec = _AllocRecorder()
    state = _CaptureState(alloc_rec)
    swapped: list[tuple[Any, Any]] = []
    with _capture_lock:
        try:
            for obj in vars(interface_mod).values():
                cache = getattr(obj, "compile_cache", None)
                if cache is not None and hasattr(cache, "__getitem__") and hasattr(cache, "__setitem__"):
                    swapped.append((obj, cache))
                    obj.compile_cache = _RecordingCacheProxy(cache, state)
            with alloc_rec:
                result = call_fn()
        finally:
            for obj, orig_cache in swapped:
                obj.compile_cache = orig_cache
    return result, state, alloc_rec


def _compile_plan(
    inputs: tuple[torch.Tensor | None, ...],
    outputs: tuple[torch.Tensor | None, ...],
    state: _CaptureState,
    alloc_rec: _AllocRecorder,
) -> _ReplayPlan | None:
    if state.has_kwargs or alloc_rec.unexpected_op or not state.calls:
        return None

    input_lookup: dict[tuple[int, tuple[int, ...], tuple[int, ...], torch.dtype], int] = {}
    for idx, t in enumerate(inputs):
        if t is not None:
            input_lookup[(t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype)] = idx

    buf_specs: list[_BufSpec] = []
    ptr_to_buf: dict[tuple[int, tuple[int, ...], tuple[int, ...], torch.dtype], int] = {}

    def _register_buf(t: torch.Tensor) -> int | None:
        sig = (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype)
        existing = ptr_to_buf.get(sig)
        if existing is not None:
            return existing
        rec = alloc_rec.allocs.get(t.data_ptr())
        if rec is None:
            return None
        r_shape, r_stride, r_dtype, r_zeroed, r_contig = rec
        if tuple(r_shape) != sig[1] or tuple(r_stride) != sig[2] or r_dtype is not sig[3]:
            return None
        buf_idx = len(buf_specs)
        buf_specs.append(_BufSpec(tuple(r_shape), tuple(r_stride), r_dtype, r_zeroed, r_contig))
        ptr_to_buf[sig] = buf_idx
        return buf_idx

    def _encode_arg(arg: Any) -> tuple[Any, ...] | None:
        if isinstance(arg, torch.Tensor):
            sig = (arg.data_ptr(), tuple(arg.shape), tuple(arg.stride()), arg.dtype)
            in_idx = input_lookup.get(sig)
            if in_idx is not None:
                return (0, in_idx, not arg.requires_grad)
            buf_idx = _register_buf(arg)
            return None if buf_idx is None else (1, buf_idx, False)
        if _is_plain_const(arg):
            return (2, arg, False)
        if isinstance(arg, tuple):
            cls = type(arg)
            if cls is not tuple and not hasattr(cls, "_fields"):
                return None
            children = []
            all_const = True
            for item in arg:
                enc = _encode_arg(item)
                if enc is None:
                    return None
                if enc[0] != 2:
                    all_const = False
                children.append(enc)
            if all_const:
                return (2, arg, False)
            return (3, cls, tuple(children))
        return None

    recorded_calls: list[tuple[Any, tuple[tuple[Any, ...], ...]]] = []
    for fn, call_args in state.calls:
        arg_specs: list[tuple[Any, ...]] = []
        for arg in call_args:
            enc = _encode_arg(arg)
            if enc is None:
                return None
            arg_specs.append(enc)
        recorded_calls.append((fn, tuple(arg_specs)))

    out_bufs: list[int | None] = []
    for out_t in outputs:
        if out_t is None:
            out_bufs.append(None)
        else:
            sig = (out_t.data_ptr(), tuple(out_t.shape), tuple(out_t.stride()), out_t.dtype)
            buf_idx = ptr_to_buf.get(sig)
            if buf_idx is None:
                return None
            out_bufs.append(buf_idx)

    return _ReplayPlan(tuple(buf_specs), tuple(recorded_calls), tuple(out_bufs))


def _eval_arg(
    spec: tuple[Any, ...],
    inputs: tuple[torch.Tensor | None, ...],
    bufs: list[torch.Tensor],
    detached: dict[int, torch.Tensor],
) -> Any:
    kind = spec[0]
    if kind == 0:
        val = spec[1]
        t = inputs[val]
        if spec[2] and t is not None and t.requires_grad:
            dt = detached.get(val)
            if dt is None:
                dt = t.detach()
                detached[val] = dt
            return dt
        return t
    if kind == 1:
        return bufs[spec[1]]
    if kind == 2:
        return spec[1]
    cls = spec[1]
    items = [_eval_arg(child, inputs, bufs, detached) for child in spec[2]]
    return tuple(items) if cls is tuple else cls(*items)


def _execute_plan(
    plan: _ReplayPlan,
    inputs: tuple[torch.Tensor | None, ...],
    device: torch.device,
) -> tuple[torch.Tensor | None, ...]:
    bufs: list[torch.Tensor] = []
    for spec in plan.buffers:
        if spec.zeroed:
            if spec.contiguous:
                bufs.append(torch.zeros(spec.shape, dtype=spec.dtype, device=device))
            else:
                bufs.append(torch.empty_strided(spec.shape, spec.stride, dtype=spec.dtype, device=device).zero_())
        elif spec.contiguous:
            bufs.append(torch.empty(spec.shape, dtype=spec.dtype, device=device))
        else:
            bufs.append(torch.empty_strided(spec.shape, spec.stride, dtype=spec.dtype, device=device))

    detached: dict[int, torch.Tensor] = {}
    for fn, arg_specs in plan.calls:
        fn(*(_eval_arg(spec, inputs, bufs, detached) for spec in arg_specs))

    return tuple(bufs[i] if i is not None else None for i in plan.output_bufs)


class _FastFA4Func(torch.autograd.Function):
    """Thin autograd wrapper replaying captured FA4 TVM-FFI forward and backward plans."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        learnable_sink: torch.Tensor | None,
        cu_seqlens_q: torch.Tensor | None,
        cu_seqlens_k: torch.Tensor | None,
        max_seqlen_q: int | None,
        max_seqlen_k: int | None,
        softmax_scale: float | None,
        causal: bool,
        window_left: int | None,
        window_right: int | None,
        pack_gqa: bool | None,
        return_lse: bool,
        interface_mod: Any,
        fwd_key: tuple[Any, ...],
        bwd_base_key: tuple[Any, ...],
    ):
        needs_lse = return_lse or q.requires_grad or k.requires_grad or v.requires_grad

        def _cold_fwd():
            return interface_mod._flash_attn_fwd(
                q,
                k,
                v,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                softmax_scale=softmax_scale,
                causal=causal,
                window_size_left=window_left,
                window_size_right=window_right,
                learnable_sink=learnable_sink,
                pack_gqa=pack_gqa,
                return_lse=needs_lse,
            )

        plan = _fa4_fwd_cache.get(fwd_key)
        inputs = (q, k, v, learnable_sink, cu_seqlens_q, cu_seqlens_k)
        if isinstance(plan, _ReplayPlan):
            out, lse = _execute_plan(plan, inputs, q.device)
            if fwd_key not in _verified_fwd_keys:
                ref_res = _cold_fwd()
                ref_out, ref_lse = ref_res[0], ref_res[1]
                if _tensors_bitwise_equal(out, ref_out) and _tensors_bitwise_equal(lse, ref_lse):
                    _verified_fwd_keys.add(fwd_key)
                else:
                    logger.warning(
                        "FA4 fast dispatch forward self-check mismatch "
                        f"(out_max_abs={_tensor_max_abs(out, ref_out):.3e}, "
                        f"lse_max_abs={_tensor_max_abs(lse, ref_lse):.3e}); demoting key to stock path"
                    )
                    _fa4_fwd_cache[fwd_key] = _UNSUPPORTED
                    out, lse = ref_out, ref_lse
        elif plan is _UNSUPPORTED:
            res = _cold_fwd()
            out, lse = res[0], res[1]
        else:
            res, state, alloc_rec = _run_with_capture(interface_mod, _cold_fwd)
            out, lse = res[0], res[1]
            if not state.did_compile:
                captured = _compile_plan(inputs, (out, lse), state, alloc_rec)
                if len(_fa4_fwd_cache) >= _MAX_PLAN_CACHE:
                    _fa4_fwd_cache.clear()
                    _verified_fwd_keys.clear()
                _fa4_fwd_cache[fwd_key] = captured if captured is not None else _UNSUPPORTED

        ctx.save_for_backward(q, k, v, learnable_sink, out, lse, cu_seqlens_q, cu_seqlens_k)
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_left = window_left
        ctx.window_right = window_right
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.return_lse = return_lse
        ctx.interface_mod = interface_mod
        ctx.bwd_base_key = bwd_base_key
        ctx.set_materialize_grads(False)
        return out, lse

    @staticmethod
    def backward(ctx, dout: torch.Tensor | None, dlse: torch.Tensor | None):
        q, k, v, learnable_sink, out, lse, cu_seqlens_q, cu_seqlens_k = ctx.saved_tensors
        if not ctx.return_lse:
            dlse = None
        if dout is None:
            dout = torch.zeros_like(out)
        interface_mod = ctx.interface_mod

        def _cold_bwd():
            return interface_mod._flash_attn_bwd(
                q,
                k,
                v,
                out,
                dout,
                lse,
                ctx.softmax_scale,
                ctx.causal,
                0.0,
                window_size_left=ctx.window_left,
                window_size_right=ctx.window_right,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=ctx.max_seqlen_q,
                max_seqlen_k=ctx.max_seqlen_k,
                deterministic=False,
                dlse=dlse,
                learnable_sink=learnable_sink,
            )

        can_fast = (
            fast_dispatch_enabled()
            and type(dout) is torch.Tensor
            and dout.is_cuda
            and dout.dtype is q.dtype
            and _aligned_16(dout, 7)
            and (
                dlse is None
                or (
                    type(dlse) is torch.Tensor
                    and dlse.is_cuda
                    and dlse.dtype is torch.float32
                    and _aligned_16(dlse, 3)
                )
            )
            and not torch.compiler.is_compiling()
            and not os.environ.get("FLASH_ATTENTION_DETERMINISTIC")
        )
        if can_fast:
            bwd_key = (
                ctx.bwd_base_key,
                tuple(dout.stride()),
                tuple(dlse.stride()) if dlse is not None else None,
                os.environ.get("FLASH_ATTENTION_SM100_BACKEND"),
                os.environ.get("FLASH_ATTENTION_BWD_PACK_GQA"),
                os.environ.get("FLASH_ATTENTION_BWD_TILE_N"),
                os.environ.get("FLASH_ATTENTION_BWD_HEAD_LOOP"),
                os.environ.get("FLASH_ATTENTION_DISABLE_2CTA"),
            )
            plan = _fa4_bwd_cache.get(bwd_key)
            inputs = (q, k, v, learnable_sink, out, dout, lse, dlse, cu_seqlens_q, cu_seqlens_k)
            if isinstance(plan, _ReplayPlan):
                dq, dk, dv = _execute_plan(plan, inputs, q.device)
                if bwd_key not in _verified_bwd_keys:
                    ref_res = _cold_bwd()
                    ref_dq, ref_dk, ref_dv = ref_res[0], ref_res[1], ref_res[2]
                    if (
                        _tensors_bitwise_equal(dq, ref_dq)
                        and _tensors_bitwise_equal(dk, ref_dk)
                        and _tensors_bitwise_equal(dv, ref_dv)
                    ):
                        _verified_bwd_keys.add(bwd_key)
                    else:
                        ref2_res = _cold_bwd()
                        ref2_dq, ref2_dk, ref2_dv = ref2_res[0], ref2_res[1], ref2_res[2]
                        ok_q, dq_d, sq_d = _bwd_matches_within_stock_noise(dq, ref_dq, ref2_dq)
                        ok_k, dk_d, sk_d = _bwd_matches_within_stock_noise(dk, ref_dk, ref2_dk)
                        ok_v, dv_d, sv_d = _bwd_matches_within_stock_noise(dv, ref_dv, ref2_dv)
                        if ok_q and ok_k and ok_v:
                            _verified_bwd_keys.add(bwd_key)
                            logger.info(
                                "FA4 fast dispatch backward self-check verified within stock nondeterminism "
                                f"(replay dq/dk/dv={dq_d:.3e}/{dk_d:.3e}/{dv_d:.3e}, "
                                f"stock_repeat={sq_d:.3e}/{sk_d:.3e}/{sv_d:.3e})"
                            )
                        else:
                            logger.warning(
                                "FA4 fast dispatch backward self-check mismatch "
                                f"(replay dq/dk/dv={dq_d:.3e}/{dk_d:.3e}/{dv_d:.3e}, "
                                f"stock_repeat={sq_d:.3e}/{sk_d:.3e}/{sv_d:.3e}); demoting key to stock path"
                            )
                            _fa4_bwd_cache[bwd_key] = _UNSUPPORTED
                            dq, dk, dv = ref_dq, ref_dk, ref_dv
                return (dq, dk, dv, None, *((None,) * 13))
            if plan is not _UNSUPPORTED:
                res, state, alloc_rec = _run_with_capture(interface_mod, _cold_bwd)
                dq, dk, dv = res[0], res[1], res[2]
                if not state.did_compile:
                    captured = _compile_plan(inputs, (dq, dk, dv), state, alloc_rec)
                    if len(_fa4_bwd_cache) >= _MAX_PLAN_CACHE:
                        _fa4_bwd_cache.clear()
                        _verified_bwd_keys.clear()
                    _fa4_bwd_cache[bwd_key] = captured if captured is not None else _UNSUPPORTED
                return (dq, dk, dv, None, *((None,) * 13))

        res = _cold_bwd()
        dq, dk, dv = res[0], res[1], res[2]
        return (dq, dk, dv, None, *((None,) * 13))


def _resolve_interface_module() -> Any | None:
    try:
        import flash_attn.cute.interface as iface  # noqa: PLC0415 — optional, Blackwell-only dependency
    except ImportError:
        return None
    if hasattr(iface, "_flash_attn_fwd") and hasattr(iface, "_flash_attn_bwd"):
        return iface
    return None


def _with_fast_dispatch(fn: Any, varlen: bool) -> Any:
    allowed_kwargs = _ALLOWED_VARLEN_KWARGS if varlen else _ALLOWED_DENSE_KWARGS
    interface_mod = _resolve_interface_module()

    @functools.wraps(fn)
    def wrapped(q, k, v, *args, **kwargs):
        if (
            interface_mod is None
            or args
            or not fast_dispatch_enabled()
            or not (kwargs.keys() <= allowed_kwargs)
            or type(q) is not torch.Tensor
            or type(k) is not torch.Tensor
            or type(v) is not torch.Tensor
            or not (q.is_cuda and k.is_cuda and v.is_cuda)
            or q.dtype is not k.dtype
            or q.dtype is not v.dtype
            or (q.dtype is not torch.bfloat16 and q.dtype is not torch.float16)
            or q.numel() == 0
            or k.numel() == 0
            or k is v
            or not (_aligned_16(q, 7) and _aligned_16(k, 7) and _aligned_16(v, 7))
            or torch.compiler.is_compiling()
            or os.environ.get("FLASH_ATTENTION_DETERMINISTIC")
        ):
            return fn(q, k, v, *args, **kwargs)

        sink = kwargs.get("learnable_sink")
        if (
            kwargs.get("deterministic", False)
            or kwargs.get("softcap", 0.0) not in (0.0, None)
            or kwargs.get("num_splits", 1) != 1
            or (
                sink is not None
                and (
                    type(sink) not in _PLAIN_TENSOR_TYPES
                    or not sink.is_cuda
                    or sink.requires_grad
                    or sink.ndim != 1
                    or sink.dtype not in _SINK_DTYPES
                    or sink.stride(0) != 1
                    or (sink.data_ptr() & 15) != 0
                )
            )
        ):
            return fn(q, k, v, *args, **kwargs)

        cu_q = kwargs.get("cu_seqlens_q") if varlen else None
        cu_k = kwargs.get("cu_seqlens_k") if varlen else None
        max_q = kwargs.get("max_seqlen_q") if varlen else None
        max_k = kwargs.get("max_seqlen_k") if varlen else None
        if varlen and (
            type(cu_q) is not torch.Tensor
            or type(cu_k) is not torch.Tensor
            or not (cu_q.is_cuda and cu_k.is_cuda)
            or cu_q.dtype is not torch.int32
            or cu_k.dtype is not torch.int32
            or cu_q.stride(0) != 1
            or cu_k.stride(0) != 1
            or (cu_q.data_ptr() & 15) != 0
            or (cu_k.data_ptr() & 15) != 0
            or cu_q.shape[0] - 1 > _MAX_VARLEN_BATCH
            or cu_k.shape[0] - 1 > _MAX_VARLEN_BATCH
            or torch.is_tensor(max_q)
            or torch.is_tensor(max_k)
        ):
            return fn(q, k, v, *args, **kwargs)

        window = kwargs.get("window_size") or (None, None)
        window_left, window_right = window[0], window[1]
        softmax_scale = kwargs.get("softmax_scale")
        causal = bool(kwargs.get("causal", False))
        pack_gqa = kwargs.get("pack_gqa")
        return_lse = bool(kwargs.get("return_lse", False))
        needs_lse = return_lse or q.requires_grad or k.requires_grad or v.requires_grad

        base_key = (
            varlen,
            q.device.index,
            q.dtype,
            tuple(q.shape),
            tuple(q.stride()),
            tuple(k.shape),
            tuple(k.stride()),
            tuple(v.shape),
            tuple(v.stride()),
            (sink.dtype, sink.shape[0]) if sink is not None else None,
            cu_q.shape[0] if cu_q is not None else None,
            cu_k.shape[0] if cu_k is not None else None,
            (cu_q is cu_k) if varlen else False,
            max_q,
            max_k,
            softmax_scale,
            causal,
            window_left,
            window_right,
            pack_gqa,
            os.environ.get("FLASH_ATTENTION_ARCH"),
            os.environ.get("FLASH_ATTENTION_NUM_SMS"),
        )
        fwd_key = (base_key, needs_lse, os.environ.get("FLASH_ATTENTION_SM100_BACKEND"))
        return _FastFA4Func.apply(
            q,
            k,
            v,
            sink,
            cu_q,
            cu_k,
            max_q,
            max_k,
            softmax_scale,
            causal,
            window_left,
            window_right,
            pack_gqa,
            return_lse,
            interface_mod,
            fwd_key,
            base_key,
        )

    return wrapped


def install_fa4_fast_dispatch() -> bool:
    """Install cached TVM-FFI fast dispatch on FA4's dense and varlen entry points (idempotent, version-pinned)."""
    version = _installed_fa4_version()
    if version not in _VERIFIED_FA4_VERSIONS:
        if version not in _warned_version_mismatch:
            _warned_version_mismatch.add(version)
            logger.info(
                f"Skipping FA4 fast dispatch: installed {_VERIFIED_FA4_DIST}={version!r} "
                f"is not in verified versions {sorted(_VERIFIED_FA4_VERSIONS)}"
            )
        return False
    return install_fa4_entry_point_wrapper(
        _FA4_FAST_DISPATCH_ATTR,
        _with_fast_dispatch,
        "cached TVM-FFI fast dispatch",
    )
