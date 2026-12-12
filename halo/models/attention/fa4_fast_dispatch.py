"""Cached TVM-FFI fast dispatch for FlashAttention-4 (``flash_attn.cute``) dense and varlen entry points."""

from __future__ import annotations

import functools
import importlib.metadata
import logging
import math
import os
import threading
from dataclasses import dataclass
from typing import Any

import torch
from torch.overrides import TorchFunctionMode

from halo.kernels.triton_fast_launch import fast_dispatch_enabled
from halo.models.attention.fa4_entry_points import install_fa4_entry_point_wrapper
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_FA4_FAST_DISPATCH_ATTR = "_halo_fa4_fast_dispatch"
_VERIFIED_FA4_DIST = "flash-attn-4"
_VERIFIED_FA4_VERSIONS = frozenset({"4.0.0b37"})
# Exact datacenter Blackwell capabilities verified or targeted for FA4 b37; excludes SM110/SM12x/SM90.
_VERIFIED_CAPS = frozenset({(10, 0), (10, 3)})
_MAX_PLAN_CACHE = 64
# Conservative varlen batch cap (b37 switches to tile-cumsum tables past BIN_BATCH_SEARCH_THRESH = 256);
# larger batches are GPU-bound and stay on the stock path.
_MAX_VARLEN_BATCH = 16
# Require 1 GiB free+slack headroom above self-check extra tensors so step-1 verification never OOMs at max batch.
_SELF_CHECK_HEADROOM_BYTES = 1 << 30
# Scale-aware ULP tolerance for nondeterministic SM100/SM103 GQA atomicAdd dK/dV backward (dQ/out/lse stay bitwise).
_BWD_DKDV_MAX_ULPS = 8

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
_VARLEN_SELF_CHECK_SHAPES = 2
_capture_lock = threading.RLock()
_fa4_fwd_cache: dict[tuple[Any, ...], Any] = {}
_fa4_bwd_cache: dict[tuple[Any, ...], Any] = {}
_verified_fwd_keys: set[tuple[Any, ...]] = set()
_verified_bwd_keys: set[tuple[Any, ...]] = set()
_verified_varlen_fwd: dict[tuple[Any, ...], set[tuple[Any, ...]]] = {}
_verified_varlen_bwd: dict[tuple[Any, ...], set[tuple[Any, ...]]] = {}
_self_check_skips: dict[str, int] = {"fwd": 0, "bwd": 0}
_warned_version_mismatch: set[str | None] = set()


def clear_fa4_fast_dispatch_cache() -> None:
    """Clear cached FA4 forward/backward replay plans and verification state (intended for tests)."""
    _fa4_fwd_cache.clear()
    _fa4_bwd_cache.clear()
    _verified_fwd_keys.clear()
    _verified_bwd_keys.clear()
    _verified_varlen_fwd.clear()
    _verified_varlen_bwd.clear()
    _self_check_skips["fwd"] = 0
    _self_check_skips["bwd"] = 0
    _warned_version_mismatch.clear()


def _varlen_family(base_key: tuple[Any, ...]) -> tuple[Any, ...] | None:
    """Shape-independent structural family for a varlen ``base_key``, or ``None`` for dense keys."""
    if not base_key[0]:
        return None
    return (
        base_key[1],
        base_key[2],
        base_key[3][-2:],
        base_key[5][-2:],
        base_key[7][-2:],
        base_key[9],
        base_key[12],
        *base_key[15:],
    )


def _store_plan(cache: dict[tuple[Any, ...], Any], key: tuple[Any, ...], plan: Any, *, is_varlen: bool) -> None:
    if len(cache) >= _MAX_PLAN_CACHE:
        if not is_varlen:
            return
        evict = next((k for k in cache if k[0][0]), None)
        if evict is None:
            return
        cache.pop(evict, None)
    cache[key] = plan


def _installed_fa4_version() -> str | None:
    try:
        return importlib.metadata.version(_VERIFIED_FA4_DIST)
    except importlib.metadata.PackageNotFoundError:
        return None


def _fa4_deterministic_env() -> bool:
    return os.environ.get("FLASH_ATTENTION_DETERMINISTIC", "0") == "1"


def _aligned_16(tensor: torch.Tensor, elem_align_mask: int) -> bool:
    """True when ``tensor`` meets FA4's 16-byte pointer and leading-stride ABI without copying."""
    strides = tensor.stride()
    return (tensor.data_ptr() & 15) == 0 and strides[-1] == 1 and all((s & elem_align_mask) == 0 for s in strides[:-1])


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
    return float((a.float() - b.float()).abs().max())


def _ulp_lowprec(ref: torch.Tensor) -> float:
    if ref.numel() == 0:
        return 0.0
    max_val = float(ref.abs().max())
    if max_val == 0.0:
        return 0.0
    if not math.isfinite(max_val):
        return float("nan")
    mantissa_bits = 7 if ref.dtype is torch.bfloat16 else 10
    return 2.0 ** (math.floor(math.log2(max_val)) - mantissa_bits)


def _grad_within_ulp(got: torch.Tensor, ref: torch.Tensor) -> tuple[bool, float, float]:
    """Accept bitwise match or scale-aware <= ``_BWD_DKDV_MAX_ULPS`` ulps of ``max|ref|`` (rejects NaN/Inf)."""
    if _tensors_bitwise_equal(got, ref):
        return True, 0.0, 0.0
    if got.shape != ref.shape or got.dtype != ref.dtype:
        return False, float("inf"), 0.0
    if not (bool(torch.isfinite(got).all()) and bool(torch.isfinite(ref).all())):
        return False, float("inf"), 0.0
    diff = float((got.float() - ref.float()).abs().max())
    bound = _BWD_DKDV_MAX_ULPS * _ulp_lowprec(ref)
    return diff <= bound, diff, bound


_dkdv_within_ulp = _grad_within_ulp


def _has_self_check_headroom(device: torch.device, extra_bytes: int) -> bool:
    if device.type != "cuda":
        return True
    free, _ = torch.cuda.mem_get_info(device)
    slack = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return free + slack >= extra_bytes + _SELF_CHECK_HEADROOM_BYTES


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
        zeroed = func in _ALLOC_ZERO_FUNCS
        if zeroed or func in _ALLOC_EMPTY_FUNCS:
            if isinstance(res, torch.Tensor):
                ptr = res.data_ptr()
                if ptr in self.allocs:
                    self.unexpected_op = True
                else:
                    self.allocs[ptr] = (res.shape, res.stride(), res.dtype, zeroed, res.is_contiguous())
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

    def __getitem__(self, key: Any) -> Any:
        fn = self._wrapped[key]
        if not callable(fn):
            return fn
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
    *,
    cu_aliased: bool = False,
) -> _ReplayPlan | None:
    if state.has_kwargs or alloc_rec.unexpected_op or not state.calls:
        return None

    input_lookup: dict[tuple[int, tuple[int, ...], tuple[int, ...], torch.dtype], int] = {}
    non_none = 0
    for idx, t in enumerate(inputs):
        if t is not None:
            non_none += 1
            input_lookup[(t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype)] = idx
    # Only the keyed cu_q is cu_k alias is expected; fail closed if any other two input slots collide.
    if len(input_lookup) != non_none - (1 if cu_aliased else 0):
        return None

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
        if spec.contiguous:
            buf = (
                torch.zeros(spec.shape, dtype=spec.dtype, device=device)
                if spec.zeroed
                else torch.empty(spec.shape, dtype=spec.dtype, device=device)
            )
        else:
            buf = torch.empty_strided(spec.shape, spec.stride, dtype=spec.dtype, device=device)
            if spec.zeroed:
                buf.zero_()
        bufs.append(buf)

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
        is_varlen = bool(fwd_key[0][0])
        fwd_fam = (_varlen_family(fwd_key[0]), fwd_key[1]) if is_varlen else None
        inputs = (q, k, v, learnable_sink, cu_seqlens_q, cu_seqlens_k)
        if isinstance(plan, _ReplayPlan):
            is_verified = fwd_key in _verified_fwd_keys or (
                fwd_fam is not None and len(_verified_varlen_fwd.get(fwd_fam, ())) >= _VARLEN_SELF_CHECK_SHAPES
            )
            if is_verified:
                out, lse = _execute_plan(plan, inputs, q.device)
            else:
                extra_bytes = q.numel() * q.element_size() + ((q.numel() // q.shape[-1]) * 4 if needs_lse else 0)
                if not _has_self_check_headroom(q.device, extra_bytes):
                    _self_check_skips["fwd"] += 1
                    out, lse = _cold_fwd()[:2]
                else:
                    try:
                        out, lse = _execute_plan(plan, inputs, q.device)
                    except Exception as exc:
                        logger.warning(
                            f"FA4 fast dispatch forward replay raised {type(exc).__name__}: {exc}; demoting key"
                        )
                        _fa4_fwd_cache[fwd_key] = _UNSUPPORTED
                        if fwd_fam is not None:
                            _verified_varlen_fwd.pop(fwd_fam, None)
                        out, lse = _cold_fwd()[:2]
                    else:
                        ref_out, ref_lse = _cold_fwd()[:2]
                        if _tensors_bitwise_equal(out, ref_out) and _tensors_bitwise_equal(lse, ref_lse):
                            _verified_fwd_keys.add(fwd_key)
                            if fwd_fam is not None:
                                _verified_varlen_fwd.setdefault(fwd_fam, set()).add(fwd_key)
                        else:
                            logger.warning(
                                "FA4 fast dispatch forward self-check mismatch "
                                f"(out_max_abs={_tensor_max_abs(out, ref_out):.3e}, "
                                f"lse_max_abs={_tensor_max_abs(lse, ref_lse):.3e}); demoting key to stock path"
                            )
                            _fa4_fwd_cache[fwd_key] = _UNSUPPORTED
                            if fwd_fam is not None:
                                _verified_varlen_fwd.pop(fwd_fam, None)
                            out, lse = ref_out, ref_lse
        elif plan is _UNSUPPORTED or (not is_varlen and len(_fa4_fwd_cache) >= _MAX_PLAN_CACHE):
            out, lse = _cold_fwd()[:2]
        else:
            res, state, alloc_rec = _run_with_capture(interface_mod, _cold_fwd)
            out, lse = res[:2]
            if not state.did_compile:
                cu_aliased = cu_seqlens_q is not None and cu_seqlens_q is cu_seqlens_k
                captured = _compile_plan(inputs, (out, lse), state, alloc_rec, cu_aliased=cu_aliased)
                _store_plan(
                    _fa4_fwd_cache, fwd_key, captured if captured is not None else _UNSUPPORTED, is_varlen=is_varlen
                )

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
            and not _fa4_deterministic_env()
        )
        if can_fast:
            bwd_key = (
                ctx.bwd_base_key,
                tuple(dout.stride()),
                tuple(dlse.stride()) if dlse is not None else None,
                os.environ.get("FLASH_ATTENTION_BWD_PACK_GQA"),
                os.environ.get("FLASH_ATTENTION_BWD_TILE_N"),
                os.environ.get("FLASH_ATTENTION_HD256_GENERIC_BWD"),
            )
            plan = _fa4_bwd_cache.get(bwd_key)
            is_varlen = bool(bwd_key[0][0])
            bwd_fam = (_varlen_family(bwd_key[0]), bwd_key[3], bwd_key[4], bwd_key[5]) if is_varlen else None
            inputs = (q, k, v, learnable_sink, out, dout, lse, dlse, cu_seqlens_q, cu_seqlens_k)
            if isinstance(plan, _ReplayPlan):
                is_verified = bwd_key in _verified_bwd_keys or (
                    bwd_fam is not None and len(_verified_varlen_bwd.get(bwd_fam, ())) >= _VARLEN_SELF_CHECK_SHAPES
                )
                if is_verified:
                    dq, dk, dv = _execute_plan(plan, inputs, q.device)
                else:
                    extra_bytes = 2 * (q.numel() + k.numel() + v.numel()) * q.element_size()
                    if not _has_self_check_headroom(q.device, extra_bytes):
                        _self_check_skips["bwd"] += 1
                        dq, dk, dv = _cold_bwd()[:3]
                    else:
                        try:
                            dq, dk, dv = _execute_plan(plan, inputs, q.device)
                        except Exception as exc:
                            logger.warning(
                                f"FA4 fast dispatch backward replay raised {type(exc).__name__}: {exc}; demoting key"
                            )
                            _fa4_bwd_cache[bwd_key] = _UNSUPPORTED
                            if bwd_fam is not None:
                                _verified_varlen_bwd.pop(bwd_fam, None)
                            dq, dk, dv = _cold_bwd()[:3]
                        else:
                            ref_dq, ref_dk, ref_dv = _cold_bwd()[:3]
                            ok_q, dq_d, dq_b = _grad_within_ulp(dq, ref_dq)
                            ok_k, dk_d, dk_b = _grad_within_ulp(dk, ref_dk)
                            ok_v, dv_d, dv_b = _grad_within_ulp(dv, ref_dv)
                            if ok_q and ok_k and ok_v:
                                _verified_bwd_keys.add(bwd_key)
                                if bwd_fam is not None:
                                    _verified_varlen_bwd.setdefault(bwd_fam, set()).add(bwd_key)
                                if dq_d > 0.0 or dk_d > 0.0 or dv_d > 0.0:
                                    logger.info(
                                        "FA4 fast dispatch backward self-check verified within ULP bound "
                                        f"(dq={dq_d:.3e}<={dq_b:.3e}, dk={dk_d:.3e}<={dk_b:.3e}, "
                                        f"dv={dv_d:.3e}<={dv_b:.3e})"
                                    )
                            else:
                                logger.warning(
                                    "FA4 fast dispatch backward self-check mismatch "
                                    f"(dq={dq_d:.3e}/{dq_b:.3e}, "
                                    f"dk={dk_d:.3e}/{dk_b:.3e}, dv={dv_d:.3e}/{dv_b:.3e}); demoting key to stock path"
                                )
                                _fa4_bwd_cache[bwd_key] = _UNSUPPORTED
                                if bwd_fam is not None:
                                    _verified_varlen_bwd.pop(bwd_fam, None)
                                dq, dk, dv = ref_dq, ref_dk, ref_dv
                return (dq, dk, dv, None, *((None,) * 13))
            if plan is not _UNSUPPORTED and (is_varlen or len(_fa4_bwd_cache) < _MAX_PLAN_CACHE):
                res, state, alloc_rec = _run_with_capture(interface_mod, _cold_bwd)
                dq, dk, dv = res[:3]
                if not state.did_compile:
                    cu_aliased = cu_seqlens_q is not None and cu_seqlens_q is cu_seqlens_k
                    captured = _compile_plan(inputs, (dq, dk, dv), state, alloc_rec, cu_aliased=cu_aliased)
                    _store_plan(
                        _fa4_bwd_cache,
                        bwd_key,
                        captured if captured is not None else _UNSUPPORTED,
                        is_varlen=is_varlen,
                    )
                return (dq, dk, dv, None, *((None,) * 13))

        dq, dk, dv = _cold_bwd()[:3]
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
            or _fa4_deterministic_env()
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
        fwd_key = (base_key, needs_lse)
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
    """Install cached TVM-FFI fast dispatch on FA4's entry points (SM100/SM103 only, version-pinned, idempotent)."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in _VERIFIED_CAPS:
        return False
    version = _installed_fa4_version()
    if version not in _VERIFIED_FA4_VERSIONS:
        if version not in _warned_version_mismatch:
            _warned_version_mismatch.add(version)
            if is_global_main_process():
                logger.warning(
                    f"Skipping FA4 fast dispatch: installed {_VERIFIED_FA4_DIST}={version!r} "
                    f"is not in verified versions {sorted(_VERIFIED_FA4_VERSIONS)}"
                )
        return False
    return install_fa4_entry_point_wrapper(
        _FA4_FAST_DISPATCH_ATTR,
        _with_fast_dispatch,
        "cached TVM-FFI fast dispatch",
    )
