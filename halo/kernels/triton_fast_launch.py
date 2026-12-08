"""Direct cached launcher for warmed Triton kernels, bypassing per-call Python argument binding and cache hashing."""

from __future__ import annotations

import os
from typing import Any

import torch

from halo.env import env_flag

try:
    import triton as _triton
    from triton import knobs as _triton_knobs
except ImportError:  # pragma: no cover
    _triton = None
    _triton_knobs = None

_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_runtime_knobs = getattr(_triton_knobs, "runtime", None) if _triton_knobs is not None else None

_I32_MIN = -(1 << 31)
_I32_MAX = (1 << 31) - 1
_U32_MAX = (1 << 32) - 1
_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1
_U64_MAX = (1 << 64) - 1

# Maps (jit_fn, device_index, cache_key) -> cached direct-launch entry or None (ineligible).
_triton_launch_cache: dict[tuple[Any, ...], tuple[Any, ...] | None] = {}
_MAX_CACHE_ENTRIES = 1024


def fast_dispatch_enabled() -> bool:
    """Resolved ``HALO_FAST_DISPATCH`` flag (default on; ``0`` restores stock Python dispatch wrappers)."""
    return env_flag("HALO_FAST_DISPATCH", True)


def clear_triton_fast_launch_cache() -> None:
    """Clear the cached direct Triton launchers (intended for tests)."""
    _triton_launch_cache.clear()


def _current_stream_handle(device_index: int) -> int:
    if _get_raw_stream is not None:
        return _get_raw_stream(device_index)
    return _triton.runtime.driver.active.get_current_stream(device_index)


def _hook_empty(hook: Any) -> bool:
    if hook is None:
        return True
    calls = getattr(hook, "calls", None)
    return calls is not None and len(calls) == 0


def _hooks_inactive() -> bool:
    if _runtime_knobs is None:
        return True
    return (
        _hook_empty(_runtime_knobs.launch_enter_hook)
        and _hook_empty(_runtime_knobs.launch_exit_hook)
        and not _runtime_knobs.debug
        and not getattr(_runtime_knobs, "interpret", False)
    )


def _int_type_tag(val: int) -> int | None:
    """Match Triton's runtime integer type buckets (i32, u32, i64, u64)."""
    if _I32_MIN <= val <= _I32_MAX:
        return 0
    if 0 <= val <= _U32_MAX:
        return 1
    if _I64_MIN <= val <= _I64_MAX:
        return 2
    if 0 <= val <= _U64_MAX:
        return 3
    return None


def _build_launch_entry(jit_fn: Any, compiled: Any, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
    """Inspect a freshly launched CompiledKernel and build a guarded direct-launch tuple, or None if ineligible."""
    if compiled is None or getattr(jit_fn, "pre_run_hooks", None):
        return None
    params = getattr(jit_fn, "params", None)
    if params is None or len(params) != len(args):
        return None
    src = getattr(compiled, "src", None)
    sig = getattr(src, "signature", None) if src is not None else None
    if sig is not None and len(sig) != len(args):
        return None
    init_handles = getattr(compiled, "_init_handles", None)
    if callable(init_handles):
        init_handles()
    run = getattr(compiled, "run", None)
    func = getattr(compiled, "function", None)
    packed_meta = getattr(compiled, "packed_metadata", None)
    if not callable(run) or func is None or packed_meta is None:
        return None

    # Record exact dtype, alignment, integer width/specialization, and non-None guards for every runtime parameter
    # so a cached cubin is never launched on inputs that violate its compiled assumptions.
    dtype_checks: list[tuple[int, torch.dtype]] = []
    align16_indices: list[int] = []
    int_checks: list[tuple[int, bool, bool, bool, int]] = []
    non_none_indices: list[int] = []
    constexpr_checks: list[tuple[int, Any]] = []
    for idx, (param, val) in enumerate(zip(params, args, strict=True)):
        if getattr(param, "is_constexpr", False):
            constexpr_checks.append((idx, val))
            continue
        if val is None:
            return None
        if isinstance(val, torch.Tensor):
            dtype_checks.append((idx, val.dtype))
            if not getattr(param, "do_not_specialize_on_alignment", False) and (val.data_ptr() & 15) == 0:
                align16_indices.append(idx)
        elif isinstance(val, int) and not isinstance(val, bool):
            int_tag = _int_type_tag(val)
            if int_tag is None:
                return None
            specialize = not getattr(param, "do_not_specialize", False)
            int_checks.append((idx, specialize, val == 1, (val & 15) == 0, int_tag))
        else:
            non_none_indices.append(idx)

    pid = getattr(compiled, "_module_pid", os.getpid())
    guards = (
        tuple(dtype_checks),
        tuple(align16_indices),
        tuple(int_checks),
        tuple(non_none_indices),
        tuple(constexpr_checks),
    )

    # Portable Triton 3.x CompiledKernel.run direct call (avoids private CudaLauncher.launch ABI).
    return (pid, run, func, packed_meta, guards)


def _guards_match(args: tuple[Any, ...], guards: tuple[Any, ...]) -> bool:
    dtype_checks, align16_indices, int_checks, non_none_indices, constexpr_checks = guards
    for idx, exp_dtype in dtype_checks:
        val = args[idx]
        if not isinstance(val, torch.Tensor) or val.dtype is not exp_dtype:
            return False
    for idx in align16_indices:
        if (args[idx].data_ptr() & 15) != 0:
            return False
    for idx, specialize, exp_eq1, exp_div16, exp_tag in int_checks:
        val = args[idx]
        if not isinstance(val, int) or isinstance(val, bool):
            return False
        if exp_tag == 0:
            if not (_I32_MIN <= val <= _I32_MAX):
                return False
        elif _int_type_tag(val) != exp_tag:
            return False
        if specialize:
            if (val == 1) != exp_eq1:
                return False
            if exp_div16 and (val & 15) != 0:
                return False
    for idx in non_none_indices:
        if args[idx] is None:
            return False
    for idx, exp_val in constexpr_checks:  # noqa: SIM110 — hot-path loop avoids generator allocation
        if args[idx] != exp_val:
            return False
    return True


def launch_triton_fast(
    jit_fn: Any,
    grid: tuple[int, ...],
    cache_key: tuple[Any, ...],
    args: tuple[Any, ...],
    *,
    device_index: int | None,
    kwargs: dict[str, Any] | None = None,
) -> None:
    """Launch ``jit_fn`` on ``grid`` with positional ``args`` (all kernel params in signature order).

    Uses a direct cached ``CompiledKernel.run`` launch when ``HALO_FAST_DISPATCH`` is enabled and all compiled
    specialization guards match; otherwise falls back to ``jit_fn[grid](*args, **kwargs)``.
    """
    if (
        device_index is not None
        and fast_dispatch_enabled()
        and not torch.compiler.is_compiling()
        and _hooks_inactive()
    ):
        full_key = (jit_fn, device_index, cache_key)
        entry = _triton_launch_cache.get(full_key)
        if entry is not None:
            pid, launch_fn, func, packed_meta, guards = entry
            if pid == os.getpid() and _guards_match(args, guards):
                stream = _current_stream_handle(device_index)
                gx = grid[0]
                gy = grid[1] if len(grid) > 1 else 1
                gz = grid[2] if len(grid) > 2 else 1
                launch_fn(gx, gy, gz, stream, func, packed_meta, None, None, None, *args)
                return
        elif full_key not in _triton_launch_cache:
            compiled = jit_fn[grid](*args, **(kwargs or {}))
            if len(_triton_launch_cache) >= _MAX_CACHE_ENTRIES:
                _triton_launch_cache.clear()
            _triton_launch_cache[full_key] = _build_launch_entry(jit_fn, compiled, args)
            return

    if kwargs:
        jit_fn[grid](*args, **kwargs)
    else:
        jit_fn[grid](*args)
