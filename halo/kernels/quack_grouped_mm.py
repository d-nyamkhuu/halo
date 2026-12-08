"""QuACK CuTe-DSL BF16/FP16 grouped GEMM backend (SM90, SM100/103 with CLC/2-CTA, and SM120).

Wraps QuACK's TVM-FFI compiled grouped GEMM kernels with precomputed unpadded ``cu_seqlens_m`` (2D×3D fwd/dgrad) and
``cu_seqlens_k`` (2D×2D->3D wgrad), shape-invariant plan caching, and per-architecture scheduling.
Gated per ``(major, minor)`` via ``HALO_QUACK_GROUPED_MM``."""

from __future__ import annotations

import inspect
import logging
import os
from dataclasses import dataclass
from functools import cache

import torch
import torch.nn.functional as F

from halo.env import env_flag, env_str, parse_flag
from halo.hardware import device_capability
from halo.kernels.moe_route_sort import get_cu_seqlens
from halo.kernels.triton_fast_launch import fast_dispatch_enabled
from halo.log import report_backend

logger = logging.getLogger(__name__)

# SM90 (H100/H200), SM100/103 (B200/B300), SM120/121 (RTX PRO 6000 / GB10).
# (12, 1) uses the same SM12x QuACK kernel family as (12, 0) but stays opt-in until measured.
_SUPPORTED_CAPS = ((9, 0), (10, 0), (10, 3), (12, 0), (12, 1))
_DEFAULT_ON_CAPS = ((9, 0), (10, 0), (10, 3), (12, 0))
_QUACK_ALIGN_BYTES = 16
_warned_sm90_dynamic: bool = False

# Per-call rows-per-local-expert (M / E_local) threshold at or above which SM90 (9, 0) uses software
# PersistenceMode.DYNAMIC (atomic GMEM tile counter) instead of static scheduling when HALO_QUACK_SM90_DYNAMIC
# is at its default "auto".
SM90_DYNAMIC_MIN_ROWS_PER_EXPERT = 2048

# Explicit states for the quack 0.6.4 ragged-TMA issue #243 patch check (M1 fail-closed).
PATCH_STATE_PATCHED = "PATCHED"
PATCH_STATE_FIXED_UPSTREAM = "FIXED_UPSTREAM"
PATCH_STATE_UNUSABLE = "UNUSABLE"
_quack_064_ragged_tma_state: str | None = None
# Versioned JIT disk-cache salt: bump the suffix whenever the patch body below changes, so persistent caches
# never serve .o files built from an older patch.
_QUACK_243_FINGERPRINT_SALT = "_halo_quack243_v1"


@dataclass(frozen=True)
class QuackScheduleConfig:
    """Resolved QuACK kernel tile, cluster, and scheduler parameters."""

    tile_m: int
    tile_n: int
    cluster_m: int
    cluster_n: int
    pingpong: bool
    persistent: bool
    dynamic_scheduler: bool
    max_swizzle_size: int = 8


# Pre-allocated schedule singletons so hot-path grouped GEMM dispatch avoids per-call dataclass construction.
_SCHED_SM120 = QuackScheduleConfig(
    tile_m=128, tile_n=128, cluster_m=1, cluster_n=1, pingpong=True, persistent=True, dynamic_scheduler=True
)
_SCHED_SM90_STATIC = QuackScheduleConfig(
    tile_m=128, tile_n=192, cluster_m=2, cluster_n=1, pingpong=True, persistent=True, dynamic_scheduler=False
)
_SCHED_SM90_DYNAMIC = QuackScheduleConfig(
    tile_m=128, tile_n=192, cluster_m=2, cluster_n=1, pingpong=True, persistent=True, dynamic_scheduler=True
)
_SCHED_SM100_CLC = QuackScheduleConfig(
    tile_m=256, tile_n=256, cluster_m=2, cluster_n=1, pingpong=False, persistent=True, dynamic_scheduler=True
)
_SCHED_SM100_STATIC = QuackScheduleConfig(
    tile_m=256, tile_n=256, cluster_m=2, cluster_n=1, pingpong=False, persistent=True, dynamic_scheduler=False
)
_SCHED_FALLBACK = QuackScheduleConfig(
    tile_m=128, tile_n=128, cluster_m=1, cluster_n=1, pingpong=False, persistent=True, dynamic_scheduler=False
)

_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)


# Shape-invariant thin-dispatch cache:
# key -> (compiled_fn, epi_args, sched_args, launch_arity, make_varlen, sem_cfg)
# where sem_cfg is None for static/CLC plans or (max_clusters, max_swizzle, make_scheduler_args, sem_sched_cache)
# for SM90 PersistenceMode.DYNAMIC plans that need a stream-ordered zeroed tile_count_semaphore per launch.
_fast_plan_cache: dict[tuple, tuple] = {}

# Persistent per-(device_index, cuda_stream) 1-element int32 tile counter for SM90 PersistenceMode.DYNAMIC.
# Keyed by CUDA stream so concurrent main-stream GEMMs and side-stream EP wgrad never race on the counter,
# and kept alive so TVM-FFI raw data_ptr() launches never reference reclaimed caching-allocator blocks.
_sm90_tile_semaphores: dict[tuple[int, int], torch.Tensor] = {}


def _report_backend(component: str, choice: str, **detail: object) -> None:
    report_backend(component, choice, **detail)


def _format_schedule(sched: QuackScheduleConfig, cap: tuple[int, int]) -> str:
    mode = ("clc" if cap[0] >= 10 else "dynamic") if sched.dynamic_scheduler else "static"
    return f"{sched.tile_m}x{sched.tile_n},c{sched.cluster_m}x{sched.cluster_n},{mode}"


def clear_quack_fast_cache() -> None:
    """Clear the shape-invariant QuACK fast-dispatch cache."""
    _fast_plan_cache.clear()


def _current_cuda_stream_id(device_index: int) -> int:
    if _get_raw_stream is not None:
        return int(_get_raw_stream(device_index))
    return int(torch.cuda.current_stream(device_index).cuda_stream)


def _acquire_zeroed_tile_semaphore(device: torch.device) -> torch.Tensor:
    """Return a stream-local 1-element int32 tile counter zeroed on the current CUDA stream."""
    dev_idx = int(device.index or 0)
    key = (dev_idx, _current_cuda_stream_id(dev_idx))
    sem = _sm90_tile_semaphores.get(key)
    if sem is None:
        sem = torch.zeros(1, dtype=torch.int32, device=device)
        _sm90_tile_semaphores[key] = sem
    else:
        sem.zero_()
    return sem


def _ensure_quack_064_ragged_tma_patch(device_index: int) -> str:
    """Verify or apply the Dao-AILab/quack#243 / PR #250 ragged-TMA fix, failing closed on any mismatch.

    In quack 0.6.4, ``copy_utils.create_ragged_tensor_for_tma(..., ptr_shift=False)`` gives the two wraparound
    extra dims ``(MAX_INT, MAX_INT)`` extents, which faults with ``cudaErrorIllegalAddress`` on Blackwell TMA
    loads near the end of a CUDA virtual memory mapping. Upstream PR #250 tightens those extents to
    ``(BIG_INT + 1, T.shape[ragged_dim] + 1)``. Because ``quack.cache.jit`` hashes only on-disk ``.py`` files,
    patching also salts ``_compute_source_fingerprint`` so patched ``.o`` objects never collide on disk.

    Returns ``PATCH_STATE_PATCHED``, ``PATCH_STATE_FIXED_UPSTREAM``, or ``PATCH_STATE_UNUSABLE``. Runs once per
    process before any compile; every rank on the same image computes the same state."""
    global _quack_064_ragged_tma_state
    if not torch.cuda.is_available() or device_capability(device_index) not in _SUPPORTED_CAPS:
        return PATCH_STATE_UNUSABLE
    if _quack_064_ragged_tma_state is not None:
        return _quack_064_ragged_tma_state
    try:
        import quack  # noqa: PLC0415
        from quack import copy_utils as cu  # noqa: PLC0415

        orig_fn = cu.create_ragged_tensor_for_tma
        if getattr(orig_fn, "_halo_quack243_patched", False):
            _quack_064_ragged_tma_state = PATCH_STATE_PATCHED
            return _quack_064_ragged_tma_state

        version = getattr(quack, "__version__", None)
        src = inspect.getsource(orig_fn)
        has_buggy_extents = "(MAX_INT, MAX_INT)" in src

        if version != "0.6.4":
            if has_buggy_extents:
                logger.warning(
                    f"quack {version!r} still has unpatched (MAX_INT, MAX_INT) ragged-TMA extents; "
                    "disabling QuACK grouped GEMM."
                )
                _quack_064_ragged_tma_state = PATCH_STATE_UNUSABLE
            else:
                _quack_064_ragged_tma_state = PATCH_STATE_FIXED_UPSTREAM
            return _quack_064_ragged_tma_state

        if not has_buggy_extents:
            logger.warning(
                "quack 0.6.4 create_ragged_tensor_for_tma source did not match expected pattern; "
                "disabling QuACK grouped GEMM."
            )
            _quack_064_ragged_tma_state = PATCH_STATE_UNUSABLE
            return _quack_064_ragged_tma_state

        import cutlass.cute as cute  # noqa: PLC0415
        from cutlass.cutlass_dsl import dsl_user_op  # noqa: PLC0415
        from quack.cache import jit as quack_jit  # noqa: PLC0415

        @dsl_user_op
        def _create_ragged_tensor_for_tma_fixed(
            T,
            ragged_dim=0,
            ptr_shift=False,
            *,
            loc=None,
            ip=None,
        ):
            rank = cute.rank(T)
            if ragged_dim < 0:
                ragged_dim += rank
            if ptr_shift:
                assert rank <= 4, "ptr_shift ragged tensor only supports up to 4 dimensions"
                new_shape = T.shape[:ragged_dim] + (cu.BIG_INT,) + T.shape[ragged_dim + 1 :] + (cu.MAX_INT,)
                new_stride = T.stride + (T.stride[ragged_dim],)
                ptr_offset = (None,) * ragged_dim + (-cu.BIG_INT,) + (None,) * (rank - ragged_dim - 1)
                new_ptr = cute.domain_offset(ptr_offset, T).iterator
                return cute.make_tensor(new_ptr, cute.make_layout(new_shape, stride=new_stride))
            assert rank <= 3, "non-ptr_shift ragged tensor only supports up to 3 dimensions"
            stride_r = T.stride[ragged_dim]
            new_shape = (
                T.shape[:ragged_dim]
                + (cu.BIG_INT,)
                + T.shape[ragged_dim + 1 :]
                + (cu.BIG_INT + 1, T.shape[ragged_dim] + 1)
            )
            new_stride = (
                T.stride[:ragged_dim]
                + (stride_r,)
                + T.stride[ragged_dim + 1 :]
                + (cu.BIG_INT_INV - stride_r, stride_r)
            )
            return cute.make_tensor(T.iterator, cute.make_layout(new_shape, stride=new_stride))

        _create_ragged_tensor_for_tma_fixed._halo_quack243_patched = True  # type: ignore[attr-defined]
        cu.create_ragged_tensor_for_tma = _create_ragged_tensor_for_tma_fixed

        orig_fp = getattr(quack_jit, "_compute_source_fingerprint", None)
        if orig_fp is not None and not getattr(orig_fp, "_halo_quack243_salted", False):
            if hasattr(orig_fp, "cache_clear"):
                orig_fp.cache_clear()

            @cache
            def _salted_source_fingerprint(_orig=orig_fp) -> str:
                return f"{_orig()}{_QUACK_243_FINGERPRINT_SALT}"

            _salted_source_fingerprint._halo_quack243_salted = True  # type: ignore[attr-defined]
            quack_jit._compute_source_fingerprint = _salted_source_fingerprint

        _fast_plan_cache.clear()
        try:
            from quack import gemm as quack_gemm_mod  # noqa: PLC0415

            compile_fn = getattr(quack_gemm_mod, "_compile_gemm", None)
            if compile_fn is not None and hasattr(compile_fn, "cache_clear"):
                compile_fn.cache_clear()
        except ImportError:
            pass

        _quack_064_ragged_tma_state = PATCH_STATE_PATCHED
        logger.debug("Applied Halo quack 0.6.4 ragged-TMA patch (Dao-AILab/quack#243 / PR #250).")
        return _quack_064_ragged_tma_state
    except Exception as exc:
        logger.warning(
            f"Failed to verify/apply quack 0.6.4 ragged-TMA patch ({type(exc).__name__}: {exc}); "
            "disabling QuACK grouped GEMM."
        )
        _quack_064_ragged_tma_state = PATCH_STATE_UNUSABLE
        return _quack_064_ragged_tma_state


def quack_ragged_tma_patch_state(device_index: int = 0) -> str:
    """Return the resolved ragged-TMA patch state (``PATCHED``, ``FIXED_UPSTREAM``, or ``UNUSABLE``)."""
    return _ensure_quack_064_ragged_tma_patch(device_index)


@cache
def _import_quack_gemm():
    """Return ``quack.gemm_interface.gemm`` when ``quack-kernels`` is installed, else ``None``."""
    try:
        from quack.gemm_interface import gemm as quack_gemm  # noqa: PLC0415
    except ImportError:
        return None
    return quack_gemm


@cache
def _import_quack_fast_api():
    """Return upstream QuACK low-level dispatch primitives for shape-invariant caching, or ``None`` if unavailable."""
    try:
        from quack.gemm import gemm as gemm_dispatch  # noqa: PLC0415
        from quack.gemm_tvm_ffi_utils import launch_gemm, make_scheduler_args  # noqa: PLC0415
        from quack.varlen_utils import VarlenArguments  # noqa: PLC0415
    except ImportError:
        return None
    n_varlen_fields = len(getattr(VarlenArguments, "_fields", ()))
    if n_varlen_fields == 4:

        def _make_vm(cu):
            return VarlenArguments(cu, None, None, None)

        def _make_vk(cu):
            return VarlenArguments(None, cu, None, None)
    elif n_varlen_fields == 3:

        def _make_vm(cu):
            return VarlenArguments(cu, None, None)

        def _make_vk(cu):
            return VarlenArguments(None, cu, None)
    else:
        return None
    try:
        launch_sig = inspect.signature(launch_gemm)
        launch_arity = 9 if "SFA" in launch_sig.parameters else 7
    except (TypeError, ValueError):
        launch_arity = 9
    return gemm_dispatch, make_scheduler_args, _make_vm, _make_vk, launch_arity


def quack_grouped_mm_available() -> bool:
    return _import_quack_gemm() is not None


def quack_grouped_mm_enabled(device_index: int | None = None) -> bool:
    """Resolved ``HALO_QUACK_GROUPED_MM`` flag (default on for SM90, SM100/103, and SM120; opt-in on SM121)."""
    default = device_capability(device_index) in _DEFAULT_ON_CAPS if torch.cuda.is_available() else True
    return env_flag("HALO_QUACK_GROUPED_MM", default=default)


def quack_clc_scheduler_enabled() -> bool:
    """Resolved ``HALO_QUACK_CLC_SCHEDULER`` flag (default on for SM100/103 hardware CLC)."""
    return env_flag("HALO_QUACK_CLC_SCHEDULER", default=True)


def use_quack_grouped_mm(device_index: int, *, ep_size: int = 1) -> bool:
    """True when QuACK is installed, enabled on a supported ``(major, minor)`` arch, and the TMA patch is usable.

    Default-on across every ``ep_size`` on SM90 ``(9, 0)``, SM100/103 ``(10, 0)/(10, 3)``, and SM120 ``(12, 0)``;
    opt-in on SM121 ``(12, 1)``. ``HALO_QUACK_GROUPED_MM=0`` disables QuACK everywhere."""
    del ep_size
    if not torch.cuda.is_available() or not quack_grouped_mm_available():
        return False
    cap = device_capability(device_index)
    if cap not in _SUPPORTED_CAPS:
        return False
    if not env_flag("HALO_QUACK_GROUPED_MM", default=cap in _DEFAULT_ON_CAPS):
        return False
    return _patch_state_fast(device_index, cap) != PATCH_STATE_UNUSABLE


def _patch_state_fast(device_index: int, cap: tuple[int, int]) -> str:
    if (
        fast_dispatch_enabled()
        and _ensure_quack_064_ragged_tma_patch is _DEFAULT_ENSURE_PATCH
        and _quack_064_ragged_tma_state is not None
        and cap in _SUPPORTED_CAPS
    ):
        return _quack_064_ragged_tma_state
    return _ensure_quack_064_ragged_tma_patch(device_index)


def _use_quack_for_cuda_device(device_index: int) -> bool:
    """Fast eligibility check for tensors already known to reside on CUDA (skips repeated ``is_available``)."""
    if not fast_dispatch_enabled():
        return use_quack_grouped_mm(device_index)
    if _import_quack_gemm() is None:
        return False
    cap = device_capability(device_index)
    if cap not in _SUPPORTED_CAPS:
        return False
    if not env_flag("HALO_QUACK_GROUPED_MM", default=cap in _DEFAULT_ON_CAPS):
        return False
    return _patch_state_fast(device_index, cap) != PATCH_STATE_UNUSABLE


_DEFAULT_ENSURE_PATCH = _ensure_quack_064_ragged_tma_patch


def quack_sm90_dynamic_mode() -> str:
    """Return the resolved ``HALO_QUACK_SM90_DYNAMIC`` mode (``"auto"``, ``"1"``, or ``"0"``).

    - ``"auto"`` (default): enable SM90 ``PersistenceMode.DYNAMIC`` when per-call
      ``M / E_local >= SM90_DYNAMIC_MIN_ROWS_PER_EXPERT`` (2048), static below.
    - ``"1"`` (or ``true``/``yes``/``on``): always enable SM90 ``PersistenceMode.DYNAMIC``.
    - ``"0"`` (or ``false``/``no``/``off``): kill-switch; always use static scheduling on SM90."""
    global _warned_sm90_dynamic
    raw = env_str("HALO_QUACK_SM90_DYNAMIC")
    if raw is None or not raw.strip():
        return "auto"
    value = raw.strip().lower()
    if value == "auto":
        return "auto"
    parsed = parse_flag(value)
    if parsed is True:
        return "1"
    if parsed is False:
        return "0"
    if not _warned_sm90_dynamic:
        _warned_sm90_dynamic = True
        logger.warning(
            f"Ignoring invalid HALO_QUACK_SM90_DYNAMIC={raw!r} (expected 'auto', '1', or '0'); using 'auto'."
        )
    return "auto"


def _resolve_sm90_dynamic_scheduler(
    *,
    total_rows: int | None = None,
    num_experts: int | None = None,
) -> bool:
    """Resolve SM90 software ``PersistenceMode.DYNAMIC`` from ``HALO_QUACK_SM90_DYNAMIC`` and per-call ``M / E_local``.

    Computed purely from host-known tensor shapes with zero GPU sync. Under EP>1, ranks may receive different local
    token counts and pick different persistence modes; SM90 DYNAMIC and STATIC produce identical results and the
    choice never feeds a collective."""
    mode = quack_sm90_dynamic_mode()
    if mode == "1":
        return True
    if mode == "0":
        return False
    return (
        total_rows is not None
        and num_experts is not None
        and num_experts > 0
        and total_rows >= SM90_DYNAMIC_MIN_ROWS_PER_EXPERT * num_experts
    )


def needs_sm90_dynamic_warmup(device_index: int, *, ep_size: int = 1) -> bool:
    """True when SM90 ``auto`` mode can cross ``SM90_DYNAMIC_MIN_ROWS_PER_EXPERT`` at runtime and needs a DYNAMIC warm pass."""
    if not use_quack_grouped_mm(device_index, ep_size=ep_size):
        return False
    if device_capability(device_index) != (9, 0):
        return False
    return quack_sm90_dynamic_mode() == "auto"


def _resolve_schedule_for_cap(
    cap: tuple[int, int],
    *,
    total_rows: int | None = None,
    num_experts: int | None = None,
) -> QuackScheduleConfig:
    if cap in ((12, 0), (12, 1)):
        return _SCHED_SM120
    if cap == (9, 0):
        return (
            _SCHED_SM90_DYNAMIC
            if _resolve_sm90_dynamic_scheduler(total_rows=total_rows, num_experts=num_experts)
            else _SCHED_SM90_STATIC
        )
    if cap in ((10, 0), (10, 3)):
        return _SCHED_SM100_CLC if quack_clc_scheduler_enabled() else _SCHED_SM100_STATIC
    return _SCHED_FALLBACK


def resolve_quack_schedule(
    device_index: int,
    *,
    varlen_m: bool,
    ep_size: int = 1,
    total_rows: int | None = None,
    num_experts: int | None = None,
) -> QuackScheduleConfig:
    """Pick the QuACK tile/cluster/persistence schedule from ``(major, minor)`` and workload shape."""
    del varlen_m, ep_size
    return _resolve_schedule_for_cap(
        device_capability(device_index),
        total_rows=total_rows,
        num_experts=num_experts,
    )


def _aligned_16(tensor: torch.Tensor) -> bool:
    elem = tensor.element_size()
    if _QUACK_ALIGN_BYTES % elem != 0 or (tensor.data_ptr() & (_QUACK_ALIGN_BYTES - 1)) != 0:
        return False
    align_mask = (_QUACK_ALIGN_BYTES // elem) - 1
    strides = tensor.stride()
    if len(strides) == 2:
        s0, s1 = strides
        return (s0 == 1 or (s0 & align_mask) == 0) and (s1 == 1 or (s1 & align_mask) == 0)
    if len(strides) == 3:
        s0, s1, s2 = strides
        return (
            (s0 == 1 or (s0 & align_mask) == 0)
            and (s1 == 1 or (s1 & align_mask) == 0)
            and (s2 == 1 or (s2 & align_mask) == 0)
        )
    return all(s == 1 or (s & align_mask) == 0 for s in strides)


def _use_dynamic_scheduler(
    device_index: int,
    *,
    ep_size: int = 1,
    total_rows: int | None = None,
    num_experts: int | None = None,
) -> bool:
    """Dynamic persistent scheduler: hardware CLC on SM100/103 (default on) or SM90 software counter."""
    del ep_size
    cap = device_capability(device_index)
    if cap in ((10, 0), (10, 3)):
        return quack_clc_scheduler_enabled()
    if cap == (9, 0):
        return _resolve_sm90_dynamic_scheduler(total_rows=total_rows, num_experts=num_experts)
    return False


def can_run_quack_grouped_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs: torch.Tensor | None,
    *,
    ep_size: int = 1,
) -> bool:
    """Whether ``(mat_a, mat_b, offs)`` is a 16-bit CUDA grouped GEMM eligible for QuACK."""
    if offs is None or not mat_a.is_cuda:
        return False
    dtype = mat_a.dtype
    if (dtype is not torch.bfloat16 and dtype is not torch.float16) or mat_b.dtype is not dtype:
        return False
    if not _use_quack_for_cuda_device(mat_a.device.index):
        return False
    if mat_a.ndim != 2:
        return False
    if mat_b.ndim == 3:
        if mat_a.shape[1] < 128 or mat_b.shape[2] < 128 or (mat_b.shape[2] & 7) != 0:
            return False
        if mat_a.stride(1) != 1 or (mat_b.stride(1) != 1 and mat_b.stride(2) != 1):
            return False
        return _aligned_16(mat_a) and _aligned_16(mat_b)
    if mat_b.ndim == 2:
        if mat_a.shape[1] != mat_b.shape[0] or mat_a.shape[0] < 128 or mat_b.shape[1] < 128:
            return False
        if (mat_b.shape[1] & 7) != 0:
            return False
        # QuACK varlen_k requires A to be m-major (stride(0)==1) and B.mT to be n-major (mat_b.stride(1)==1).
        if mat_a.stride(0) != 1 or mat_b.stride(1) != 1:
            return False
        return _aligned_16(mat_a) and _aligned_16(mat_b)
    return False


def _offs_to_cu_seqlens(offs: torch.Tensor) -> torch.Tensor:
    if offs.dtype != torch.int32:
        offs = offs.to(torch.int32)
    if not offs.is_contiguous():
        offs = offs.contiguous()
    return F.pad(offs, (1, 0), value=0)


def resolve_cu_seqlens(offs: torch.Tensor, cu_seqlens: torch.Tensor | None = None) -> torch.Tensor:
    """Return ``cu_seqlens`` if already computed (explicitly or attached to ``offs``), else pad ``offs`` once."""
    if cu_seqlens is not None:
        return cu_seqlens
    attached = get_cu_seqlens(offs)
    if attached is not None:
        return attached
    return _offs_to_cu_seqlens(offs)


def _reraise_quack_error(exc: BaseException) -> None:
    """Propagate OOM unchanged; fail loud on other errors with the rank-uniform kill switch."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        raise exc
    raise RuntimeError(
        f"QuACK grouped GEMM failed on rank {os.environ.get('RANK', '0')} ({type(exc).__name__}: {exc}). "
        "Set HALO_QUACK_GROUPED_MM=0 for rank-uniform fallback to F.grouped_mm."
    ) from exc


def _launch_quack_fast(
    mat_a: torch.Tensor,
    mat_b_kern: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    varlen_m: bool,
    b_row_major: bool,
    ep_size: int,
    total_rows: int | None = None,
    num_experts: int | None = None,
) -> bool:
    """Run QuACK via a shape-invariant cached TVM-FFI plan; returns False if upstream fast API is unavailable."""
    dev_idx = mat_a.device.index
    cap = device_capability(dev_idx)
    patch_state = _patch_state_fast(dev_idx, cap)
    if patch_state == PATCH_STATE_UNUSABLE:
        raise RuntimeError(
            "QuACK ragged-TMA patch state is UNUSABLE; refusing to launch unpatched QuACK kernel. "
            "Set HALO_QUACK_GROUPED_MM=0 for rank-uniform fallback to F.grouped_mm."
        )
    rows = total_rows if total_rows is not None else (out.shape[0] if varlen_m else mat_a.shape[1])
    experts = num_experts if num_experts is not None else (mat_b_kern.shape[0] if varlen_m else out.shape[0])
    sched = _resolve_schedule_for_cap(cap, total_rows=rows, num_experts=experts)
    # fast_key includes the frozen QuackScheduleConfig (including sched.dynamic_scheduler), so SM90 STATIC
    # and DYNAMIC plans stay resident in _fast_plan_cache concurrently and never recompile when M/E_local
    # crosses SM90_DYNAMIC_MIN_ROWS_PER_EXPERT between calls or layers.
    fast_key = (dev_idx, varlen_m, mat_a.dtype, b_row_major, sched)
    entry = _fast_plan_cache.get(fast_key)
    if entry is not None:
        compiled_fn, epi_args, sched_args, arity, make_varlen, sem_cfg = entry
        if sem_cfg is not None:
            max_clusters, max_swizzle, make_scheduler_args, sem_sched_cache = sem_cfg
            sem = _acquire_zeroed_tile_semaphore(mat_a.device)
            sem_ptr = sem.data_ptr()
            sched_args = sem_sched_cache.get(sem_ptr)
            if sched_args is None:
                sched_args = make_scheduler_args(max_clusters, max_swizzle, sem, None)
                sem_sched_cache[sem_ptr] = sched_args
        varlen_args = make_varlen(cu_seqlens)
        if arity == 9:
            compiled_fn(mat_a, mat_b_kern, out, None, epi_args, sched_args, varlen_args, None, None)
        else:
            compiled_fn(mat_a, mat_b_kern, out, None, epi_args, sched_args, varlen_args)
        return True

    fast_api = _import_quack_fast_api()
    if fast_api is None:
        return False
    gemm_dispatch, make_scheduler_args, make_vm, make_vk, launch_arity = fast_api
    cap = device_capability(dev_idx)
    uses_semaphore = sched.dynamic_scheduler and cap[0] <= 9
    sem = _acquire_zeroed_tile_semaphore(mat_a.device) if uses_semaphore else None

    _report_backend("grouped_mm", "quack", schedule=_format_schedule(sched, cap), patch=patch_state)

    # Cold call: delegate full validation, CuTe-DSL compilation, and plan construction to upstream quack.gemm.gemm.
    plan = gemm_dispatch(
        mat_a,
        mat_b_kern,
        out,
        None,
        sem,
        sched.tile_m,
        sched.tile_n,
        sched.cluster_m,
        sched.cluster_n,
        1,
        pingpong=sched.pingpong,
        persistent=sched.persistent,
        is_dynamic_persistent=sched.dynamic_scheduler,
        max_swizzle_size=sched.max_swizzle_size,
        cu_seqlens_m=cu_seqlens if varlen_m else None,
        cu_seqlens_k=None if varlen_m else cu_seqlens,
        A_idx=None,
    )
    compiled_fn = getattr(plan, "compiled_fn", None)
    epi_args = getattr(plan, "epi_static", None)
    sched_args = getattr(plan, "scheduler_static", None)
    plan_max_clusters = getattr(plan, "max_active_clusters", None)
    if compiled_fn is not None and epi_args is not None:
        make_varlen = make_vm if varlen_m else make_vk
        if uses_semaphore:
            if plan_max_clusters is not None:
                sem_sched_cache: dict[int, object] = {}
                if sem is not None:
                    sem_sched_cache[sem.data_ptr()] = make_scheduler_args(
                        plan_max_clusters, sched.max_swizzle_size, sem, None
                    )
                _fast_plan_cache[fast_key] = (
                    compiled_fn,
                    epi_args,
                    None,
                    launch_arity,
                    make_varlen,
                    (plan_max_clusters, sched.max_swizzle_size, make_scheduler_args, sem_sched_cache),
                )
        elif sched_args is not None:
            _fast_plan_cache[fast_key] = (compiled_fn, epi_args, sched_args, launch_arity, make_varlen, None)
    return True


def quack_grouped_mm_2d3d(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    ep_size: int = 1,
) -> torch.Tensor:
    """Compute 2D ``[M, K]`` × 3D ``[E, K, N]`` grouped GEMM via QuACK."""
    M = mat_a.shape[0]
    E, _, N = mat_b.shape
    if M == 0 or N == 0 or E == 0:
        return torch.empty((M, N), device=mat_a.device, dtype=mat_a.dtype)
    cu_seqlens_m = resolve_cu_seqlens(offs, cu_seqlens)
    try:
        if not torch.compiler.is_compiling():
            out = torch.empty((M, N), device=mat_a.device, dtype=mat_a.dtype)
            if _launch_quack_fast(
                mat_a,
                mat_b.mT,
                out,
                cu_seqlens_m,
                varlen_m=True,
                b_row_major=mat_b.stride(2) == 1,
                ep_size=ep_size,
                total_rows=M,
                num_experts=E,
            ):
                return out
        quack_gemm = _import_quack_gemm()
        if quack_gemm is None:
            raise ImportError("quack_grouped_mm_2d3d requires the quack-kernels package.")
        patch_state = _ensure_quack_064_ragged_tma_patch(mat_a.device.index)
        if patch_state == PATCH_STATE_UNUSABLE:
            raise RuntimeError("QuACK ragged-TMA patch state is UNUSABLE.")
        sched = resolve_quack_schedule(mat_a.device.index, varlen_m=True, ep_size=ep_size, total_rows=M, num_experts=E)
        _report_backend(
            "grouped_mm",
            "quack",
            schedule=_format_schedule(sched, device_capability(mat_a.device.index)),
            patch=patch_state,
        )
        return quack_gemm(
            mat_a,
            mat_b,
            cu_seqlens_m=cu_seqlens_m,
            dynamic_scheduler=_use_dynamic_scheduler(mat_a.device.index, ep_size=ep_size, total_rows=M, num_experts=E),
        )
    except Exception as exc:
        _reraise_quack_error(exc)
        raise  # unreachable; satisfies type checkers


def quack_grouped_mm_2d2d(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor | None = None,
    ep_size: int = 1,
) -> torch.Tensor:
    """Compute 2D ``[K, M]`` × 2D ``[M, N]`` -> 3D ``[E, K, N]`` grouped wgrad GEMM via QuACK ``cu_seqlens_k``."""
    K, M = mat_a.shape
    N = mat_b.shape[1]
    E = offs.shape[0]
    if E == 0 or K == 0 or N == 0:
        return torch.empty((E, K, N), device=mat_a.device, dtype=mat_a.dtype)
    if M == 0:
        return torch.zeros((E, K, N), device=mat_a.device, dtype=mat_a.dtype)
    cu_seqlens_k = resolve_cu_seqlens(offs, cu_seqlens)
    try:
        if not torch.compiler.is_compiling():
            out = torch.empty((E, K, N), device=mat_a.device, dtype=mat_a.dtype)
            if _launch_quack_fast(
                mat_a,
                mat_b.mT,
                out,
                cu_seqlens_k,
                varlen_m=False,
                b_row_major=True,
                ep_size=ep_size,
                total_rows=M,
                num_experts=E,
            ):
                return out
        quack_gemm = _import_quack_gemm()
        if quack_gemm is None:
            raise ImportError("quack_grouped_mm_2d2d requires the quack-kernels package.")
        patch_state = _ensure_quack_064_ragged_tma_patch(mat_a.device.index)
        if patch_state == PATCH_STATE_UNUSABLE:
            raise RuntimeError("QuACK ragged-TMA patch state is UNUSABLE.")
        sched = resolve_quack_schedule(
            mat_a.device.index, varlen_m=False, ep_size=ep_size, total_rows=M, num_experts=E
        )
        _report_backend(
            "grouped_mm",
            "quack",
            schedule=_format_schedule(sched, device_capability(mat_a.device.index)),
            patch=patch_state,
        )
        return quack_gemm(
            mat_a,
            mat_b,
            cu_seqlens_k=cu_seqlens_k,
            dynamic_scheduler=_use_dynamic_scheduler(mat_a.device.index, ep_size=ep_size, total_rows=M, num_experts=E),
        )
    except Exception as exc:
        _reraise_quack_error(exc)
        raise  # unreachable; satisfies type checkers
