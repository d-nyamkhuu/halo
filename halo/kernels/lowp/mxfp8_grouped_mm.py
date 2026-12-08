"""Shared QuACK MXFP8 (e4m3 + e8m0/32) Triton quantizers, dispatcher, and per-launch device gates.

Carried only by the Inkling and Nemotron track branches (SM100/103 and SM120; BF16 fallback elsewhere).
"""

from __future__ import annotations

import logging
from functools import cache
from typing import Any

import torch
import triton
import triton.language as tl

from halo.env import env_str, parse_flag
from halo.hardware import device_capability, device_sm_count
from halo.kernels.moe_route_sort import get_cu_seqlens
from halo.kernels.quack_grouped_mm import (
    PATCH_STATE_UNUSABLE,
    QuackScheduleConfig,
    _ensure_quack_064_ragged_tma_patch,
    quack_grouped_mm_available,
    resolve_cu_seqlens,
)
from halo.kernels.triton_fast_launch import launch_triton_fast
from halo.log import report_backend

logger = logging.getLogger(__name__)

MXFP8_BLOCK_SIZE = 32
_WARPS_4 = {"num_warps": 4}
_WARPS_8 = {"num_warps": 8}

# Exact (major, minor) Blackwell capabilities with native block-scaled MXFP8 MMA.
# (12, 1) is supported via HALO_FP8_EXPERTS=1; Hopper (9, 0) and older stay on BF16.
_MXFP8_CAPS = frozenset({(10, 0), (10, 3), (12, 0), (12, 1)})
_DEFAULT_ON_CAPS = frozenset({(10, 0), (10, 3), (12, 0)})

# SM100/103 static persistent 2-CTA 256x256 (beats CLC by 6-8% on B300) vs SM120 128x128 pingpong CLC.
_SCHED_MXFP8_SM100_STATIC = QuackScheduleConfig(
    tile_m=256, tile_n=256, cluster_m=2, cluster_n=1, pingpong=False, persistent=True, dynamic_scheduler=False
)
_SCHED_MXFP8_SM120_CLC = QuackScheduleConfig(
    tile_m=128, tile_n=128, cluster_m=1, cluster_n=1, pingpong=True, persistent=True, dynamic_scheduler=True
)

# Plan cache keyed by ("vm", dev_idx, sched_tag): valid because every operand here is K-major e4m3fn -> bf16 out.
_mxfp8_plan_cache: dict[tuple[Any, ...], tuple[Any, Any, Any]] = {}
_mxfp8_call_count: int = 0
_warned_invalid_mode: bool = False


def _dev_idx(tensor: torch.Tensor) -> int:
    return tensor.device.index if tensor.device.index is not None else torch.cuda.current_device()


def clear_quack_mxfp8_caches() -> None:
    """Clear MXFP8 plan cache and call counter (intended for tests)."""
    global _mxfp8_call_count
    _mxfp8_plan_cache.clear()
    _mxfp8_call_count = 0


def get_mxfp8_call_count() -> int:
    """Total ``_quack_mxfp8_2d3d`` launches executed in this process (per-point runtime proof)."""
    return _mxfp8_call_count


def reset_mxfp8_call_count() -> None:
    """Reset the per-process MXFP8 GEMM launch counter."""
    global _mxfp8_call_count
    _mxfp8_call_count = 0


def _resolve_cu_eids(
    offs: torch.Tensor, sorted_expert_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if offs.dtype != torch.int32:
        offs = offs.to(torch.int32)
    cu = get_cu_seqlens(offs)
    if cu is None:
        cu = resolve_cu_seqlens(offs)
    eids = sorted_expert_ids if sorted_expert_ids.dtype == torch.int32 else sorted_expert_ids.to(torch.int32)
    return offs, cu, eids


def _alloc_varlen_m_out(
    device: torch.device, n_rows: int, width: int, cu_seqlens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, int]:
    num_experts = cu_seqlens.numel() - 1
    total_padded_rm = (n_rows + 127) // 128 + max(num_experts - 1, 0)
    rk = (width + 127) // 128
    q = torch.empty((n_rows, width), device=device, dtype=torch.float8_e4m3fn)
    sf_u8 = torch.empty((1, total_padded_rm, rk, 32, 4, 4), device=device, dtype=torch.uint8)
    return q, sf_u8, rk


@triton.jit
def _e8m0_rceil_scale_inv(amax):
    """OCP MX RCEIL E8M0 biased exponent (uint8) and exact power-of-two inverse scale (fp32).

    Not shared with ``deepgemm_cast_triton._ue8m0_scale`` because that helper clamps ``exp <= 254`` (dropping
    NaN/Inf 0xFF propagation) and returns fp32 scales rather than uint8 E8M0 exponents.
    """
    bits = tl.math.div_rn(amax, 448.0).to(tl.int32, bitcast=True)
    exp_biased = tl.minimum(((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32), 255)
    exp_safe = tl.maximum(tl.minimum(exp_biased, 254), 1)
    return exp_biased.to(tl.uint8), ((254 - exp_safe) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _max_nan_combine(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _amax_nan(x, axis: tl.constexpr):
    """Max of ``abs(x)`` along ``axis`` using NaN-propagating ``max.NaN.f32`` reduction."""
    return tl.reduce(tl.abs(x), axis=axis, combine_fn=_max_nan_combine)


@triton.jit
def _cast_e4m3(x, inv):
    """Scale, clamp to ``[-448, 448]`` while propagating NaN, and cast to ``float8_e4m3fn``."""
    y = x * inv
    return tl.minimum(
        tl.maximum(y, -448.0, propagate_nan=tl.PropagateNan.ALL),
        448.0,
        propagate_nan=tl.PropagateNan.ALL,
    ).to(tl.float8e4nv)


@triton.jit
def _write_blocked_sf_u32(sf_u32_ptr, exp_u8, r, cu_ptr, eids_ptr, c_tile, rk, rmask):
    """Pack 4 uint8 E8M0 scales into one uint32 and store at QuACK's ``varlen_m`` blocked offset."""
    shifts = (tl.arange(0, 4) * 8).to(tl.uint32)
    packed_u32 = tl.sum(exp_u8.to(tl.uint32) << shifts[None, :], axis=1)
    eid = tl.load(eids_ptr + r, mask=rmask, other=0).to(tl.int64)
    c_b = tl.load(cu_ptr + eid, mask=rmask, other=0).to(tl.int64)
    local_m = r - c_b
    rm_idx = (c_b >> 7) + eid + (local_m >> 7)
    sf_u32_off = ((rm_idx * rk + c_tile) * 32 + (local_m & 31)) * 4 + ((local_m >> 5) & 3)
    tl.store(sf_u32_ptr + sf_u32_off, packed_u32, mask=rmask)


@triton.jit(do_not_specialize=["n_rows"])
def _quant_mxfp8_varlen_m_kernel(
    x_ptr, cu_ptr, eids_ptr, q_ptr, sf_u32_ptr, n_rows, k_dim, rk, stride_x0, ROWS: tl.constexpr, COLS: tl.constexpr
):
    """Quantize ``[T, K]`` to e4m3 + blocked ``(1, total_padded_rm, rk, 32, 4, 4)`` e8m0 (1D column-major grid)."""
    pid = tl.program_id(0).to(tl.int64)
    c_tile = pid % rk
    r = (pid // rk) * ROWS + tl.arange(0, ROWS)
    c = c_tile * COLS + tl.arange(0, COLS)
    rmask, cmask = r < n_rows, c < k_dim
    x = tl.load(x_ptr + r[:, None] * stride_x0 + c[None, :], mask=rmask[:, None] & cmask[None, :], other=0.0).to(
        tl.float32
    )
    x3 = tl.reshape(x, (ROWS, 4, 32))
    exp_u8, inv = _e8m0_rceil_scale_inv(_amax_nan(x3, 2))
    q = tl.reshape(_cast_e4m3(x3, inv[:, :, None]), (ROWS, COLS))
    tl.store(q_ptr + r[:, None] * k_dim + c[None, :], q, mask=rmask[:, None] & cmask[None, :])
    _write_blocked_sf_u32(sf_u32_ptr, exp_u8, r, cu_ptr, eids_ptr, c_tile, rk, rmask)


@triton.jit
def _quant_mxfp8_weight_fwd_kernel(
    w_ptr,
    q_fwd_ptr,
    sf_fwd_u32_ptr,
    q_dg_ptr,
    sf_dg_u8_ptr,
    k_dim,
    n_dim,
    rn,
    rk,
    s_e,
    s_k,
    s_n,
    EMIT_DGRAD: tl.constexpr,
):
    """Single-read ``[E, K, N]`` weight cast emitting k-major ``[E, N, K]`` fwd (and optionally ``[E, K, N]`` dgrad)."""
    e, tk, tn = tl.program_id(2).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(0).to(tl.int64)
    k_idx = tk * 128 + tl.arange(0, 128)
    n_idx = tn * 32 + tl.arange(0, 32)
    kmask, nmask = k_idx < k_dim, n_idx < n_dim
    w_kn = tl.load(
        w_ptr + e * s_e + k_idx[:, None].to(tl.int64) * s_k + n_idx[None, :].to(tl.int64) * s_n,
        mask=kmask[:, None] & nmask[None, :],
        other=0.0,
    ).to(tl.float32)

    if EMIT_DGRAD:
        exp_n, inv_n = _e8m0_rceil_scale_inv(_amax_nan(w_kn, 1))
        q_dg = _cast_e4m3(w_kn, inv_n[:, None])
        tl.store(
            q_dg_ptr + e * k_dim * n_dim + k_idx[:, None].to(tl.int64) * n_dim + n_idx[None, :].to(tl.int64),
            q_dg,
            mask=kmask[:, None] & nmask[None, :],
        )
        k_local = tl.arange(0, 128).to(tl.int64)
        sf_dg_off = ((((e * rk + tk) * rn + (tn >> 2)) * 32 + (k_local & 31)) * 4 + (k_local >> 5)) * 4 + (tn & 3)
        tl.store(sf_dg_u8_ptr + sf_dg_off, exp_n, mask=kmask)

    wt3 = tl.reshape(tl.trans(w_kn), (32, 4, 32))
    exp_k, inv_k = _e8m0_rceil_scale_inv(_amax_nan(wt3, 2))
    q_fwd = tl.reshape(_cast_e4m3(wt3, inv_k[:, :, None]), (32, 128))
    tl.store(
        q_fwd_ptr + e * n_dim * k_dim + n_idx[:, None].to(tl.int64) * k_dim + k_idx[None, :].to(tl.int64),
        q_fwd,
        mask=nmask[:, None] & kmask[None, :],
    )

    shifts = (tl.arange(0, 4) * 8).to(tl.uint32)
    packed_u32 = tl.sum(exp_k.to(tl.uint32) << shifts[None, :], axis=1)
    sf_fwd_u32_off = (((e * rn + (tn >> 2)) * rk + tk) * 32 + tl.arange(0, 32).to(tl.int64)) * 4 + (tn & 3)
    tl.store(sf_fwd_u32_ptr + sf_fwd_u32_off, packed_u32, mask=nmask)


def quant_mxfp8_varlen_m(
    x: torch.Tensor, cu_seqlens: torch.Tensor, expert_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[T, K]`` activations into ``(q [T, K] e4m3, sfa [1, total_padded_rm, rk, 32, 4, 4] e8m0)``."""
    if x.stride(-1) != 1:
        x = x.contiguous()
    n_rows, k_dim = x.shape
    q, sf_u8, rk = _alloc_varlen_m_out(x.device, n_rows, k_dim, cu_seqlens)
    if n_rows > 0:
        launch_triton_fast(
            _quant_mxfp8_varlen_m_kernel,
            (rk * triton.cdiv(n_rows, 32),),
            (x.dtype, expert_ids.dtype, k_dim, x.stride(0), 32, 128),
            (x, cu_seqlens, expert_ids, q, sf_u8.view(torch.uint32), n_rows, k_dim, rk, x.stride(0), 32, 128),
            device_index=_dev_idx(x),
            kwargs=_WARPS_4,
        )
    return q, sf_u8.view(torch.float8_e8m0fnu)


def quant_mxfp8_weight_fwd(
    w: torch.Tensor, *, emit_dgrad: bool = False
) -> tuple[torch.Tensor, torch.Tensor] | tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Single-read ``[E, K, N]`` weight cast emitting k-major fwd (and optionally dgrad when ``emit_dgrad=True``)."""
    num_experts, k_dim, n_dim = w.shape
    rn, rk = (n_dim + 127) // 128, (k_dim + 127) // 128
    q_fwd = torch.empty((num_experts, n_dim, k_dim), device=w.device, dtype=torch.float8_e4m3fn)
    # Zero-initialized so N % 128 != 0 pad groups never carry stale 0xFF (E8M0 NaN) bytes from recycled blocks.
    sf_fwd_u8 = torch.zeros((num_experts, rn, rk, 32, 4, 4), device=w.device, dtype=torch.uint8)
    if emit_dgrad:
        q_dg = torch.empty((num_experts, k_dim, n_dim), device=w.device, dtype=torch.float8_e4m3fn)
        sf_dg_u8 = torch.zeros((num_experts, rk, rn, 32, 4, 4), device=w.device, dtype=torch.uint8)
    else:
        q_dg, sf_dg_u8 = q_fwd, sf_fwd_u8
    args = (w, q_fwd, sf_fwd_u8.view(torch.uint32), q_dg, sf_dg_u8, k_dim, n_dim, rn, rk, *w.stride(), emit_dgrad)
    launch_triton_fast(
        _quant_mxfp8_weight_fwd_kernel,
        (triton.cdiv(n_dim, 32), rk, num_experts),
        (w.dtype, emit_dgrad, k_dim, n_dim),
        args,
        device_index=_dev_idx(w),
        kwargs=_WARPS_4,
    )
    fwd_pair = (q_fwd, sf_fwd_u8.view(torch.float8_e8m0fnu))
    return (fwd_pair, (q_dg, sf_dg_u8.view(torch.float8_e8m0fnu))) if emit_dgrad else fwd_pair


@cache
def _import_quack_mxfp8_api():
    """Return QuACK 0.6.4 block-scaled dispatch primitives, or ``None`` if unavailable."""
    try:
        from quack.gemm import gemm as gemm_dispatch  # noqa: PLC0415
        from quack.varlen_utils import VarlenArguments  # noqa: PLC0415
    except ImportError:
        return None
    return gemm_dispatch, VarlenArguments


def quack_mxfp8_available() -> bool:
    """Whether QuACK block-scaled MXFP8 GEMM primitives are importable."""
    return quack_grouped_mm_available() and _import_quack_mxfp8_api() is not None


def fp8_experts_mode(device_index: int | None = None) -> str:
    """Resolve ``HALO_FP8_EXPERTS`` into ``"0"`` (off), ``"frozen"`` (frozen experts only), or ``"1"`` (all)."""
    global _warned_invalid_mode
    raw = env_str("HALO_FP8_EXPERTS")
    if raw is None or not raw.strip() or raw.strip().lower() == "auto":
        return "1" if torch.cuda.is_available() and device_capability(device_index) in _DEFAULT_ON_CAPS else "0"
    val = raw.strip().lower()
    if val == "frozen":
        return "frozen"
    if val == "all":
        return "1"
    parsed = parse_flag(val)
    if parsed is not None:
        return "1" if parsed else "0"
    if not _warned_invalid_mode:
        _warned_invalid_mode = True
        logger.warning(f"Ignoring invalid HALO_FP8_EXPERTS={raw!r} (expected 'auto', '0', '1', or 'frozen').")
    return "0"


def fp8_explicitly_forced() -> bool:
    """True when ``HALO_FP8_EXPERTS`` explicitly opts into FP8 rather than ``auto`` or ``0``."""
    raw = env_str("HALO_FP8_EXPERTS")
    return raw is not None and raw.strip().lower() in ("1", "true", "yes", "on", "all", "frozen")


def _resolve_mxfp8_schedule(cap: tuple[int, int]) -> QuackScheduleConfig | None:
    if cap in ((10, 0), (10, 3)):
        return _SCHED_MXFP8_SM100_STATIC
    if cap in ((12, 0), (12, 1)):
        return _SCHED_MXFP8_SM120_CLC
    return None


def expected_rows_per_expert(tokens_per_rank: int, top_k: int, experts_per_rank: int) -> int:
    """Static per-rank expected routed rows per local expert: ``T_rank * top_k * ep_size / E == T_rank * top_k / E_local``."""
    return (tokens_per_rank * top_k) // max(experts_per_rank, 1)


def _min_rows_per_expert(device_index: int, *, k_dim: int, n_dim: int, frozen_weight: bool) -> int:
    """Trainable/frozen M/E threshold keyed on capability and measured SM count (calibrated on B300 SM103 and G4 SM120)."""
    if frozen_weight:
        return 1
    if min(k_dim, n_dim) < 1024:
        return 1 << 30
    cap = device_capability(device_index)
    sched = _resolve_mxfp8_schedule(cap)
    tile_m = sched.tile_m if sched is not None else 128
    sm_factor = 1 if max(1, device_sm_count(device_index)) <= 160 else 2
    return max(512, tile_m * 4 * sm_factor) if cap in ((12, 0), (12, 1)) else max(3072, tile_m * 12 * sm_factor)


def can_run_quack_mxfp8_device(
    device: torch.device, *, k_dim: int, n_dim: int, frozen_weight: bool, weight_cacheable: bool = True
) -> bool:
    """Device, capability, alignment, and ``HALO_FP8_EXPERTS`` gate (independent of per-call receive counts)."""
    if (
        device.type != "cuda"
        or k_dim <= 0
        or n_dim <= 0
        or k_dim % MXFP8_BLOCK_SIZE != 0
        or n_dim % MXFP8_BLOCK_SIZE != 0
    ):
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    if device_capability(dev_idx) not in _MXFP8_CAPS:
        return False
    mode = fp8_experts_mode(dev_idx)
    if mode == "0" or (mode == "frozen" and not frozen_weight) or (not frozen_weight and not weight_cacheable):
        return False
    return quack_mxfp8_available() and _ensure_quack_064_ragged_tma_patch(dev_idx) != PATCH_STATE_UNUSABLE


def _quack_mxfp8_2d3d(
    a_q: torch.Tensor,
    sfa: torch.Tensor,
    b_q_enk: torch.Tensor,
    sfb: torch.Tensor,
    cu_seqlens_m: torch.Tensor,
    *,
    frozen: bool = False,
) -> torch.Tensor:
    global _mxfp8_call_count
    dev_idx = _dev_idx(a_q)
    sched = _resolve_mxfp8_schedule(device_capability(dev_idx))
    if sched is None:
        raise RuntimeError(f"Unsupported capability {device_capability(dev_idx)} for QuACK MXFP8 grouped GEMM.")
    gemm_dispatch, varlen_cls = _import_quack_mxfp8_api()
    out = torch.empty((a_q.shape[0], b_q_enk.shape[1]), device=a_q.device, dtype=torch.bfloat16)
    key = (
        "vm",
        dev_idx,
        (sched.tile_m, sched.tile_n, sched.cluster_m, sched.cluster_n, sched.pingpong, sched.dynamic_scheduler),
    )
    entry = _mxfp8_plan_cache.get(key)
    if entry is not None:
        compiled_fn, epi_args, sched_args = entry
        compiled_fn(a_q, b_q_enk, out, None, epi_args, sched_args, varlen_cls(cu_seqlens_m), sfa, sfb)
        _mxfp8_call_count += 1
        return out
    plan = gemm_dispatch(
        a_q,
        b_q_enk,
        out,
        None,
        None,
        sched.tile_m,
        sched.tile_n,
        sched.cluster_m,
        sched.cluster_n,
        1,
        pingpong=sched.pingpong,
        persistent=sched.persistent,
        is_dynamic_persistent=sched.dynamic_scheduler,
        max_swizzle_size=sched.max_swizzle_size,
        cu_seqlens_m=cu_seqlens_m,
        SFA=sfa,
        SFB=sfb,
        bs_format_a="mxfp8_e4m3",
        bs_format_b="mxfp8_e4m3",
    )
    _mxfp8_plan_cache[key] = (plan.compiled_fn, plan.epi_static, plan.scheduler_static)
    _mxfp8_call_count += 1
    report_backend(
        "grouped_mm",
        "quack_mxfp8",
        schedule=f"{sched.tile_m}x{sched.tile_n},c{sched.cluster_m}x{sched.cluster_n}",
        wgrad="bf16",
        frozen=frozen,
    )
    return out
