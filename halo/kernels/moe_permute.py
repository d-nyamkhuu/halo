"""Atomic-free token permute/unpermute and per-expert bias gather for grouped-GEMM MoE expert compute. Both directions
reduce through ``inv_map`` in fp32 instead of the bf16 CAS-loop ``index_add_`` that serializes under high ``top_k``."""

from __future__ import annotations

import functools
from typing import Any

import torch
import triton
import triton.language as tl

import halo.hardware as _hardware
from halo.env import env_flag
from halo.kernels.histogram import sync_free_bincount

try:
    from halo.kernels.triton_fast_launch import launch_triton_fast
except ImportError:

    def launch_triton_fast(jit_fn, grid, _cache_key, args, *, device_index, kwargs=None):
        jit_fn[grid](*args, **(kwargs or {}))


_BLOCK_H = 1024
_UNPERMUTE_ROWS_PER_CTA = 4
_SEG_BWD_BLOCK_H = 1024
_SEG_BWD_NUM_WARPS = 8
_SEG_BWD_KWARGS = {"num_warps": _SEG_BWD_NUM_WARPS}
# index_select reads an index of up to this many rows with a kernel of its own, and a longer one through gather's.
_SMALL_INDEX_ROWS = 16
# Dynamic row-split bounds for per-expert bias reduction: saturates wide GPUs and breaks routing
# skew without atomics while keeping the fp32 partial buffer small (<=1024 rows).
_BIAS_SUM_BLOCK_COLS = 256
_BIAS_SUM_NUM_WARPS = 4
_BIAS_SUM_KWARGS = {"num_warps": _BIAS_SUM_NUM_WARPS}
_BIAS_SPLIT_R_MIN_ROWS = 64
_BIAS_SPLIT_R_MAX_PROGRAMS = 1024
_BIAS_SPLIT_R_SMS_MULT = 8
_BIAS_SPLIT_R_CAP = 32


def fused_unpermute_bias_bwd_enabled() -> bool:
    """Resolved ``HALO_FUSED_UNPERMUTE_BIAS_BWD`` flag (controls multi-row unpermute backward and fused bias bwd)."""
    return env_flag("HALO_FUSED_UNPERMUTE_BIAS_BWD", default=True)


def unpermute_bwd_balanced_enabled() -> bool:
    """Resolved ``HALO_UNPERMUTE_BWD_BALANCED`` flag (skew-balanced uniform row-tiled unpermute backward)."""
    return env_flag("HALO_UNPERMUTE_BWD_BALANCED", default=True)


_BALANCED_MIN_ROWS = 32
_BALANCED_SM_MULT = 8
_REDUCE_DBIAS_BLOCK_W = 256
_REDUCE_DBIAS_KWARGS = {"num_warps": 4}
_WARPS_KWARGS: dict[int, dict[str, int]] = {w: {"num_warps": w} for w in (2, 4, 8)}

try:
    from halo.kernels.triton_fast_launch import launch_triton_fast as _launch_balanced
except ImportError:

    def _launch_balanced(
        jit_fn: Any,
        grid: tuple[int, ...],
        _cache_key: tuple[Any, ...],
        args: tuple[Any, ...],
        *,
        device_index: int | None,
        kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Fallback launcher when ``halo.kernels.triton_fast_launch`` is unavailable."""
        del _cache_key, device_index
        jit_fn[grid](*args, **(kwargs or {}))


# Exact (major, minor) -> (block_h, num_warps, sm_mult, isolate_l2_col_waves) for balanced unpermute backward.
_UNPERMUTE_BWD_BALANCED_CONFIGS: dict[tuple[int, int], tuple[int, int, int, bool]] = {
    (9, 0): (1024, 4, 8, False),
    (10, 0): (1024, 4, 8, False),
    (10, 3): (1024, 4, 8, False),
    (12, 0): (512, 4, 8, True),
    (12, 1): (512, 4, 8, True),
}
_UNPERMUTE_BWD_BALANCED_FALLBACK = (512, 4, 8, False)


def _unpermute_bwd_balanced_config(device: torch.device | None) -> tuple[int, int, int, bool]:
    if device is None or device.type != "cuda":
        return _UNPERMUTE_BWD_BALANCED_FALLBACK
    return _UNPERMUTE_BWD_BALANCED_CONFIGS.get(_hardware.device_capability(device), _UNPERMUTE_BWD_BALANCED_FALLBACK)


@functools.cache
def _cached_device_l2_cache_bytes(device_index: int) -> int:
    return int(getattr(torch.cuda.get_device_properties(device_index), "L2_cache_size", 0) or 0)


def _device_l2_cache_bytes(device: torch.device | None) -> int:
    if device is None or device.type != "cuda":
        return 0
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return _cached_device_l2_cache_bytes(idx)


def balanced_row_tiling(
    n_rows: int,
    n_col_tiles: int,
    device: torch.device | None,
    *,
    sm_mult: int = _BALANCED_SM_MULT,
    min_rows: int = _BALANCED_MIN_ROWS,
    per_col_tile: bool = False,
) -> tuple[int, int]:
    """Uniform row-tile count and chunk size derived from the device's SM count (0% expert-skew wave imbalance)."""
    if n_rows <= 0:
        return 0, 1
    num_sms = _hardware.device_sm_count(device) if (device is not None and device.type == "cuda") else 128
    target_tiles = (
        max(1, sm_mult * num_sms) if per_col_tile else max(1, triton.cdiv(sm_mult * num_sms, max(1, n_col_tiles)))
    )
    chunk = max(min_rows, triton.cdiv(n_rows, target_tiles))
    return triton.cdiv(n_rows, chunk), chunk


def _max_bias_split_programs(device: torch.device | None) -> int:
    if device is None or device.type != "cuda":
        return _BIAS_SPLIT_R_MAX_PROGRAMS
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return max(256, _BIAS_SPLIT_R_SMS_MULT * _hardware.device_sm_count(idx))


def _bias_split_r(num_experts: int, n_rows: int, device: torch.device | None = None) -> int:
    if num_experts <= 0 or n_rows < _BIAS_SPLIT_R_MIN_ROWS:
        return 1
    max_by_experts = max(1, _max_bias_split_programs(device) // num_experts)
    skew_splits = (4 * n_rows) // max(num_experts * _BIAS_SPLIT_R_MIN_ROWS, 1)
    target = max(1, min(_BIAS_SPLIT_R_CAP, max_by_experts, skew_splits))
    split = 1
    while split * 2 <= target:
        split *= 2
    return split


# ``n_src`` (the dispatch's sorted-row count) changes every step; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_kernel(
    src_ptr,
    weight_ptr,
    bias_ptr,
    eids_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SAME_BIAS_DTYPE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k)
        valid = src_row < n_src
        raw = tl.load(src_ptr + src_row * hidden + cols, mask=col_mask & valid, other=0.0)
        if HAS_BIAS:
            eid = tl.load(eids_ptr + src_row, mask=valid, other=0).to(tl.int64)
            b = tl.load(bias_ptr + eid * hidden + cols, mask=col_mask & valid, other=0.0)
            vals = (raw + b).to(tl.float32) if SAME_BIAS_DTYPE else raw.to(tl.float32) + b.to(tl.float32)
        else:
            vals = raw.to(tl.float32)
        if HAS_WEIGHT:
            vals = vals * tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        acc += vals
    tl.store(out_ptr + row * hidden + cols, acc, mask=col_mask)


# ``weight_grad`` is a runtime branch, so the one binary the EP warm-up compiles serves both cases.
@triton.jit(do_not_specialize=["n_sorted", "grad_out_stride", "weight_grad"])
def _weighted_unpermute_bwd_kernel(
    grad_out_ptr,
    expert_out_ptr,
    weight_ptr,
    bias_ptr,
    eids_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    n_sorted,
    hidden,
    grad_out_stride,
    weight_grad,
    HAS_BIAS: tl.constexpr,
    SAME_BIAS_DTYPE: tl.constexpr,
    EXACT_H: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # Process ROWS_PER_CTA sorted rows per CTA: grad_expert[j] = w[j] * grad_out[tok[j]], grad_w[j] = <grad_out[tok[j]], y[j]>.
    row0 = tl.program_id(0).to(tl.int64) * ROWS_PER_CTA
    lane = tl.max_contiguous(tl.arange(0, BLOCK_H), BLOCK_H)
    for r_off in tl.static_range(ROWS_PER_CTA):
        row = row0 + r_off
        if row < n_sorted:
            token = tl.load(token_idx_ptr + row).to(tl.int64)
            weight = tl.load(weight_ptr + row).to(tl.float32)
            eid = tl.load(eids_ptr + row).to(tl.int64) if HAS_BIAS else 0
            dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for start in range(0, hidden, BLOCK_H):
                cols = start + lane
                if EXACT_H:
                    grad = tl.load(grad_out_ptr + token * grad_out_stride + cols).to(tl.float32)
                    tl.store(grad_expert_ptr + row * hidden + cols, grad * weight)
                    if weight_grad:
                        y_raw = tl.load(expert_out_ptr + row * hidden + cols)
                        if HAS_BIAS:
                            b = tl.load(bias_ptr + eid * hidden + cols)
                            y = (
                                (y_raw + b).to(tl.float32)
                                if SAME_BIAS_DTYPE
                                else y_raw.to(tl.float32) + b.to(tl.float32)
                            )
                        else:
                            y = y_raw.to(tl.float32)
                        dot += grad * y
                else:
                    mask = cols < hidden
                    grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
                    tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask)
                    if weight_grad:
                        y_raw = tl.load(expert_out_ptr + row * hidden + cols, mask=mask, other=0.0)
                        if HAS_BIAS:
                            b = tl.load(bias_ptr + eid * hidden + cols, mask=mask, other=0.0)
                            y = (
                                (y_raw + b).to(tl.float32)
                                if SAME_BIAS_DTYPE
                                else y_raw.to(tl.float32) + b.to(tl.float32)
                            )
                        else:
                            y = y_raw.to(tl.float32)
                        dot += grad * y
            if weight_grad:
                tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


@triton.jit(do_not_specialize=["grad_out_stride", "split_r", "weight_grad"])
def _weighted_unpermute_bwd_segmented_kernel(
    grad_out_ptr,
    expert_out_ptr,
    weight_ptr,
    bias_ptr,
    offs_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_part_ptr,
    dbias_part_ptr,
    num_experts,
    hidden,
    n_col_tiles,
    grad_out_stride,
    split_r,
    weight_grad,
    HAS_BIAS: tl.constexpr,
    SAME_BIAS_DTYPE: tl.constexpr,
    NEED_BIAS_GRAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused (expert, split_r, col_tile) unpermute backward + per-expert bias gradient reduction.
    Loads ``bias[expert]`` once per CTA and accumulates ``dbias`` in registers, eliminating ``_expert_bias_sum_kernel``."""
    prog = tl.program_id(0)
    expert = prog // split_r
    split_idx = prog % split_r
    col_tile = tl.program_id(1)
    cols = col_tile * BLOCK_H + tl.max_contiguous(tl.arange(0, BLOCK_H), BLOCK_H)
    col_mask = cols < hidden

    begin = tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0).to(tl.int64)
    end = tl.load(offs_ptr + expert).to(tl.int64)
    seg_len = end - begin
    chunk = (seg_len + split_r - 1) // split_r
    r = begin + split_idx.to(tl.int64) * chunk
    r_end = tl.minimum(r + chunk, end)

    if HAS_BIAS:
        b = tl.load(bias_ptr + expert.to(tl.int64) * hidden + cols, mask=col_mask, other=0.0)
    db_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    while r < r_end:
        token = tl.load(token_idx_ptr + r).to(tl.int64)
        w = tl.load(weight_ptr + r).to(tl.float32)
        grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=col_mask, other=0.0).to(tl.float32)
        ge = (grad * w).to(grad_expert_ptr.dtype.element_ty)
        tl.store(grad_expert_ptr + r * hidden + cols, ge, mask=col_mask)
        if NEED_BIAS_GRAD:
            db_acc += ge.to(tl.float32)
        if weight_grad:
            y_raw = tl.load(expert_out_ptr + r * hidden + cols, mask=col_mask, other=0.0)
            if HAS_BIAS:
                y = (y_raw + b).to(tl.float32) if SAME_BIAS_DTYPE else y_raw.to(tl.float32) + b.to(tl.float32)
            else:
                y = y_raw.to(tl.float32)
            tl.store(grad_weight_part_ptr + r * n_col_tiles + col_tile, tl.sum(grad * y, axis=0))
        r += 1

    if NEED_BIAS_GRAD:
        slot = (split_idx * num_experts + expert).to(tl.int64)
        tl.store(dbias_part_ptr + slot * hidden + cols, db_acc, mask=col_mask)


@triton.jit(do_not_specialize=["num_experts", "num_row_tiles", "chunk"])
def _reduce_dbias_mid_tail_kernel(
    db_part_ptr,
    offs_ptr,
    out_ptr,
    num_experts,
    width,
    num_row_tiles,
    chunk,
    BLOCK_W: tl.constexpr,
):
    """Reduce deterministic uniform-row-tile bias partials ``[num_row_tiles + num_experts, width]`` into ``[E, width]``:
    interior tiles ``[t_first, t_last)`` live at ``db_part[t]``, and each expert's unique tail tile lives at
    ``db_part[num_row_tiles + e]``."""
    e = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_W + tl.max_contiguous(tl.arange(0, BLOCK_W), BLOCK_W)
    col_mask = cols < width

    begin = tl.load(offs_ptr + e - 1, mask=e > 0, other=0).to(tl.int64)
    end = tl.load(offs_ptr + e).to(tl.int64)
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)

    if end > begin:
        t_first = begin // chunk
        t_last = (end - 1) // chunk
        t = t_first
        while t < t_last:
            acc += tl.load(db_part_ptr + t * width + cols, mask=col_mask, other=0.0)
            t += 1
        acc += tl.load(db_part_ptr + (e.to(tl.int64) + num_row_tiles) * width + cols, mask=col_mask, other=0.0)

    tl.store(out_ptr + e.to(tl.int64) * width + cols, acc.to(out_ptr.dtype.element_ty), mask=col_mask)


def reduce_dbias_mid_tail(
    db_part: torch.Tensor,
    offs: torch.Tensor,
    num_row_tiles: int,
    chunk: int,
    bias_dtype: torch.dtype,
) -> torch.Tensor:
    """Fused deterministic reduction + cast for uniform row-tiled bias-gradient partials."""
    num_experts = offs.numel()
    width = db_part.shape[1]
    out = torch.empty((num_experts, width), device=db_part.device, dtype=bias_dtype)
    if num_experts > 0 and width > 0:
        _launch_balanced(
            _reduce_dbias_mid_tail_kernel,
            (num_experts, triton.cdiv(width, _REDUCE_DBIAS_BLOCK_W)),
            (db_part.dtype, offs.dtype, out.dtype, width),
            (
                db_part,
                offs,
                out,
                num_experts,
                width,
                num_row_tiles,
                chunk,
                _REDUCE_DBIAS_BLOCK_W,
            ),
            device_index=db_part.device.index,
            kwargs=_REDUCE_DBIAS_KWARGS,
        )
    return out


@triton.jit(
    do_not_specialize=[
        "n_sorted",
        "num_experts",
        "num_row_tiles",
        "chunk",
        "col_tile_offset",
        "grad_out_stride",
        "weight_grad",
    ]
)
def _weighted_unpermute_bwd_balanced_kernel(
    grad_out_ptr,
    expert_out_ptr,
    weight_ptr,
    bias_ptr,
    offs_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_part_ptr,
    dbias_part_ptr,
    n_sorted,
    num_experts,
    hidden,
    num_row_tiles,
    chunk,
    col_tile_offset,
    grad_out_stride,
    weight_grad,
    HAS_BIAS: tl.constexpr,
    SAME_BIAS_DTYPE: tl.constexpr,
    NEED_BIAS_GRAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Skew-balanced uniform row-tiled unpermute backward + zero-atomic deterministic per-expert bias reduction.
    Every CTA handles ``chunk`` sorted rows regardless of routing skew, binary-searches ``offs`` once, pins reused
    ``grad_out`` in L2 (``evict_last``), and streams ``expert_out``/``grad_expert`` (``evict_first``)."""
    tile_id = tl.program_id(0)
    col_tile = tl.program_id(1) + col_tile_offset
    cols = col_tile * BLOCK_H + tl.max_contiguous(tl.arange(0, BLOCK_H), BLOCK_H)
    col_mask = cols < hidden

    r_start = tile_id.to(tl.int64) * chunk
    r_end = tl.minimum(r_start + chunk, n_sorted)
    if r_start >= r_end:
        return

    lo = tl.zeros((), dtype=tl.int32)
    hi = tl.zeros((), dtype=tl.int32) + (num_experts - 1)
    while lo < hi:
        mid = (lo + hi) // 2
        if tl.load(offs_ptr + mid).to(tl.int64) <= r_start:
            lo = mid + 1
        else:
            hi = mid
    e = lo.to(tl.int64)

    col_gw_base = col_tile.to(tl.int64) * n_sorted
    r = r_start
    while r < r_end:
        seg_end = tl.load(offs_ptr + e).to(tl.int64)
        while seg_end <= r:
            e += 1
            seg_end = tl.load(offs_ptr + e).to(tl.int64)
        sub_end = tl.minimum(seg_end, r_end)

        if HAS_BIAS:
            b = tl.load(bias_ptr + e * hidden + cols, mask=col_mask, other=0.0, eviction_policy="evict_last")
        db_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

        cur = r
        while cur < sub_end:
            token = tl.load(token_idx_ptr + cur).to(tl.int64)
            w = tl.load(weight_ptr + cur).to(tl.float32)
            grad = tl.load(
                grad_out_ptr + token * grad_out_stride + cols,
                mask=col_mask,
                other=0.0,
                eviction_policy="evict_last",
            ).to(tl.float32)
            ge = (grad * w).to(grad_expert_ptr.dtype.element_ty)
            tl.store(grad_expert_ptr + cur * hidden + cols, ge, mask=col_mask, eviction_policy="evict_first")
            if NEED_BIAS_GRAD:
                db_acc += ge.to(tl.float32)
            if weight_grad:
                y_raw = tl.load(
                    expert_out_ptr + cur * hidden + cols,
                    mask=col_mask,
                    other=0.0,
                    eviction_policy="evict_first",
                )
                if HAS_BIAS:
                    y = (y_raw + b).to(tl.float32) if SAME_BIAS_DTYPE else y_raw.to(tl.float32) + b.to(tl.float32)
                else:
                    y = y_raw.to(tl.float32)
                tl.store(grad_weight_part_ptr + col_gw_base + cur, tl.sum(grad * y, axis=0))
            cur += 1

        if NEED_BIAS_GRAD:
            slot = tl.where(seg_end <= r_end, e + num_row_tiles, tile_id.to(tl.int64))
            tl.store(dbias_part_ptr + slot * hidden + cols, db_acc, mask=col_mask)

        r = sub_end
        e += 1


def _run_balanced_unpermute_bwd(
    grad_out: torch.Tensor,
    expert_out: torch.Tensor | None,
    weights: torch.Tensor,
    bias: torch.Tensor | None,
    offs: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    grad_expert: torch.Tensor,
    has_bias_bwd: bool,
    weight_grad: bool,
    bias_dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
    num_experts = offs.numel()
    block_h, num_warps, sm_mult, isolate_l2 = _unpermute_bwd_balanced_config(grad_out.device)
    n_col_tiles = triton.cdiv(hidden, block_h)
    l2_bytes = _device_l2_cache_bytes(grad_out.device) if isolate_l2 else 0
    grad_out_bytes = grad_out.shape[0] * hidden * grad_out.element_size()
    one_col_bytes = grad_out.shape[0] * min(block_h, hidden) * grad_out.element_size()
    use_l2_waves = (
        isolate_l2 and l2_bytes > 0 and grad_out_bytes > l2_bytes and one_col_bytes <= l2_bytes and n_col_tiles > 1
    )

    num_row_tiles, chunk = balanced_row_tiling(
        n_sorted,
        n_col_tiles,
        grad_out.device,
        sm_mult=sm_mult,
        min_rows=_BALANCED_MIN_ROWS,
        per_col_tile=isolate_l2,
    )
    grad_w_part = torch.empty(
        (n_col_tiles, n_sorted) if weight_grad else (n_col_tiles, 0),
        device=grad_out.device,
        dtype=torch.float32,
    )
    db_part = torch.empty((num_row_tiles + num_experts, hidden), device=grad_out.device, dtype=torch.float32)
    exp_arg = expert_out if weight_grad else grad_expert
    bias_arg = bias if has_bias_bwd else grad_expert
    same_bias_dtype = has_bias_bwd and bias.dtype == expert_out.dtype
    cache_key = (
        grad_out.dtype,
        exp_arg.dtype,
        weights.dtype,
        bias_arg.dtype,
        offs.dtype,
        sorted_token_idx.dtype,
        hidden,
        has_bias_bwd,
        same_bias_dtype,
        block_h,
        num_warps,
    )
    launch_kwargs = _WARPS_KWARGS.get(num_warps) or {"num_warps": num_warps}
    dev_idx = grad_out.device.index
    grad_out_stride = grad_out.stride(0)
    weight_grad_int = int(weight_grad)
    col_waves = [(c, 1) for c in range(n_col_tiles)] if use_l2_waves else [(0, n_col_tiles)]
    for col_off, col_w in col_waves:
        _launch_balanced(
            _weighted_unpermute_bwd_balanced_kernel,
            (num_row_tiles, col_w),
            cache_key,
            (
                grad_out,
                exp_arg,
                weights,
                bias_arg,
                offs,
                sorted_token_idx,
                grad_expert,
                grad_w_part,
                db_part,
                n_sorted,
                num_experts,
                hidden,
                num_row_tiles,
                chunk,
                col_off,
                grad_out_stride,
                weight_grad_int,
                has_bias_bwd,
                same_bias_dtype,
                True,
                block_h,
            ),
            device_index=dev_idx,
            kwargs=launch_kwargs,
        )
    grad_weights = (
        (grad_w_part.squeeze(0) if n_col_tiles == 1 else grad_w_part.sum(dim=0)).to(weights.dtype)
        if weight_grad
        else None
    )
    grad_bias = reduce_dbias_mid_tail(db_part, offs, num_row_tiles, chunk, bias_dtype)
    return grad_weights, grad_bias


def build_inv_map(sorted_token_idx: torch.Tensor, recv_N: int, width: int) -> torch.Tensor:
    """``inv_map[r, j]`` = the j-th sorted position whose recv token is ``r``, padded to ``width`` cols with sentinel
    ``N_sorted``. Sync-free (stable argsort + cumulative counts, no host round-trip)."""
    device = sorted_token_idx.device
    n_sorted = sorted_token_idx.shape[0]
    inv_map = torch.full((recv_N, width), n_sorted, dtype=torch.long, device=device)
    if n_sorted == 0:
        return inv_map
    order = torch.argsort(sorted_token_idx, stable=True)
    rp = sorted_token_idx.index_select(0, order)  # recv positions, grouped & contiguous
    counts = sync_free_bincount(sorted_token_idx, recv_N, dtype=torch.long)
    starts = torch.cumsum(counts, 0) - counts
    slot = torch.arange(n_sorted, device=device) - starts.index_select(0, rp)
    inv_map[rp, slot] = order
    return inv_map


def _gather_reduce(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """``out[r] = sum_k w[j] * (src[j] + bias[eids[j]])`` over ``j = inv_map[r, k] < len(src)``."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    out = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
    if n_out == 0:
        return out
    src = src.contiguous()
    has_weight = weight is not None
    w_arg = weight.contiguous() if has_weight else src
    has_bias = bias is not None and expert_ids is not None
    bias_c = bias.contiguous() if has_bias else src
    eids_c = expert_ids.contiguous() if has_bias else inv_map
    inv_c = inv_map.contiguous()
    same_bias_dtype = has_bias and bias_c.dtype == src.dtype
    grid = (n_out, triton.cdiv(hidden, _BLOCK_H))
    launch_triton_fast(
        _gather_reduce_kernel,
        grid,
        (
            src.dtype,
            w_arg.dtype,
            bias_c.dtype,
            eids_c.dtype,
            inv_c.dtype,
            hidden,
            top_k,
            has_weight,
            has_bias,
            same_bias_dtype,
        ),
        (
            src,
            w_arg,
            bias_c,
            eids_c,
            inv_c,
            out,
            src.shape[0],
            hidden,
            top_k,
            has_weight,
            has_bias,
            same_bias_dtype,
            _BLOCK_H,
        ),
        device_index=src.device.index,
    )
    return out


def padded_gather_reduce(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """The CPU path, and the eager baseline the kernel replaces."""
    if bias is not None and expert_ids is not None:
        src = src + bias.index_select(0, expert_ids).to(src.dtype)
    if weight is not None:
        src = src * weight.unsqueeze(-1).to(src.dtype)
    pad = src.new_zeros(1, src.shape[1])
    return torch.cat([src, pad], 0)[inv_map].sum(dim=1)


def gather_reduce_rows(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum each output row's ``top_k`` source rows (optionally biased and weighted) through ``inv_map``."""
    if src.is_cuda:
        return _gather_reduce(src, inv_map, weight, bias, expert_ids)
    return padded_gather_reduce(src, inv_map, weight, bias, expert_ids)


class MoEGatherPermute(torch.autograd.Function):
    """``sorted = tokens[sorted_token_idx]`` with an atomic-free gather-reduce backward over ``inv_map``."""

    @staticmethod
    def forward(ctx, tokens: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor):
        ctx.save_for_backward(inv_map)
        return tokens.index_select(0, sorted_token_idx)

    @staticmethod
    def backward(ctx, grad_sorted):
        (inv_map,) = ctx.saved_tensors
        return gather_reduce_rows(grad_sorted, inv_map), None, None


def _reduce_sorted_bias_grad(grad_out: torch.Tensor, ends: torch.Tensor, bias_dtype: torch.dtype) -> torch.Tensor:
    experts, width = ends.numel(), grad_out.shape[1]
    if grad_out.numel() == 0:
        return grad_out.new_zeros((experts, width), dtype=bias_dtype)
    if grad_out.is_cuda and grad_out.dtype != torch.float64 and bias_dtype != torch.float64:
        split_r = _bias_split_r(experts, grad_out.shape[0], grad_out.device)
        partial = grad_out.new_empty((split_r * experts, width), dtype=torch.float32)
        row_stride, col_stride = grad_out.stride()
        contig_cols = col_stride == 1
        launch_triton_fast(
            _expert_bias_sum_kernel,
            (experts * split_r, triton.cdiv(width, _BIAS_SUM_BLOCK_COLS)),
            (grad_out.dtype, ends.dtype, experts, width, contig_cols),
            (
                grad_out,
                ends,
                partial,
                experts,
                width,
                split_r,
                row_stride,
                col_stride,
                contig_cols,
                _BIAS_SUM_BLOCK_COLS,
            ),
            device_index=grad_out.device.index,
            kwargs=_BIAS_SUM_KWARGS,
        )
        if split_r == 1:
            return partial.to(bias_dtype)
        return partial.view(split_r, experts, width).sum(dim=0).to(bias_dtype)
    offsets = torch.cat((ends.new_zeros(1), ends))
    dtype = torch.promote_types(grad_out.dtype, torch.float32)
    return torch.segment_reduce(grad_out.to(dtype), "sum", offsets=offsets).to(bias_dtype)


class MoEWeightedUnpermute(torch.autograd.Function):
    """``out[r] = sum_k w[j] * (expert_out[j] + bias[eids[j]])`` for ``j = inv_map[r, k]``. Numerically the eager
    ``(expert_out + bias[eids]) * w`` then padded gather-sum, without materializing the biased plane or intermediate
    bf16 rounding of each weighted row. ``expert_out`` is saved only when ``weights`` needs a gradient."""

    @staticmethod
    def forward(ctx, expert_out, weights, sorted_token_idx, inv_map, bias=None, expert_ids=None, offs=None):
        # The backward kernel indexes both by row with unit strides.
        expert_out, weights = expert_out.contiguous(), weights.contiguous()
        has_bias = bias is not None
        bias_c = bias.contiguous() if has_bias else None
        eids_c = expert_ids.contiguous() if has_bias and expert_ids is not None else None
        offs_c = offs.to(torch.int32).contiguous() if has_bias and offs is not None else None
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.bias_grad = has_bias and len(ctx.needs_input_grad) > 4 and ctx.needs_input_grad[4]
        ctx.has_bias = has_bias
        ctx.bias_dtype = bias.dtype if has_bias else expert_out.dtype
        ctx.save_for_backward(
            expert_out if ctx.weight_grad else None,
            weights,
            sorted_token_idx.contiguous(),
            bias_c if (has_bias and ctx.weight_grad) else None,
            eids_c if (has_bias and ctx.weight_grad) else None,
            offs_c if ctx.bias_grad else None,
        )
        return gather_reduce_rows(expert_out, inv_map, weights, bias_c, eids_c)

    @staticmethod
    def backward(ctx, grad_out):
        expert_out, weights, sorted_token_idx, bias, expert_ids, offs = ctx.saved_tensors
        n_inputs = len(ctx.needs_input_grad)
        if not grad_out.is_cuda:
            gathered = grad_out.index_select(0, sorted_token_idx)
            grad_expert = gathered * weights.unsqueeze(-1).to(gathered.dtype)
            grad_weights = None
            if ctx.weight_grad:
                y = expert_out if bias is None else expert_out + bias.index_select(0, expert_ids).to(expert_out.dtype)
                accumulate = torch.promote_types(y.dtype, torch.float32)  # fp32 at least, fp64 kept
                grad_weights = (gathered.to(accumulate) * y.to(accumulate)).sum(-1).to(weights.dtype)
            grad_bias = _reduce_sorted_bias_grad(grad_expert, offs, ctx.bias_dtype) if ctx.bias_grad else None
            return (grad_expert, grad_weights, None, None, grad_bias, None, None)[:n_inputs]
        # Autograd casts the incoming gradient to the forward output's dtype, which is expert_out's.
        n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
        # Under EP the gradient arrives as a row-strided view of the padded transport buffer, read in place.
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        has_bias_bwd = bias is not None and expert_ids is not None
        use_fused_seg = (
            fused_unpermute_bias_bwd_enabled()
            and ctx.bias_grad
            and offs is not None
            and grad_out.dtype != torch.float64
            and ctx.bias_dtype != torch.float64
        )
        if use_fused_seg and n_sorted and offs.numel() > 0 and unpermute_bwd_balanced_enabled():
            grad_weights, grad_bias = _run_balanced_unpermute_bwd(
                grad_out,
                expert_out,
                weights,
                bias,
                offs,
                sorted_token_idx,
                grad_expert,
                has_bias_bwd,
                ctx.weight_grad,
                ctx.bias_dtype,
            )
            return (grad_expert, grad_weights, None, None, grad_bias, None, None)[:n_inputs]
        if use_fused_seg and n_sorted:
            num_experts = offs.numel()
            split_r = _bias_split_r(num_experts, n_sorted, grad_out.device)
            n_col_tiles = triton.cdiv(hidden, _SEG_BWD_BLOCK_H)
            grad_w_part = torch.empty(
                (n_sorted, n_col_tiles) if ctx.weight_grad else (0, n_col_tiles),
                device=grad_out.device,
                dtype=torch.float32,
            )
            db_part = torch.empty((split_r * num_experts, hidden), device=grad_out.device, dtype=torch.float32)
            exp_arg = expert_out if ctx.weight_grad else grad_expert
            bias_arg = bias if has_bias_bwd else grad_expert
            same_bias_dtype = has_bias_bwd and bias.dtype == expert_out.dtype
            launch_triton_fast(
                _weighted_unpermute_bwd_segmented_kernel,
                (num_experts * split_r, n_col_tiles),
                (
                    grad_out.dtype,
                    exp_arg.dtype,
                    weights.dtype,
                    bias_arg.dtype,
                    offs.dtype,
                    sorted_token_idx.dtype,
                    num_experts,
                    hidden,
                    n_col_tiles,
                    has_bias_bwd,
                    same_bias_dtype,
                ),
                (
                    grad_out,
                    exp_arg,
                    weights,
                    bias_arg,
                    offs,
                    sorted_token_idx,
                    grad_expert,
                    grad_w_part,
                    db_part,
                    num_experts,
                    hidden,
                    n_col_tiles,
                    grad_out.stride(0),
                    split_r,
                    int(ctx.weight_grad),
                    has_bias_bwd,
                    same_bias_dtype,
                    True,
                    _SEG_BWD_BLOCK_H,
                ),
                device_index=grad_out.device.index,
                kwargs=_SEG_BWD_KWARGS,
            )
            grad_weights = (
                (grad_w_part.squeeze(1) if n_col_tiles == 1 else grad_w_part.sum(dim=1))
                if ctx.weight_grad
                else torch.empty(0, device=grad_out.device, dtype=torch.float32)
            )
            grad_bias = (
                db_part.to(ctx.bias_dtype)
                if split_r == 1
                else db_part.view(split_r, num_experts, hidden).sum(dim=0).to(ctx.bias_dtype)
            )
        else:
            grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
            rows_per_cta = _UNPERMUTE_ROWS_PER_CTA if fused_unpermute_bias_bwd_enabled() else 1
            if n_sorted:
                exp_arg = expert_out if ctx.weight_grad else grad_expert
                bias_arg = bias if has_bias_bwd else grad_expert
                eids_arg = expert_ids if has_bias_bwd else sorted_token_idx
                same_bias_dtype = has_bias_bwd and bias.dtype == expert_out.dtype
                exact_h = hidden % _BLOCK_H == 0
                launch_triton_fast(
                    _weighted_unpermute_bwd_kernel,
                    (triton.cdiv(n_sorted, rows_per_cta),),
                    (
                        grad_out.dtype,
                        exp_arg.dtype,
                        weights.dtype,
                        bias_arg.dtype,
                        eids_arg.dtype,
                        sorted_token_idx.dtype,
                        hidden,
                        has_bias_bwd,
                        same_bias_dtype,
                        exact_h,
                        rows_per_cta,
                    ),
                    (
                        grad_out,
                        exp_arg,
                        weights,
                        bias_arg,
                        eids_arg,
                        sorted_token_idx,
                        grad_expert,
                        grad_weights,
                        n_sorted,
                        hidden,
                        grad_out.stride(0),
                        int(ctx.weight_grad),
                        has_bias_bwd,
                        same_bias_dtype,
                        exact_h,
                        rows_per_cta,
                        _BLOCK_H,
                    ),
                    device_index=grad_out.device.index,
                )
            grad_bias = _reduce_sorted_bias_grad(grad_expert, offs, ctx.bias_dtype) if ctx.bias_grad else None
        return (
            grad_expert,
            grad_weights.to(weights.dtype) if ctx.weight_grad else None,
            None,
            None,
            grad_bias,
            None,
            None,
        )[:n_inputs]


@triton.jit(do_not_specialize=["split_r", "row_stride", "col_stride"])
def _expert_bias_sum_kernel(
    grad,
    ends,
    result,
    num_experts,
    width,
    split_r,
    row_stride,
    col_stride,
    CONTIGUOUS_COLS: tl.constexpr,
    COLS: tl.constexpr,
):
    prog = tl.program_id(0)
    expert = prog // split_r
    split_idx = prog % split_r
    begin = tl.load(ends + expert - 1, mask=expert > 0, other=0).to(tl.int64)
    end = tl.load(ends + expert).to(tl.int64)
    seg_len = end - begin
    chunk = (seg_len + split_r - 1) // split_r
    r = begin + split_idx.to(tl.int64) * chunk
    r_end = tl.minimum(r + chunk, end)

    cols = tl.program_id(1) * COLS + tl.arange(0, COLS)
    col_mask = cols < width
    col_offs = cols.to(tl.int64) if CONTIGUOUS_COLS else cols.to(tl.int64) * col_stride
    acc = tl.zeros((COLS,), dtype=tl.float32)
    while r < r_end:
        vals = tl.load(grad + r * row_stride + col_offs, mask=col_mask, other=0.0)
        acc += vals.to(tl.float32)
        r += 1
    slot = (split_idx * num_experts + expert).to(tl.int64)
    tl.store(result + slot * width + cols, acc, mask=col_mask)


class MoEExpertBiasGather(torch.autograd.Function):
    """Gather bias rows in sorted expert order. Backward sums each expert's interval in fp32."""

    @staticmethod
    def forward(ctx, bias: torch.Tensor, eids: torch.Tensor, ends: torch.Tensor | None = None):
        ctx.save_for_backward(eids if ends is None else ends)
        ctx.num_experts = bias.shape[0]
        ctx.sorted_groups = ends is not None
        return bias.index_select(0, eids)

    @staticmethod
    def backward(ctx, grad_out):
        if not ctx.sorted_groups:
            (eids,) = ctx.saved_tensors
            onehot = (torch.arange(ctx.num_experts, device=eids.device)[:, None] == eids).to(grad_out.dtype)
            return (onehot @ grad_out, None, None)[: len(ctx.needs_input_grad)]
        (ends,) = ctx.saved_tensors
        return _reduce_sorted_bias_grad(grad_out, ends, grad_out.dtype), None, None


def warm_permute_kernels(
    num_tokens: int,
    hidden: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
) -> None:
    """Call with grad enabled. The operands are zeros, drawn from no generator, so a call inside a recompute region
    leaves the RNG where the recompute expects it; the kernels compile on shape and dtype alone."""
    sorted_token_idx = torch.arange(num_tokens, device=device).repeat_interleave(top_k)
    inv_map = build_inv_map(sorted_token_idx, num_tokens, top_k)
    n_sorted = sorted_token_idx.numel()
    tokens = torch.zeros((num_tokens, hidden), device=device, dtype=dtype, requires_grad=True)
    expert_out = torch.zeros((n_sorted, hidden), device=device, dtype=dtype, requires_grad=True)
    weights = torch.zeros((n_sorted,), device=device, dtype=dtype, requires_grad=True)
    permuted = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
    unpermuted = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
    torch.autograd.grad(permuted.sum() + unpermuted.sum(), (tokens, expert_out, weights))
    if bias_dtype is not None:
        bias = torch.zeros((1, hidden), device=device, dtype=bias_dtype, requires_grad=True)
        eids = torch.zeros((n_sorted,), device=device, dtype=torch.long)
        offs = torch.tensor([n_sorted], device=device, dtype=torch.int32)
        unpermuted_biased = MoEWeightedUnpermute.apply(
            expert_out, weights, sorted_token_idx, inv_map, bias, eids, offs
        )
        torch.autograd.grad(unpermuted_biased.sum(), (expert_out, weights, bias))
    _warm_index_select(hidden, device, dtype)


def _warm_index_select(width: int, device: torch.device, dtype: torch.dtype) -> None:
    """At ``dtype`` and fp32, as expert biases are fp32 masters under ``fp32_experts``. Which of the two kernels a
    gather takes follows the routing, and CUDA loads a kernel on its first launch, which mid-step blocks the host while
    every peer waits in the next combine."""
    for value_dtype in dict.fromkeys((dtype, torch.float32)):
        rows = torch.zeros((1, width), device=device, dtype=value_dtype)
        for count in (1, _SMALL_INDEX_ROWS + 1):
            rows.index_select(0, torch.zeros(count, dtype=torch.long, device=device))
