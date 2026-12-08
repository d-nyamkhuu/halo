"""Fused GPT-OSS expert bias + clamped-SwiGLU kernels for grouped-GEMM MoE layers.

Eliminates separate bias gather (`index_select`), bias addition, interleaved split/concat copies
(`_PackedGateUp`), and the separate backward bias-reduction pass over the `[N_sorted, 2M]`
projection plane by fusing all four into one forward and one segmented backward Triton kernel."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

import halo.hardware as _hardware
import halo.kernels.moe_permute as _moe_permute
from halo.env import env_flag
from halo.kernels.fused_glu import fused_glu_enabled, gptoss_glu_eager
from halo.kernels.moe_permute import MoEExpertBiasGather

try:
    from halo.kernels.triton_fast_launch import launch_triton_fast
except ImportError:

    def launch_triton_fast(jit_fn, grid, _cache_key, args, *, device_index, kwargs=None):
        jit_fn[grid](*args, **(kwargs or {}))


_FWD_BLOCK_M = 256
_FWD_NUM_WARPS = 4
# 1D per-row backward avoids Triton's 3D (ROWS, BLOCK_M, 2) tl.split/tl.interleave shared-memory spills
# (139 -> ~32 regs), and higher SPLIT_R breaks routing-skew tail stragglers on wide Hopper/Blackwell GPUs.
_BWD_BLOCK_M = 256
_BWD_NUM_WARPS = 4
_FWD_KWARGS = {"num_warps": _FWD_NUM_WARPS}
_BWD_KWARGS = {"num_warps": _BWD_NUM_WARPS}
_SPLIT_R_MIN_ROWS_PER_SPLIT = 64
_SPLIT_R_MAX_PROGRAMS = 1024
_SPLIT_R_SMS_MULT = 8
_SPLIT_R_CAP = 32

_BALANCED_GLU_MIN_ROWS = 32
_BALANCED_GLU_SM_MULT = 8

# Exact (major, minor) -> (fwd_block_m, fwd_warps, bwd_block_m, bwd_warps).
_GLU_BALANCED_CONFIGS: dict[tuple[int, int], tuple[int, int, int, int]] = {
    (9, 0): (1024, 8, 512, 4),
    (10, 0): (1024, 8, 512, 4),
    (10, 3): (1024, 8, 512, 4),
    (12, 0): (1024, 4, 512, 4),
    (12, 1): (1024, 4, 512, 4),
}
_GLU_BALANCED_FALLBACK = (512, 4, 512, 4)


def gptoss_glu_balanced_enabled() -> bool:
    """Resolved ``HALO_GPTOSS_GLU_BALANCED`` flag (skew-balanced uniform row-tiled GPT-OSS bias-GLU)."""
    return env_flag("HALO_GPTOSS_GLU_BALANCED", default=True)


def _glu_balanced_config(device: torch.device | None) -> tuple[int, int, int, int]:
    if device is None or device.type != "cuda":
        return _GLU_BALANCED_FALLBACK
    return _GLU_BALANCED_CONFIGS.get(_hardware.device_capability(device), _GLU_BALANCED_FALLBACK)


def _max_split_programs(device: torch.device | None) -> int:
    if device is None or device.type != "cuda":
        return _SPLIT_R_MAX_PROGRAMS
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return max(256, _SPLIT_R_SMS_MULT * _hardware.device_sm_count(idx))


@triton.jit
def _gptoss_glu_fwd_math(gate, up, alpha, limit):
    up_g = tl.minimum(tl.maximum(up, -limit), limit) + 1.0
    gate_a = tl.minimum(gate, limit)
    s = tl.sigmoid(gate_a * alpha)
    return gate_a * s * up_g


@triton.jit
def _gptoss_glu_bwd_math(gate, up, dout, alpha, limit):
    up_g = tl.minimum(tl.maximum(up, -limit), limit) + 1.0
    gate_a = tl.minimum(gate, limit)
    s = tl.sigmoid(gate_a * alpha)
    glu = gate_a * s
    dglu = s + gate_a * alpha * s * (1.0 - s)
    up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
    gate_in = tl.where(gate <= limit, 1.0, 0.0)
    return dout * up_g * dglu * gate_in, dout * glu * up_in


@triton.jit(do_not_specialize=["n_rows", "split_r"])
def _interleaved_bias_glu_fwd_kernel(
    gate_up_ptr,
    bias_ptr,
    offs_ptr,
    out_ptr,
    n_rows,
    width,
    split_r,
    stride_gu,
    stride_b,
    stride_out,
    alpha,
    limit,
    HAS_BIAS: tl.constexpr,
    SAME_BIAS_DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    prog = tl.program_id(0)
    expert = prog // split_r
    split_idx = prog % split_r
    col0 = tl.program_id(1) * BLOCK_M
    cols = col0 + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    pair_cols = 2 * col0 + tl.arange(0, 2 * BLOCK_M)
    pair_mask = pair_cols < (2 * width)

    begin = tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0).to(tl.int64)
    end = tl.load(offs_ptr + expert).to(tl.int64)
    seg_len = end - begin
    chunk = (seg_len + split_r - 1) // split_r
    r = begin + split_idx.to(tl.int64) * chunk
    r_end = tl.minimum(r + chunk, end)

    if HAS_BIAS:
        bias_pair = tl.load(bias_ptr + expert.to(tl.int64) * stride_b + pair_cols, mask=pair_mask, other=0.0)
        b_g, b_u = tl.split(tl.reshape(bias_pair, (BLOCK_M, 2)))

    while r < r_end:
        raw_pair = tl.load(gate_up_ptr + r * stride_gu + pair_cols, mask=pair_mask, other=0.0)
        raw_g, raw_u = tl.split(tl.reshape(raw_pair, (BLOCK_M, 2)))
        if HAS_BIAS:
            if SAME_BIAS_DTYPE:
                g = (raw_g + b_g).to(tl.float32)
                u = (raw_u + b_u).to(tl.float32)
            else:
                g = raw_g.to(tl.float32) + b_g.to(tl.float32)
                u = raw_u.to(tl.float32) + b_u.to(tl.float32)
        else:
            g = raw_g.to(tl.float32)
            u = raw_u.to(tl.float32)
        out = _gptoss_glu_fwd_math(g, u, alpha, limit)
        tl.store(out_ptr + r * stride_out + cols, out, mask=col_mask)
        r += 1


@triton.jit(do_not_specialize=["n_rows", "split_r"])
def _interleaved_bias_glu_bwd_kernel(
    gate_up_ptr,
    bias_ptr,
    offs_ptr,
    dout_ptr,
    dgu_ptr,
    dbias_ptr,
    n_rows,
    num_experts,
    width,
    split_r,
    stride_gu,
    stride_b,
    stride_dout,
    stride_dgu,
    stride_db,
    alpha,
    limit,
    HAS_BIAS: tl.constexpr,
    SAME_BIAS_DTYPE: tl.constexpr,
    NEED_BIAS_GRAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    prog = tl.program_id(0)
    expert = prog // split_r
    split_idx = prog % split_r
    col0 = tl.program_id(1) * BLOCK_M
    cols = col0 + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    pair_cols = 2 * col0 + tl.arange(0, 2 * BLOCK_M)
    pair_mask = pair_cols < (2 * width)

    begin = tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0).to(tl.int64)
    end = tl.load(offs_ptr + expert).to(tl.int64)
    seg_len = end - begin
    chunk = (seg_len + split_r - 1) // split_r
    r_start = begin + split_idx.to(tl.int64) * chunk
    r_end = tl.minimum(r_start + chunk, end)

    if HAS_BIAS:
        bias_pair = tl.load(bias_ptr + expert.to(tl.int64) * stride_b + pair_cols, mask=pair_mask, other=0.0)
        b_g, b_u = tl.split(tl.reshape(bias_pair, (BLOCK_M, 2)))

    db_g = tl.zeros((BLOCK_M,), dtype=tl.float32)
    db_u = tl.zeros((BLOCK_M,), dtype=tl.float32)

    r = r_start
    while r < r_end:
        raw_pair = tl.load(gate_up_ptr + r * stride_gu + pair_cols, mask=pair_mask, other=0.0)
        raw_g, raw_u = tl.split(tl.reshape(raw_pair, (BLOCK_M, 2)))
        if HAS_BIAS:
            if SAME_BIAS_DTYPE:
                g = (raw_g + b_g).to(tl.float32)
                u = (raw_u + b_u).to(tl.float32)
            else:
                g = raw_g.to(tl.float32) + b_g.to(tl.float32)
                u = raw_u.to(tl.float32) + b_u.to(tl.float32)
        else:
            g = raw_g.to(tl.float32)
            u = raw_u.to(tl.float32)
        dout = tl.load(dout_ptr + r * stride_dout + cols, mask=col_mask, other=0.0).to(tl.float32)
        dgate, dup = _gptoss_glu_bwd_math(g, u, dout, alpha, limit)
        dgate_cast = dgate.to(raw_g.dtype)
        dup_cast = dup.to(raw_u.dtype)
        if NEED_BIAS_GRAD:
            db_g += dgate_cast.to(tl.float32)
            db_u += dup_cast.to(tl.float32)
        dpair = tl.interleave(dgate_cast, dup_cast)
        tl.store(dgu_ptr + r * stride_dgu + pair_cols, dpair, mask=pair_mask)
        r += 1

    if NEED_BIAS_GRAD:
        db_slot = (split_idx * num_experts + expert).to(tl.int64)
        db_pair = tl.interleave(db_g, db_u)
        tl.store(dbias_ptr + db_slot * stride_db + pair_cols, db_pair, mask=pair_mask)


@triton.jit(do_not_specialize=["n_rows", "num_experts", "chunk"])
def _interleaved_bias_glu_fwd_balanced_kernel(
    gate_up_ptr,
    bias_ptr,
    offs_ptr,
    out_ptr,
    n_rows,
    num_experts,
    width,
    chunk,
    stride_gu,
    stride_b,
    stride_out,
    alpha,
    limit,
    HAS_BIAS: tl.constexpr,
    SAME_BIAS_DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Uniform row-tiled fused interleaved bias + clamped-SwiGLU forward (0% routing-skew wave imbalance)."""
    tile_id = tl.program_id(0)
    col0 = tl.program_id(1) * BLOCK_M
    cols = col0 + tl.max_contiguous(tl.arange(0, BLOCK_M), BLOCK_M)
    col_mask = cols < width
    pair_cols = 2 * col0 + tl.max_contiguous(tl.arange(0, 2 * BLOCK_M), 2 * BLOCK_M)
    pair_mask = pair_cols < (2 * width)

    r_start = tile_id.to(tl.int64) * chunk
    r_end = tl.minimum(r_start + chunk, n_rows)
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

    r = r_start
    while r < r_end:
        seg_end = tl.load(offs_ptr + e).to(tl.int64)
        while seg_end <= r:
            e += 1
            seg_end = tl.load(offs_ptr + e).to(tl.int64)
        sub_end = tl.minimum(seg_end, r_end)

        if HAS_BIAS:
            bias_pair = tl.load(
                bias_ptr + e * stride_b + pair_cols, mask=pair_mask, other=0.0, eviction_policy="evict_last"
            )
            b_g, b_u = tl.split(tl.reshape(bias_pair, (BLOCK_M, 2)))

        cur = r
        while cur < sub_end:
            raw_pair = tl.load(
                gate_up_ptr + cur * stride_gu + pair_cols, mask=pair_mask, other=0.0, eviction_policy="evict_first"
            )
            raw_g, raw_u = tl.split(tl.reshape(raw_pair, (BLOCK_M, 2)))
            if HAS_BIAS:
                if SAME_BIAS_DTYPE:
                    g = (raw_g + b_g).to(tl.float32)
                    u = (raw_u + b_u).to(tl.float32)
                else:
                    g = raw_g.to(tl.float32) + b_g.to(tl.float32)
                    u = raw_u.to(tl.float32) + b_u.to(tl.float32)
            else:
                g = raw_g.to(tl.float32)
                u = raw_u.to(tl.float32)
            out = _gptoss_glu_fwd_math(g, u, alpha, limit)
            tl.store(out_ptr + cur * stride_out + cols, out, mask=col_mask, eviction_policy="evict_first")
            cur += 1

        r = sub_end
        e += 1


@triton.jit(do_not_specialize=["n_rows", "num_experts", "num_row_tiles", "chunk"])
def _interleaved_bias_glu_bwd_balanced_kernel(
    gate_up_ptr,
    bias_ptr,
    offs_ptr,
    dout_ptr,
    dgu_ptr,
    dbias_part_ptr,
    n_rows,
    num_experts,
    width,
    num_row_tiles,
    chunk,
    stride_gu,
    stride_b,
    stride_dout,
    stride_dgu,
    stride_db,
    alpha,
    limit,
    HAS_BIAS: tl.constexpr,
    SAME_BIAS_DTYPE: tl.constexpr,
    NEED_BIAS_GRAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Uniform row-tiled fused interleaved bias + clamped-SwiGLU backward with zero-atomic deterministic
    ``db_mid + db_tail`` per-expert bias-gradient accumulation."""
    tile_id = tl.program_id(0)
    col0 = tl.program_id(1) * BLOCK_M
    cols = col0 + tl.max_contiguous(tl.arange(0, BLOCK_M), BLOCK_M)
    col_mask = cols < width
    pair_cols = 2 * col0 + tl.max_contiguous(tl.arange(0, 2 * BLOCK_M), 2 * BLOCK_M)
    pair_mask = pair_cols < (2 * width)

    r_start = tile_id.to(tl.int64) * chunk
    r_end = tl.minimum(r_start + chunk, n_rows)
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

    r = r_start
    while r < r_end:
        seg_end = tl.load(offs_ptr + e).to(tl.int64)
        while seg_end <= r:
            e += 1
            seg_end = tl.load(offs_ptr + e).to(tl.int64)
        sub_end = tl.minimum(seg_end, r_end)

        if HAS_BIAS:
            bias_pair = tl.load(
                bias_ptr + e * stride_b + pair_cols, mask=pair_mask, other=0.0, eviction_policy="evict_last"
            )
            b_g, b_u = tl.split(tl.reshape(bias_pair, (BLOCK_M, 2)))

        db_g = tl.zeros((BLOCK_M,), dtype=tl.float32)
        db_u = tl.zeros((BLOCK_M,), dtype=tl.float32)

        cur = r
        while cur < sub_end:
            raw_pair = tl.load(
                gate_up_ptr + cur * stride_gu + pair_cols, mask=pair_mask, other=0.0, eviction_policy="evict_first"
            )
            raw_g, raw_u = tl.split(tl.reshape(raw_pair, (BLOCK_M, 2)))
            if HAS_BIAS:
                if SAME_BIAS_DTYPE:
                    g = (raw_g + b_g).to(tl.float32)
                    u = (raw_u + b_u).to(tl.float32)
                else:
                    g = raw_g.to(tl.float32) + b_g.to(tl.float32)
                    u = raw_u.to(tl.float32) + b_u.to(tl.float32)
            else:
                g = raw_g.to(tl.float32)
                u = raw_u.to(tl.float32)
            dout = tl.load(
                dout_ptr + cur * stride_dout + cols, mask=col_mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
            dgate, dup = _gptoss_glu_bwd_math(g, u, dout, alpha, limit)
            dgate_cast = dgate.to(raw_g.dtype)
            dup_cast = dup.to(raw_u.dtype)
            if NEED_BIAS_GRAD:
                db_g += dgate_cast.to(tl.float32)
                db_u += dup_cast.to(tl.float32)
            dpair = tl.interleave(dgate_cast, dup_cast)
            tl.store(dgu_ptr + cur * stride_dgu + pair_cols, dpair, mask=pair_mask, eviction_policy="evict_first")
            cur += 1

        if NEED_BIAS_GRAD:
            slot = tl.where(seg_end <= r_end, e + num_row_tiles, tile_id.to(tl.int64))
            db_pair = tl.interleave(db_g, db_u)
            tl.store(dbias_part_ptr + slot * stride_db + pair_cols, db_pair, mask=pair_mask)

        r = sub_end
        e += 1


def _split_r(num_experts: int, n_rows: int, device: torch.device | None = None) -> int:
    """Power-of-2 row split factor per expert so wide GPUs stay saturated under routing skew without atomics."""
    if num_experts <= 0 or n_rows < _SPLIT_R_MIN_ROWS_PER_SPLIT:
        return 1
    max_by_experts = max(1, _max_split_programs(device) // num_experts)
    # Assume hot experts carry up to ~4x mean load when sizing splits.
    skew_splits = (4 * n_rows) // max(num_experts * _SPLIT_R_MIN_ROWS_PER_SPLIT, 1)
    target = max(1, min(_SPLIT_R_CAP, max_by_experts, skew_splits))
    split = 1
    while split * 2 <= target:
        split *= 2
    return split


class _FusedInterleavedBiasGptOssGLU(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        bias: torch.Tensor | None,
        expert_ids: torch.Tensor,
        offs: torch.Tensor,
        alpha: float,
        limit: float,
    ) -> torch.Tensor:
        gate_up = gate_up.contiguous()
        bias_c = bias.contiguous() if bias is not None else None
        offs_c = offs.to(torch.int32).contiguous()
        n_rows, two_m = gate_up.shape
        width = two_m // 2
        num_experts = offs_c.numel()
        out = torch.empty((n_rows, width), device=gate_up.device, dtype=gate_up.dtype)
        has_bias = bias_c is not None
        same_bias_dtype = has_bias and bias_c.dtype == gate_up.dtype
        if n_rows > 0:
            split_r = _split_r(num_experts, n_rows, gate_up.device)
            bias_arg = bias_c if has_bias else gate_up
            grid = (num_experts * split_r, triton.cdiv(width, _FWD_BLOCK_M))
            launch_triton_fast(
                _interleaved_bias_glu_fwd_kernel,
                grid,
                (gate_up.dtype, bias_arg.dtype, width, has_bias, same_bias_dtype),
                (
                    gate_up,
                    bias_arg,
                    offs_c,
                    out,
                    n_rows,
                    width,
                    split_r,
                    gate_up.stride(0),
                    bias_c.stride(0) if has_bias else 0,
                    out.stride(0),
                    alpha,
                    limit,
                    has_bias,
                    same_bias_dtype,
                    _FWD_BLOCK_M,
                ),
                device_index=gate_up.device.index,
                kwargs=_FWD_KWARGS,
            )
        ctx.save_for_backward(gate_up, bias_c, offs_c)
        ctx.alpha = alpha
        ctx.limit = limit
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate_up, bias, offs = ctx.saved_tensors
        n_rows, two_m = gate_up.shape
        width = two_m // 2
        num_experts = offs.numel()
        has_bias = bias is not None
        need_bias_grad = has_bias and ctx.needs_input_grad[1]
        d_gate_up = torch.empty_like(gate_up)
        if n_rows == 0:
            grad_bias = torch.zeros_like(bias) if need_bias_grad else None
            return d_gate_up, grad_bias, None, None, None, None

        grad_out = grad_out.contiguous()
        split_r = _split_r(num_experts, n_rows, gate_up.device)
        # Always allocate the partial bias buffer in fp32 so dbias_ptr keeps one pointer dtype across all split_r
        # values, avoiding mid-run Triton recompilation / CUDA lazy loads when EP receive sizes cross split boundaries.
        db_buf = (
            torch.empty((split_r * num_experts, two_m), device=bias.device, dtype=torch.float32)
            if need_bias_grad
            else d_gate_up
        )

        bias_arg = bias if has_bias else gate_up
        same_bias_dtype = has_bias and bias.dtype == gate_up.dtype
        grid = (num_experts * split_r, triton.cdiv(width, _BWD_BLOCK_M))
        launch_triton_fast(
            _interleaved_bias_glu_bwd_kernel,
            grid,
            (
                gate_up.dtype,
                bias_arg.dtype,
                grad_out.dtype,
                db_buf.dtype,
                num_experts,
                width,
                has_bias,
                same_bias_dtype,
                need_bias_grad,
            ),
            (
                gate_up,
                bias_arg,
                offs,
                grad_out,
                d_gate_up,
                db_buf,
                n_rows,
                num_experts,
                width,
                split_r,
                gate_up.stride(0),
                bias.stride(0) if has_bias else 0,
                grad_out.stride(0),
                d_gate_up.stride(0),
                db_buf.stride(0) if need_bias_grad else 0,
                ctx.alpha,
                ctx.limit,
                has_bias,
                same_bias_dtype,
                need_bias_grad,
                _BWD_BLOCK_M,
            ),
            device_index=gate_up.device.index,
            kwargs=_BWD_KWARGS,
        )
        if not need_bias_grad:
            grad_bias = None
        elif split_r == 1:
            grad_bias = db_buf.to(bias.dtype)
        else:
            grad_bias = db_buf.view(split_r, num_experts, two_m).sum(dim=0).to(bias.dtype)
        return d_gate_up, grad_bias, None, None, None, None


class _BalancedInterleavedBiasGptOssGLU(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        bias: torch.Tensor | None,
        expert_ids: torch.Tensor,
        offs: torch.Tensor,
        alpha: float,
        limit: float,
    ) -> torch.Tensor:
        gate_up = gate_up.contiguous()
        bias_c = bias.contiguous() if bias is not None else None
        offs_c = offs.to(torch.int32).contiguous()
        n_rows, two_m = gate_up.shape
        width = two_m // 2
        num_experts = offs_c.numel()
        out = torch.empty((n_rows, width), device=gate_up.device, dtype=gate_up.dtype)
        has_bias = bias_c is not None
        same_bias_dtype = has_bias and bias_c.dtype == gate_up.dtype
        if n_rows > 0 and num_experts > 0:
            fwd_block_m, fwd_warps, _, _ = _glu_balanced_config(gate_up.device)
            n_col_tiles = triton.cdiv(width, fwd_block_m)
            num_row_tiles, chunk = _moe_permute.balanced_row_tiling(
                n_rows,
                n_col_tiles,
                gate_up.device,
                sm_mult=_BALANCED_GLU_SM_MULT,
                min_rows=_BALANCED_GLU_MIN_ROWS,
            )
            bias_arg = bias_c if has_bias else gate_up
            _moe_permute._launch_balanced(
                _interleaved_bias_glu_fwd_balanced_kernel,
                (num_row_tiles, n_col_tiles),
                (
                    gate_up.dtype,
                    bias_arg.dtype,
                    offs_c.dtype,
                    width,
                    has_bias,
                    same_bias_dtype,
                    fwd_block_m,
                    fwd_warps,
                ),
                (
                    gate_up,
                    bias_arg,
                    offs_c,
                    out,
                    n_rows,
                    num_experts,
                    width,
                    chunk,
                    gate_up.stride(0),
                    bias_c.stride(0) if has_bias else 0,
                    out.stride(0),
                    alpha,
                    limit,
                    has_bias,
                    same_bias_dtype,
                    fwd_block_m,
                ),
                device_index=gate_up.device.index,
                kwargs=_moe_permute._WARPS_KWARGS.get(fwd_warps) or {"num_warps": fwd_warps},
            )
        ctx.save_for_backward(gate_up, bias_c, offs_c)
        ctx.alpha = alpha
        ctx.limit = limit
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate_up, bias, offs = ctx.saved_tensors
        n_rows, two_m = gate_up.shape
        width = two_m // 2
        num_experts = offs.numel()
        has_bias = bias is not None
        need_bias_grad = has_bias and ctx.needs_input_grad[1]
        d_gate_up = torch.empty_like(gate_up)
        if n_rows == 0 or num_experts == 0:
            grad_bias = torch.zeros_like(bias) if need_bias_grad else None
            return d_gate_up, grad_bias, None, None, None, None

        grad_out = grad_out.contiguous()
        _, _, bwd_block_m, bwd_warps = _glu_balanced_config(gate_up.device)
        n_col_tiles = triton.cdiv(width, bwd_block_m)
        num_row_tiles, chunk = _moe_permute.balanced_row_tiling(
            n_rows,
            n_col_tiles,
            gate_up.device,
            sm_mult=_BALANCED_GLU_SM_MULT,
            min_rows=_BALANCED_GLU_MIN_ROWS,
        )
        db_buf = (
            torch.empty((num_row_tiles + num_experts, two_m), device=bias.device, dtype=torch.float32)
            if need_bias_grad
            else d_gate_up
        )
        bias_arg = bias if has_bias else gate_up
        same_bias_dtype = has_bias and bias.dtype == gate_up.dtype
        _moe_permute._launch_balanced(
            _interleaved_bias_glu_bwd_balanced_kernel,
            (num_row_tiles, n_col_tiles),
            (
                gate_up.dtype,
                bias_arg.dtype,
                offs.dtype,
                grad_out.dtype,
                db_buf.dtype,
                width,
                has_bias,
                same_bias_dtype,
                need_bias_grad,
                bwd_block_m,
                bwd_warps,
            ),
            (
                gate_up,
                bias_arg,
                offs,
                grad_out,
                d_gate_up,
                db_buf,
                n_rows,
                num_experts,
                width,
                num_row_tiles,
                chunk,
                gate_up.stride(0),
                bias.stride(0) if has_bias else 0,
                grad_out.stride(0),
                d_gate_up.stride(0),
                db_buf.stride(0) if need_bias_grad else 0,
                ctx.alpha,
                ctx.limit,
                has_bias,
                same_bias_dtype,
                need_bias_grad,
                bwd_block_m,
            ),
            device_index=gate_up.device.index,
            kwargs=_moe_permute._WARPS_KWARGS.get(bwd_warps) or {"num_warps": bwd_warps},
        )
        grad_bias = (
            _moe_permute.reduce_dbias_mid_tail(db_buf, offs, num_row_tiles, chunk, bias.dtype)
            if need_bias_grad
            else None
        )
        return d_gate_up, grad_bias, None, None, None, None


def fused_interleaved_bias_gptoss_glu(
    gate_up: torch.Tensor,
    bias: torch.Tensor | None,
    expert_ids: torch.Tensor,
    offs: torch.Tensor,
    alpha: float,
    limit: float,
) -> torch.Tensor:
    """Fused interleaved bias add + clamped SwiGLU on `[N_sorted, 2M]` sorted expert projections."""
    if gate_up.is_cuda and fused_glu_enabled() and gate_up.dtype != torch.float64:
        if gptoss_glu_balanced_enabled():
            return _BalancedInterleavedBiasGptOssGLU.apply(gate_up, bias, expert_ids, offs, float(alpha), float(limit))
        return _FusedInterleavedBiasGptOssGLU.apply(gate_up, bias, expert_ids, offs, float(alpha), float(limit))
    projected = gate_up if bias is None else gate_up + MoEExpertBiasGather.apply(bias, expert_ids, offs)
    return gptoss_glu_eager(projected[..., ::2], projected[..., 1::2], alpha, limit)
