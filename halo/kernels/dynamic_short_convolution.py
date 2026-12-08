"""Inkling 2's dynamic short convolution as one Triton kernel per direction: per token, the taps are the static
per-channel weights plus per-token, per-head deltas, summed over the window in fp32 without the ``[B, S, C, K]``
windows and weights the eager form materializes. The forward's tap sum follows vLLM's Inkling 2 conv op
(``vllm/models/inkling2/nvidia/ops/sconv.py``, Apache-2.0); the backward is the analytic one for training."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from halo.kernels.short_convolution import _context, _reach

# Tokens per program; a program covers one head's channels.
_BLOCK_T = 32


def _launch(rows: int, heads: int, head_dim: int) -> tuple[tuple[int, int], dict]:
    return (triton.cdiv(rows, _BLOCK_T), heads), {"BLOCK_T": _BLOCK_T, "BLOCK_D": triton.next_power_of_2(head_dim)}


# The row count changes every micro-batch; specialized, each class of it would compile its own binary mid-run.
@triton.jit(do_not_specialize=["n_rows", "S"])
def _dynamic_conv_fwd_kernel(
    x_ptr,
    mask_ptr,
    limit_ptr,
    static_ptr,
    dyn_ptr,
    out_ptr,
    n_rows,
    S,
    C,
    H,
    head_dim,
    scale,
    K: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    head = tl.program_id(1)
    cols = head * head_dim + tl.arange(0, BLOCK_D)
    col_mask = tl.arange(0, BLOCK_D) < head_dim
    row_mask = rows < n_rows
    t = rows % S
    acc = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
    for lag in tl.static_range(K):
        inside = _reach(limit_ptr, rows, t, row_mask, lag, HAS_LIMITS)
        tap = _context(x_ptr, mask_ptr, rows - lag, cols, inside, col_mask, C, HAS_MASK)
        static = tl.load(static_ptr + lag * C + cols, mask=col_mask, other=0.0).to(tl.float32)
        delta = tl.load(dyn_ptr + (rows * H + head) * K + lag, mask=row_mask, other=0.0).to(tl.float32)
        acc += tap * (static[None, :] + delta[:, None])
    m2 = row_mask[:, None] & col_mask[None, :]
    residual = tl.load(x_ptr + rows[:, None] * C + cols[None, :], mask=m2, other=0.0).to(tl.float32)
    tl.store(out_ptr + rows[:, None] * C + cols[None, :], (acc + residual) / scale, mask=m2)


@triton.jit(do_not_specialize=["n_rows", "S"])
def _dynamic_conv_bwd_kernel(
    x_ptr,
    mask_ptr,
    limit_ptr,
    static_ptr,
    dyn_ptr,
    grad_ptr,
    dx_ptr,
    ddyn_ptr,
    dstatic_ptr,
    n_rows,
    S,
    C,
    H,
    head_dim,
    scale,
    K: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    block = tl.program_id(0)
    rows = block.to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    head = tl.program_id(1)
    cols = head * head_dim + tl.arange(0, BLOCK_D)
    col_mask = tl.arange(0, BLOCK_D) < head_dim
    row_mask = rows < n_rows
    t = rows % S
    m2 = row_mask[:, None] & col_mask[None, :]
    grad = tl.load(grad_ptr + rows[:, None] * C + cols[None, :], mask=m2, other=0.0).to(tl.float32) / scale
    dcontext = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
    for lag in tl.static_range(K):
        # Taps this token's output read: the dynamic deltas' and static weights' gradients.
        inside = _reach(limit_ptr, rows, t, row_mask, lag, HAS_LIMITS)
        tap = _context(x_ptr, mask_ptr, rows - lag, cols, inside, col_mask, C, HAS_MASK)
        product = grad * tap
        tl.store(ddyn_ptr + (rows * H + head) * K + lag, tl.sum(product, axis=1), mask=row_mask)
        if dstatic_ptr is not None:
            tl.store(dstatic_ptr + (block * K + lag) * C + cols, tl.sum(product, axis=0), mask=col_mask)
        # Outputs that read this token at ``lag``: the token ``lag`` ahead in the same row.
        ahead = rows + lag
        ahead_row = row_mask & (ahead < n_rows) & (t + lag < S)
        reaches = _reach(limit_ptr, ahead, t + lag, ahead_row, lag, HAS_LIMITS)
        ahead_grad = tl.load(
            grad_ptr + ahead[:, None] * C + cols[None, :], mask=reaches[:, None] & col_mask[None, :], other=0.0
        ).to(tl.float32)
        static = tl.load(static_ptr + lag * C + cols, mask=col_mask, other=0.0).to(tl.float32)
        delta = tl.load(dyn_ptr + (ahead * H + head) * K + lag, mask=reaches, other=0.0).to(tl.float32)
        dcontext += ahead_grad / scale * (static[None, :] + delta[:, None])
    if HAS_MASK:
        keep = tl.load(mask_ptr + rows, mask=row_mask, other=0.0)
        dcontext = dcontext * keep[:, None]
    tl.store(dx_ptr + rows[:, None] * C + cols[None, :], grad + dcontext, mask=m2)


class _DynamicShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, padding_mask, limits, static_weight, dynamic_weights, kernel_size):
        batch, seq, channels = hidden_states.shape
        heads = dynamic_weights.shape[2]
        x = hidden_states.contiguous()
        static = static_weight.contiguous()
        dyn = dynamic_weights.contiguous()
        mask = None if padding_mask is None else padding_mask.to(torch.float32).contiguous()
        rows = batch * seq
        out = torch.empty_like(x)
        grid, tiles = _launch(rows, heads, channels // heads)
        args = (rows, seq, channels, heads, channels // heads, math.sqrt(2 * kernel_size + 1))
        flags = {"K": kernel_size, "HAS_MASK": mask is not None, "HAS_LIMITS": limits is not None}
        _dynamic_conv_fwd_kernel[grid](x, mask, limits, static, dyn, out, *args, **flags, **tiles)
        ctx.save_for_backward(x, mask, limits, static, dyn)
        ctx.args, ctx.flags, ctx.grid, ctx.tiles = args, flags, grid, tiles
        ctx.static_dtype = static_weight.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, mask, limits, static, dyn = ctx.saved_tensors
        dx = torch.empty_like(x)
        ddyn = torch.empty_like(dyn)
        dstatic_blocks = (
            torch.empty((ctx.grid[0], *static.shape), device=x.device, dtype=torch.float32)
            if ctx.needs_input_grad[3]
            else None
        )
        _dynamic_conv_bwd_kernel[ctx.grid](
            x, mask, limits, static, dyn, grad_out.contiguous(), dx, ddyn, dstatic_blocks,
            *ctx.args, **ctx.flags, **ctx.tiles,
        )  # fmt: skip
        dstatic = dstatic_blocks.sum(0).to(ctx.static_dtype) if dstatic_blocks is not None else None
        return dx, None, None, dstatic, ddyn, None


def dynamic_short_convolution(
    hidden_states: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weights: torch.Tensor,
    *,
    padding_mask: torch.Tensor | None = None,
    limits: torch.Tensor | None = None,
) -> torch.Tensor:
    """``hidden_states`` ``[B, S, C]``, ``static_weight`` ``[K, C]`` (tap 0 the current token), ``dynamic_weights``
    ``[B, S, H, K]`` shared within each of the ``H`` heads of ``C // H`` channels, ``padding_mask`` ``[B, S]`` zeroing
    padding tokens' inputs, ``limits`` ``[B * S]`` int32 positions past which no tap reaches (a packed row's
    ``position_ids``). Returns ``(sum_lag (static + dynamic) * x[t - lag] + x[t]) / sqrt(2K + 1)`` at the input dtype,
    the sum in fp32. CUDA only."""
    batch, seq, channels = hidden_states.shape
    kernel_size, static_channels = static_weight.shape
    if (
        dynamic_weights.ndim != 4
        or dynamic_weights.shape[:2] != (batch, seq)
        or dynamic_weights.shape[-1] != kernel_size
        or static_channels != channels
        or not dynamic_weights.shape[2]
        or channels % dynamic_weights.shape[2]
    ):
        raise ValueError("Dynamic taps must match the input batch, sequence, channels and static kernel width.")
    if padding_mask is not None:
        padding_mask = padding_mask.expand(batch, seq)
    if limits is not None:
        if limits.numel() != batch * seq:
            raise ValueError("Packed convolution needs one position per input token.")
        limits = limits.contiguous()
    if any(
        t is not None and t.device != hidden_states.device
        for t in (static_weight, dynamic_weights, limits, padding_mask)
    ):
        raise ValueError("Convolution weights, limits and padding mask must share the input device.")
    return _DynamicShortConvolution.apply(
        hidden_states, padding_mask, limits, static_weight, dynamic_weights, kernel_size
    )


def warm_dynamic_short_convolution_kernels(
    signatures: set[tuple[int, int, int]], *, dtype: torch.dtype, device: torch.device
) -> None:
    """Compile the forward and backward for each ``(channels, heads, kernel_size)``, with and without a padding mask
    and packed-row limits, so no call compiles one mid-run. Rank-local."""
    for channels, heads, kernel_size in sorted(signatures):
        for has_mask in (False, True):
            for has_limits in (False, True):
                hidden = torch.zeros((1, 2, channels), device=device, dtype=dtype, requires_grad=True)
                mask = torch.ones((1, 2), device=device, dtype=torch.long) if has_mask else None
                limits = torch.zeros(2, device=device, dtype=torch.int32) if has_limits else None
                for w_dtype in dict.fromkeys((dtype, torch.float32)):
                    static = torch.zeros((kernel_size, channels), device=device, dtype=w_dtype, requires_grad=True)
                    dynamic = torch.zeros((1, 2, heads, kernel_size), device=device, dtype=w_dtype, requires_grad=True)
                    for train_static in (False, True):
                        static.requires_grad_(train_static)
                        out = dynamic_short_convolution(
                            hidden,
                            static,
                            dynamic,
                            padding_mask=mask,
                            limits=limits,
                        )
                        torch.autograd.grad(
                            out.float().sum(), (hidden, dynamic, static) if train_static else (hidden, dynamic)
                        )
