"""Fused Triton kernel for Inkling 2's static short causal convolution.

Computes ``(causal_conv1d(mask(x), weight, bias) + x) / sqrt(K + 1)`` directly in ``[B, S, C]`` layout in fp32
without transposing, casting copies, or computing weight gradients when ``weight`` is frozen."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

_BLOCK_T = 64
_BLOCK_C = 128


def _launch(rows: int, channels: int) -> tuple[tuple[int, int], dict[str, int]]:
    block_c = min(_BLOCK_C, max(16, triton.next_power_of_2(channels)))
    return (triton.cdiv(rows, _BLOCK_T), triton.cdiv(channels, block_c)), {"BLOCK_T": _BLOCK_T, "BLOCK_C": block_c}


@triton.jit
def _reach(limit_ptr, rows, t, row_mask, lag, HAS_LIMITS: tl.constexpr):
    """Whether the tap at ``lag`` stays inside the token's row and document: ``lag <= position`` on a packed row."""
    inside = row_mask & (t >= lag)
    if HAS_LIMITS:
        limit = tl.load(limit_ptr + rows, mask=row_mask, other=0)
        inside = inside & (limit >= lag)
    return inside


@triton.jit
def _context(x_ptr, mask_ptr, rows, cols, inside, col_mask, C, HAS_MASK: tl.constexpr):
    """The fp32 input at ``rows`` with padding tokens zeroed, zero where ``inside`` is off."""
    m2 = inside[:, None] & col_mask[None, :]
    value = tl.load(x_ptr + rows[:, None] * C + cols[None, :], mask=m2, other=0.0).to(tl.float32)
    if HAS_MASK:
        keep = tl.load(mask_ptr + rows, mask=inside, other=0.0)
        value = value * keep[:, None]
    return value


@triton.jit(do_not_specialize=["n_rows", "S"])
def _short_conv_fwd_kernel(
    x_ptr,
    mask_ptr,
    limit_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    n_rows,
    S,
    C,
    inv_scale,
    K: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    row_mask = rows < n_rows
    col_mask = cols < C
    t = rows % S
    acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for lag in tl.static_range(K):
        inside = _reach(limit_ptr, rows, t, row_mask, lag, HAS_LIMITS)
        tap = _context(x_ptr, mask_ptr, rows - lag, cols, inside, col_mask, C, HAS_MASK)
        w = tl.load(weight_ptr + cols * K + (K - 1 - lag), mask=col_mask, other=0.0).to(tl.float32)
        acc += tap * w[None, :]
    if HAS_BIAS:
        b = tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        acc += b[None, :]
    m2 = row_mask[:, None] & col_mask[None, :]
    residual = tl.load(x_ptr + rows[:, None] * C + cols[None, :], mask=m2, other=0.0).to(tl.float32)
    tl.store(out_ptr + rows[:, None] * C + cols[None, :], (acc + residual) * inv_scale, mask=m2)


@triton.jit(do_not_specialize=["n_rows", "S"])
def _short_conv_bwd_kernel(
    x_ptr,
    mask_ptr,
    limit_ptr,
    weight_ptr,
    grad_ptr,
    dx_ptr,
    dw_ptr,
    db_ptr,
    n_rows,
    S,
    C,
    inv_scale,
    K: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    WRITE_X: tl.constexpr,
    WRITE_W: tl.constexpr,
    WRITE_B: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    block = tl.program_id(0).to(tl.int64)
    rows = block * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    row_mask = rows < n_rows
    col_mask = cols < C
    t = rows % S
    m2 = row_mask[:, None] & col_mask[None, :]
    grad = tl.load(grad_ptr + rows[:, None] * C + cols[None, :], mask=m2, other=0.0).to(tl.float32) * inv_scale

    if WRITE_B:
        tl.store(db_ptr + block * C + cols, tl.sum(grad, axis=0), mask=col_mask)

    if WRITE_W:
        for lag in tl.static_range(K):
            inside = _reach(limit_ptr, rows, t, row_mask, lag, HAS_LIMITS)
            tap = _context(x_ptr, mask_ptr, rows - lag, cols, inside, col_mask, C, HAS_MASK)
            dw_lag = tl.sum(grad * tap, axis=0)
            tl.store(dw_ptr + (block * C + cols) * K + (K - 1 - lag), dw_lag, mask=col_mask)

    if WRITE_X:
        dcontext = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
        for lag in tl.static_range(K):
            ahead = rows + lag
            ahead_row = row_mask & (ahead < n_rows) & (t + lag < S)
            reaches = _reach(limit_ptr, ahead, t + lag, ahead_row, lag, HAS_LIMITS)
            ahead_grad = (
                tl.load(
                    grad_ptr + ahead[:, None] * C + cols[None, :], mask=reaches[:, None] & col_mask[None, :], other=0.0
                ).to(tl.float32)
                * inv_scale
            )
            w = tl.load(weight_ptr + cols * K + (K - 1 - lag), mask=col_mask, other=0.0).to(tl.float32)
            dcontext += ahead_grad * w[None, :]
        if HAS_MASK:
            keep = tl.load(mask_ptr + rows, mask=row_mask, other=0.0)
            dcontext = dcontext * keep[:, None]
        tl.store(dx_ptr + rows[:, None] * C + cols[None, :], grad + dcontext, mask=m2)


class _ShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, padding_mask, limits, weight, bias, kernel_size):
        batch, seq, channels = hidden_states.shape
        x = hidden_states.contiguous()
        w = weight.contiguous()
        b = None if bias is None else bias.contiguous()
        mask = None if padding_mask is None else padding_mask.to(torch.float32).contiguous()
        rows = batch * seq
        out = torch.empty_like(x)
        inv_scale = 1.0 / math.sqrt(kernel_size + 1)
        grid, tiles = _launch(rows, channels)
        args = (rows, seq, channels, inv_scale)
        flags = {"K": kernel_size, "HAS_MASK": mask is not None, "HAS_LIMITS": limits is not None}
        if rows > 0:
            _short_conv_fwd_kernel[grid](x, mask, limits, w, b, out, *args, **flags, HAS_BIAS=b is not None, **tiles)
        # When weight is frozen (e.g. LoRA), backward dx depends only on grad_out and weight, so x is not saved.
        ctx.save_for_backward(x if ctx.needs_input_grad[3] else None, mask, limits, w)
        ctx.args, ctx.flags, ctx.grid, ctx.tiles = args, flags, grid, tiles
        ctx.x_shape, ctx.x_dtype = x.shape, x.dtype
        ctx.w_dtype = weight.dtype
        ctx.b_dtype = None if bias is None else bias.dtype
        ctx.has_bias = bias is not None
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, mask, limits, w = ctx.saved_tensors
        need_x, need_w, need_b = (
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[3],
            ctx.needs_input_grad[4] and ctx.has_bias,
        )
        if not (need_x or need_w or need_b):
            return None, None, None, None, None, None
        rows = ctx.args[0]
        channels = ctx.args[2]
        kernel_size = ctx.flags["K"]
        dx = torch.empty(ctx.x_shape, device=grad_out.device, dtype=ctx.x_dtype) if need_x else None
        dw_blocks = (
            torch.empty((ctx.grid[0], channels, kernel_size), device=grad_out.device, dtype=torch.float32)
            if need_w and rows > 0
            else None
        )
        db_blocks = (
            torch.empty((ctx.grid[0], channels), device=grad_out.device, dtype=torch.float32)
            if need_b and rows > 0
            else None
        )
        if rows > 0:
            _short_conv_bwd_kernel[ctx.grid](
                x if need_w else grad_out,
                mask,
                limits,
                w,
                grad_out.contiguous(),
                dx if need_x else grad_out,
                dw_blocks if need_w else w,
                db_blocks if need_b else w,
                *ctx.args,
                **ctx.flags,
                WRITE_X=need_x,
                WRITE_W=need_w,
                WRITE_B=need_b,
                **ctx.tiles,
            )
        dw = (
            dw_blocks.sum(0).to(ctx.w_dtype)
            if dw_blocks is not None
            else (torch.zeros_like(w, dtype=ctx.w_dtype) if need_w else None)
        )
        db = (
            db_blocks.sum(0).to(ctx.b_dtype)
            if db_blocks is not None
            else (torch.zeros((channels,), device=grad_out.device, dtype=ctx.b_dtype) if need_b else None)
        )
        return dx, None, None, dw, db, None


def short_convolution(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    padding_mask: torch.Tensor | None = None,
    limits: torch.Tensor | None = None,
) -> torch.Tensor:
    """``hidden_states`` ``[B, S, C]``, ``weight`` ``[C, K]`` (``weight[:, K - 1 - lag]`` multiplies ``x[t - lag]``),
    optional ``bias`` ``[C]``, ``padding_mask`` ``[B, S]``, ``limits`` ``[B * S]`` int32 packed positions. Returns
    ``(causal_conv1d(mask(x), weight, bias) + x) / sqrt(K + 1)`` at the input dtype. CUDA only."""
    batch, seq, channels = hidden_states.shape
    w_channels, kernel_size = weight.shape
    if w_channels != channels or kernel_size <= 0:
        raise ValueError(f"Short convolution weight shape {tuple(weight.shape)} does not match channels={channels}.")
    if bias is not None and bias.shape != (channels,):
        raise ValueError(f"Short convolution bias shape {tuple(bias.shape)} does not match channels={channels}.")
    if padding_mask is not None:
        padding_mask = padding_mask.expand(batch, seq)
    if limits is not None:
        if limits.numel() != batch * seq:
            raise ValueError("Packed convolution needs one position per input token.")
        limits = limits.contiguous()
    return _ShortConvolution.apply(hidden_states, padding_mask, limits, weight, bias, kernel_size)


def warm_short_convolution_kernels(
    signatures: set[tuple[int, int]], *, dtypes: tuple[torch.dtype, ...], device: torch.device
) -> None:
    """Compile forward and backward binaries for each ``(channels, kernel_size)`` signature at load."""
    if device.type != "cuda":
        return
    for channels, kernel_size in sorted(signatures):
        for x_dtype in dtypes:
            for w_dtype in dtypes:
                for has_mask in (False, True):
                    for has_limits in (False, True):
                        hidden = torch.zeros((1, 2, channels), device=device, dtype=x_dtype, requires_grad=True)
                        weight = torch.zeros((channels, kernel_size), device=device, dtype=w_dtype, requires_grad=True)
                        mask = torch.ones((1, 2), device=device, dtype=torch.long) if has_mask else None
                        limits = torch.zeros(2, device=device, dtype=torch.int32) if has_limits else None
                        for train_w in (False, True):
                            weight.requires_grad_(train_w)
                            out = short_convolution(hidden, weight, None, padding_mask=mask, limits=limits)
                            torch.autograd.grad(out.float().sum(), (hidden, weight) if train_w else (hidden,))
