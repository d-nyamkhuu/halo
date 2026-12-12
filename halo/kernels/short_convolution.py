"""Fused Triton kernel for Inkling 2's static short causal convolution.

Computes ``(causal_conv1d(mask(x), weight, bias) + x) / sqrt(K + 1)`` directly in ``[B, S, C]`` layout in fp32
without transposing, casting copies, or computing weight gradients when ``weight`` is frozen."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.hardware import device_capability

_LEGACY_CONFIG = (64, 128, 4)
# Per-(major, minor) (BLOCK_T, BLOCK_C, num_warps): 16 elems/thread avoids >255-reg local spills in backward.
_CONV_CONFIG_BY_CAP: dict[tuple[int, int], tuple[int, int, int]] = {
    (9, 0): (32, 128, 8),
    (10, 0): (32, 128, 8),
    (10, 3): (32, 128, 8),
    (12, 0): (32, 64, 4),
    (12, 1): (32, 64, 4),
}
_CONV_PORTABLE_CONFIG = (32, 64, 4)


def _launch(rows: int, channels: int, device: torch.device | None = None) -> tuple[tuple[int, int], dict[str, int]]:
    if not env_flag("HALO_INKLING2_SHORT_CONV_OPT", default=True):
        block_t, max_c, num_warps = _LEGACY_CONFIG
    elif device is not None and device.type == "cuda":
        block_t, max_c, num_warps = _CONV_CONFIG_BY_CAP.get(device_capability(device.index), _CONV_PORTABLE_CONFIG)
    else:
        block_t, max_c, num_warps = _CONV_PORTABLE_CONFIG
    block_c = min(max_c, max(16, triton.next_power_of_2(channels)))
    return (triton.cdiv(rows, block_t), triton.cdiv(channels, block_c)), {
        "BLOCK_T": block_t,
        "BLOCK_C": block_c,
        "num_warps": min(num_warps, 4) if block_c <= 32 else num_warps,
    }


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
    res_add_ptr,
    out_ptr,
    n_rows,
    S,
    C,
    inv_scale,
    K: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_LIMITS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_RESIDUAL_ADD: tl.constexpr,
    ROUND_CONV_TO_X: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.max_contiguous(tl.arange(0, BLOCK_C), BLOCK_C)
    row_mask = rows < n_rows
    col_mask = cols < C
    t = rows % S
    m2 = row_mask[:, None] & col_mask[None, :]
    if HAS_LIMITS:
        limit = tl.load(limit_ptr + rows, mask=row_mask, other=0)
    x0 = tl.load(x_ptr + rows[:, None] * C + cols[None, :], mask=m2, other=0.0).to(tl.float32)
    acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for lag in tl.static_range(K):
        inside = row_mask & (t >= lag)
        if HAS_LIMITS:
            inside = inside & (limit >= lag)
        if lag == 0:
            tap = tl.where(inside[:, None], x0, 0.0)
            if HAS_MASK:
                keep = tl.load(mask_ptr + rows, mask=inside, other=0.0)
                tap = tap * keep[:, None]
        else:
            tap = _context(x_ptr, mask_ptr, rows - lag, cols, inside, col_mask, C, HAS_MASK)
        w = tl.load(weight_ptr + cols * K + (K - 1 - lag), mask=col_mask, other=0.0).to(tl.float32)
        acc += tap * w[None, :]
    if HAS_BIAS:
        b = tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        acc += b[None, :]
    conv_out = (acc + x0) * inv_scale
    if ROUND_CONV_TO_X:
        conv_out = conv_out.to(x_ptr.dtype.element_ty).to(tl.float32)
    if HAS_RESIDUAL_ADD:
        res_add = tl.load(res_add_ptr + rows[:, None] * C + cols[None, :], mask=m2, other=0.0).to(tl.float32)
        conv_out = conv_out + res_add
    tl.store(out_ptr + rows[:, None] * C + cols[None, :], conv_out, mask=m2)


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
    dres_add_ptr,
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
    WRITE_RES_ADD: tl.constexpr,
    ROUND_GRAD_TO_X: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    block = tl.program_id(0).to(tl.int64)
    rows = block * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.max_contiguous(tl.arange(0, BLOCK_C), BLOCK_C)
    row_mask = rows < n_rows
    col_mask = cols < C
    t = rows % S
    m2 = row_mask[:, None] & col_mask[None, :]
    grad_raw = tl.load(grad_ptr + rows[:, None] * C + cols[None, :], mask=m2, other=0.0).to(tl.float32)
    if WRITE_RES_ADD:
        tl.store(dres_add_ptr + rows[:, None] * C + cols[None, :], grad_raw, mask=m2)
    grad_conv = grad_raw.to(x_ptr.dtype.element_ty).to(tl.float32) if ROUND_GRAD_TO_X else grad_raw
    grad = grad_conv * inv_scale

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
            if lag == 0:
                reaches = _reach(limit_ptr, rows, t, row_mask, 0, HAS_LIMITS)
                ahead_grad = tl.where(reaches[:, None], grad, 0.0)
            else:
                ahead = rows + lag
                ahead_row = row_mask & (ahead < n_rows) & (t + lag < S)
                reaches = _reach(limit_ptr, ahead, t + lag, ahead_row, lag, HAS_LIMITS)
                ahead_raw = tl.load(
                    grad_ptr + ahead[:, None] * C + cols[None, :],
                    mask=reaches[:, None] & col_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                if ROUND_GRAD_TO_X:
                    ahead_raw = ahead_raw.to(x_ptr.dtype.element_ty).to(tl.float32)
                ahead_grad = ahead_raw * inv_scale
            w = tl.load(weight_ptr + cols * K + (K - 1 - lag), mask=col_mask, other=0.0).to(tl.float32)
            dcontext += ahead_grad * w[None, :]
        if HAS_MASK:
            keep = tl.load(mask_ptr + rows, mask=row_mask, other=0.0)
            dcontext = dcontext * keep[:, None]
        tl.store(dx_ptr + rows[:, None] * C + cols[None, :], grad + dcontext, mask=m2)


class _ShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, padding_mask, limits, weight, bias, kernel_size, residual_add, out_dtype):
        batch, seq, channels = hidden_states.shape
        x = hidden_states.contiguous()
        w = weight.contiguous()
        b = None if bias is None else bias.contiguous()
        res_add = None if residual_add is None else residual_add.contiguous()
        mask = None if padding_mask is None else padding_mask.to(torch.float32).contiguous()
        rows = batch * seq
        target_dtype = x.dtype if out_dtype is None else out_dtype
        out = torch.empty(x.shape, device=x.device, dtype=target_dtype)
        inv_scale = 1.0 / math.sqrt(kernel_size + 1)
        grid, tiles = _launch(rows, channels, x.device)
        args = (rows, seq, channels, inv_scale)
        flags = {"K": kernel_size, "HAS_MASK": mask is not None, "HAS_LIMITS": limits is not None}
        round_conv_to_x = res_add is not None or target_dtype != x.dtype
        if rows > 0:
            _short_conv_fwd_kernel[grid](
                x,
                mask,
                limits,
                w,
                b,
                res_add if res_add is not None else x,
                out,
                *args,
                **flags,
                HAS_BIAS=b is not None,
                HAS_RESIDUAL_ADD=res_add is not None,
                ROUND_CONV_TO_X=round_conv_to_x,
                **tiles,
            )
        # When weight is frozen (e.g. LoRA), backward dx depends only on grad_out and weight, so x is not saved.
        ctx.save_for_backward(x if ctx.needs_input_grad[3] else None, mask, limits, w)
        ctx.args, ctx.flags, ctx.grid, ctx.tiles = args, flags, grid, tiles
        ctx.x_shape, ctx.x_dtype = x.shape, x.dtype
        ctx.w_dtype = weight.dtype
        ctx.b_dtype = None if bias is None else bias.dtype
        ctx.has_bias = bias is not None
        ctx.has_res_add = res_add is not None
        ctx.res_add_dtype = None if res_add is None else res_add.dtype
        ctx.round_conv_to_x = round_conv_to_x
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, mask, limits, w = ctx.saved_tensors
        need_x = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[3]
        need_b = ctx.needs_input_grad[4] and ctx.has_bias
        need_res = ctx.has_res_add and ctx.needs_input_grad[6]
        if not (need_x or need_w or need_b or need_res):
            return None, None, None, None, None, None, None, None
        rows = ctx.args[0]
        channels = ctx.args[2]
        kernel_size = ctx.flags["K"]
        go = grad_out.contiguous()
        dx = torch.empty(ctx.x_shape, device=go.device, dtype=ctx.x_dtype) if need_x else None
        write_res = need_res and go.dtype != ctx.res_add_dtype
        dres = (
            torch.empty(ctx.x_shape, device=go.device, dtype=ctx.res_add_dtype)
            if write_res
            else (go if need_res else None)
        )
        dw_blocks = (
            torch.empty((ctx.grid[0], channels, kernel_size), device=go.device, dtype=torch.float32)
            if need_w and rows > 0
            else None
        )
        db_blocks = (
            torch.empty((ctx.grid[0], channels), device=go.device, dtype=torch.float32)
            if need_b and rows > 0
            else None
        )
        if rows > 0 and (need_x or need_w or need_b or write_res):
            x_typed = x if need_w else (dx if need_x else go.new_empty(0, dtype=ctx.x_dtype))
            _short_conv_bwd_kernel[ctx.grid](
                x_typed,
                mask,
                limits,
                w,
                go,
                dx if need_x else go,
                dw_blocks if need_w else w,
                db_blocks if need_b else w,
                dres if write_res else go,
                *ctx.args,
                **ctx.flags,
                WRITE_X=need_x,
                WRITE_W=need_w,
                WRITE_B=need_b,
                WRITE_RES_ADD=write_res,
                ROUND_GRAD_TO_X=ctx.round_conv_to_x and go.dtype != ctx.x_dtype,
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
            else (torch.zeros((channels,), device=go.device, dtype=ctx.b_dtype) if need_b else None)
        )
        return dx, None, None, dw, db, None, dres, None


def short_convolution(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    padding_mask: torch.Tensor | None = None,
    limits: torch.Tensor | None = None,
    residual_add: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """``hidden_states`` ``[B, S, C]``, ``weight`` ``[C, K]`` (``weight[:, K - 1 - lag]`` multiplies ``x[t - lag]``),
    optional ``bias`` ``[C]``, ``padding_mask`` ``[B, S]``, ``limits`` ``[B * S]`` int32 packed positions. Returns
    ``(causal_conv1d(mask(x), weight, bias) + x) / sqrt(K + 1)`` (plus optional ``residual_add``, cast to ``out_dtype``
    with conv rounding matching the unfused path). CUDA only."""
    batch, seq, channels = hidden_states.shape
    w_channels, kernel_size = weight.shape
    if w_channels != channels or kernel_size <= 0:
        raise ValueError(f"Short convolution weight shape {tuple(weight.shape)} does not match channels={channels}.")
    if bias is not None and bias.shape != (channels,):
        raise ValueError(f"Short convolution bias shape {tuple(bias.shape)} does not match channels={channels}.")
    if residual_add is not None and residual_add.shape != hidden_states.shape:
        raise ValueError(
            f"Short convolution residual_add shape {tuple(residual_add.shape)} does not match input {tuple(hidden_states.shape)}."
        )
    if padding_mask is not None:
        padding_mask = padding_mask.expand(batch, seq)
    if limits is not None:
        if limits.numel() != batch * seq:
            raise ValueError("Packed convolution needs one position per input token.")
        limits = limits.contiguous()
    return _ShortConvolution.apply(
        hidden_states, padding_mask, limits, weight, bias, kernel_size, residual_add, out_dtype
    )


def warm_short_convolution_kernels(
    signatures: set[tuple[int, int]],
    *,
    dtypes: tuple[torch.dtype, ...],
    device: torch.device,
    residual_sigs: set[tuple[int, int]] | None = None,
    residual_weight_dtypes: tuple[torch.dtype, ...] | None = None,
) -> None:
    """Compile forward and backward binaries for each ``(channels, kernel_size)`` signature at load."""
    if device.type != "cuda":
        return
    res_set = residual_sigs or set()
    res_w_dtypes = residual_weight_dtypes or dtypes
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
        if (channels, kernel_size) in res_set:
            # Post-attn / post-mlp residual-fused variants: (x=run_dtype, res=run_dtype|None -> fp32) & (x=run_dtype, res=fp32 -> run_dtype).
            run_dtype = dtypes[0]
            for w_dtype in res_w_dtypes:
                for has_mask in (False, True):
                    for has_limits in (False, True):
                        hidden = torch.zeros((1, 2, channels), device=device, dtype=run_dtype, requires_grad=True)
                        weight = torch.zeros(
                            (channels, kernel_size), device=device, dtype=w_dtype, requires_grad=False
                        )
                        mask = torch.ones((1, 2), device=device, dtype=torch.long) if has_mask else None
                        limits = torch.zeros(2, device=device, dtype=torch.int32) if has_limits else None
                        for res_dtype, target_dtype in (
                            (None, torch.float32),
                            (run_dtype, torch.float32),
                            (torch.float32, run_dtype),
                        ):
                            res = (
                                torch.zeros((1, 2, channels), device=device, dtype=res_dtype, requires_grad=True)
                                if res_dtype is not None
                                else None
                            )
                            for train_w in (False, True):
                                weight.requires_grad_(train_w)
                                out = short_convolution(
                                    hidden,
                                    weight,
                                    None,
                                    padding_mask=mask,
                                    limits=limits,
                                    residual_add=res,
                                    out_dtype=target_dtype,
                                )
                                inputs = [hidden]
                                if res is not None:
                                    inputs.append(res)
                                if train_w:
                                    inputs.append(weight)
                                torch.autograd.grad(out.float().sum(), tuple(inputs))
