"""Prepare Nemotron Mamba time steps from the strided tail of the input projection."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.mamba2_chunk_scan import _direct_ready, _launch_triton, mamba_fast_host_enabled

_CONV_BWD_BLOCK_T = 64
_CONV_BWD_TILE = 128


@triton.jit
def _activate_step(t, bias, lo, hi):
    dtype = t.dtype
    raw = (t.to(tl.float32) + bias.to(dtype).to(tl.float32)).to(dtype).to(tl.float32)
    z = tl.exp(-tl.abs(raw))
    u = 1.0 + z
    log1p = tl.where(u == 1.0, z, tl.log(u) * (z / (u - 1.0)))
    step = tl.where(raw > 20.0, raw, tl.maximum(raw, 0.0) + log1p).to(dtype).to(tl.float32)
    return (
        tl.minimum(tl.maximum(step, lo, propagate_nan=tl.PropagateNan.ALL), hi, propagate_nan=tl.PropagateNan.ALL)
        .to(dtype)
        .to(tl.float32)
    )


@triton.jit(do_not_specialize=["stride", "lo", "hi"], do_not_specialize_on_alignment=["dt"])
def _step_kernel(dt, bias, output, stride, lo, hi, HEADS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, BLOCK)
    step = _activate_step(tl.load(dt + row * stride + h, h < HEADS, 0), tl.load(bias + h, h < HEADS, 0), lo, hi)
    tl.store(output + row * HEADS + h, step, h < HEADS)


def _step_gradients(dt, bias, limits, grad):
    raw = dt + bias.to(dt.dtype)
    positive = F.softplus(raw)
    lo, hi = limits
    dpositive = torch.where((positive >= lo) & (positive <= hi), grad.to(dt.dtype), 0)
    draw = torch.ops.aten.softplus_backward(dpositive, raw, 1, 20)
    return draw, draw.sum((0, 1)).to(bias.dtype)


class _MambaStep(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dt, bias, limits):
        heads = dt.shape[-1]
        rows = dt.reshape(-1, heads)
        result = torch.empty(dt.shape, dtype=torch.float32, device=dt.device)
        _step_kernel[(rows.shape[0],)](
            rows, bias.contiguous(), result, rows.stride(0), *limits, heads, triton.next_power_of_2(heads)
        )
        ctx.save_for_backward(dt, bias)
        ctx.limits = limits
        return result

    @staticmethod
    def backward(ctx, grad):
        dt, bias = ctx.saved_tensors
        return *_step_gradients(dt, bias, ctx.limits, grad), None


def mamba_time_step(dt, bias, limits):
    """Bias, activate and clamp each time step at the projection dtype, then widen it for the scan."""
    return _MambaStep.apply(dt if dt.stride(-1) == 1 else dt.contiguous(), bias, limits)


@triton.jit(do_not_specialize=["length", "stride", "lo", "hi"], do_not_specialize_on_alignment=["raw", "dt"])
def _conv_step_kernel(
    raw, weight, bias, dt, dt_bias, starts, valid, convolved, steps, length, stride, lo, hi,
    CHANNELS: tl.constexpr, HEADS: tl.constexpr, BIASED: tl.constexpr, PACKED: tl.constexpr, MASKED: tl.constexpr,
    TILE: tl.constexpr, HEAD_TILE: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    if tile == tl.cdiv(CHANNELS, TILE):
        h = tl.arange(0, HEAD_TILE)
        t = tl.load(dt + row * stride + h, h < HEADS, 0)
        b = tl.load(dt_bias + h, h < HEADS, 0)
        tl.store(steps + row * HEADS + h, _activate_step(t, b, lo, hi), h < HEADS)
    else:
        ch = tile * TILE + tl.arange(0, TILE)
        offset = row % length
        start = tl.load(starts + row) if PACKED else 0
        acc = tl.load(bias + ch, ch < CHANNELS, 0).to(tl.float32) if BIASED else tl.full((TILE,), 0, tl.float32)
        for tap in tl.static_range(4):
            lag = 3 - tap
            x = tl.load(raw + (row - lag) * stride + ch, (offset >= start + lag) & (ch < CHANNELS), 0)
            w = tl.load(weight + ch * 4 + tap, ch < CHANNELS, 0)
            acc = tl.fma(x.to(tl.float32), w.to(tl.float32), acc)
        y = (acc * tl.sigmoid(acc)).to(raw.dtype.element_ty)
        if MASKED:
            y = (y.to(tl.float32) * tl.load(valid + row)).to(raw.dtype.element_ty)
        tl.store(convolved + row * CHANNELS + ch, y, ch < CHANNELS)


@triton.jit(
    do_not_specialize=["length", "stride_b", "stride_t", "t_blocks"],
    do_not_specialize_on_alignment=["raw"],
)
def _conv_step_bwd_kernel(
    raw, dy, weight, bias, starts, valid, draw, dw_part, dbias_part, length, stride_b, stride_t, t_blocks,
    CHANNELS: tl.constexpr, BIASED: tl.constexpr, PACKED: tl.constexpr, MASKED: tl.constexpr,
    BLOCK_T: tl.constexpr, TILE: tl.constexpr,
):  # fmt: skip
    pid0 = tl.program_id(0).to(tl.int64)
    b = pid0 // t_blocks
    t_block = pid0 % t_blocks
    t0 = t_block * BLOCK_T
    ch = tl.program_id(1) * TILE + tl.arange(0, TILE)
    ch_mask = ch < CHANNELS

    w0 = tl.load(weight + ch * 4 + 0, ch_mask, 0.0).to(tl.float32)
    w1 = tl.load(weight + ch * 4 + 1, ch_mask, 0.0).to(tl.float32)
    w2 = tl.load(weight + ch * 4 + 2, ch_mask, 0.0).to(tl.float32)
    w3 = tl.load(weight + ch * 4 + 3, ch_mask, 0.0).to(tl.float32)
    b_ch = tl.load(bias + ch, ch_mask, 0.0).to(tl.float32) if BIASED else tl.zeros((TILE,), dtype=tl.float32)

    raw_b = raw + b * stride_b
    dy_b = dy + b * length * CHANNELS
    draw_b = draw + b * length * CHANNELS
    row_b = b * length

    t_m3 = t0 - 3
    t_m2 = t0 - 2
    t_m1 = t0 - 1
    x_m3 = tl.load(raw_b + tl.maximum(t_m3, 0) * stride_t + ch, (t_m3 >= 0) & (t_m3 < length) & ch_mask, 0.0).to(
        tl.float32
    )
    x_m2 = tl.load(raw_b + tl.maximum(t_m2, 0) * stride_t + ch, (t_m2 >= 0) & (t_m2 < length) & ch_mask, 0.0).to(
        tl.float32
    )
    x_m1 = tl.load(raw_b + tl.maximum(t_m1, 0) * stride_t + ch, (t_m1 >= 0) & (t_m1 < length) & ch_mask, 0.0).to(
        tl.float32
    )

    dw0 = tl.zeros((TILE,), dtype=tl.float32)
    dw1 = tl.zeros((TILE,), dtype=tl.float32)
    dw2 = tl.zeros((TILE,), dtype=tl.float32)
    dw3 = tl.zeros((TILE,), dtype=tl.float32)
    dbias = tl.zeros((TILE,), dtype=tl.float32)
    acc_d0 = tl.zeros((TILE,), dtype=tl.float32)
    acc_d1 = tl.zeros((TILE,), dtype=tl.float32)
    acc_d2 = tl.zeros((TILE,), dtype=tl.float32)

    for step in range(0, BLOCK_T + 3):
        t = t0 + step
        in_len = t < length
        t_safe = tl.where(in_len, t, 0)
        x_0 = tl.load(raw_b + t_safe * stride_t + ch, in_len & ch_mask, 0.0).to(tl.float32)
        start_t = tl.load(starts + row_b + t_safe, mask=in_len, other=0) if PACKED else 0
        x0_eff = tl.where(t >= start_t + 3, x_m3, 0.0)
        x1_eff = tl.where(t >= start_t + 2, x_m2, 0.0)
        x2_eff = tl.where(t >= start_t + 1, x_m1, 0.0)
        pre = tl.fma(x0_eff, w0, b_ch)
        pre = tl.fma(x1_eff, w1, pre)
        pre = tl.fma(x2_eff, w2, pre)
        pre = tl.fma(x_0, w3, pre)
        dy_raw = tl.load(dy_b + t_safe * CHANNELS + ch, in_len & ch_mask, 0.0)
        if MASKED:
            v = tl.load(valid + row_b + t_safe, mask=in_len, other=0).to(tl.float32)
            dy_f = (dy_raw.to(tl.float32) * v).to(raw.dtype.element_ty).to(tl.float32)
        else:
            dy_f = dy_raw.to(tl.float32)
        sig = tl.sigmoid(pre)
        ds = tl.where(in_len, dy_f * sig * (1.0 + pre * (1.0 - sig)), 0.0)
        if step < BLOCK_T:
            dbias += ds
            dw0 += ds * x0_eff
            dw1 += ds * x1_eff
            dw2 += ds * x2_eff
            dw3 += ds * x_0
        emit = acc_d0 + tl.where(t >= start_t + 3, ds * w0, 0.0)
        if step >= 3:
            t_out = t - 3
            tl.store(
                draw_b + tl.where(t_out < length, t_out, 0) * CHANNELS + ch,
                emit.to(draw.dtype.element_ty),
                (t_out < length) & ch_mask,
            )
        acc_d0 = acc_d1 + tl.where(t >= start_t + 2, ds * w1, 0.0)
        acc_d1 = acc_d2 + tl.where(t >= start_t + 1, ds * w2, 0.0)
        acc_d2 = ds * w3
        x_m3 = x_m2
        x_m2 = x_m1
        x_m1 = x_0

    dw_base = dw_part + (pid0 * CHANNELS + ch) * 4
    tl.store(dw_base + 0, dw0, ch_mask)
    tl.store(dw_base + 1, dw1, ch_mask)
    tl.store(dw_base + 2, dw2, ch_mask)
    tl.store(dw_base + 3, dw3, ch_mask)
    if BIASED:
        tl.store(dbias_part + pid0 * CHANNELS + ch, dbias, ch_mask)


class _ConvStep(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, dt, weight, bias, dt_bias, limits, starts, valid):
        batch, length, channels = raw.shape
        heads = dt.size(-1)
        # The two inputs are slices of the same contiguous projection.
        convolved = torch.empty(raw.shape, device=raw.device, dtype=raw.dtype)
        steps = torch.empty(dt.shape, device=dt.device, dtype=torch.float32)
        fast_host = mamba_fast_host_enabled()
        ptrs = (
            weight.data_ptr(), dt_bias.data_ptr(), 0 if bias is None else bias.data_ptr(),
            0 if starts is None else starts.data_ptr(), 0 if valid is None else valid.data_ptr(),
        )  # fmt: skip
        dev, stream = _direct_ready(fast_host, raw, ptrs, (length, raw.stride(1)))
        ce = (channels, heads, bias is not None, starts is not None, valid is not None, 128, triton.next_power_of_2(heads))  # fmt: skip
        key = (
            ("csf_in", dev, raw.dtype, weight.dtype, None if bias is None else bias.dtype, dt.dtype, dt_bias.dtype,
             None if starts is None else starts.dtype, None if valid is None else valid.dtype, ce)
            if dev >= 0 else None
        )  # fmt: skip
        _launch_triton(
            _conv_step_kernel, (batch * length, triton.cdiv(channels, 128) + 1, 1), stream, key, ce,
            raw, weight, bias, dt, dt_bias, starts, valid, convolved, steps, length, raw.stride(1), limits[0], limits[1],
        )  # fmt: skip
        ctx.save_for_backward(raw, dt, weight, bias, dt_bias, starts, valid)
        ctx.limits = limits
        ctx.fast_host = fast_host
        return convolved, steps

    @staticmethod
    def backward(ctx, dy, dstep):
        raw, dt, weight, bias, dt_bias, starts, valid = ctx.saved_tensors
        batch, length, channels = raw.shape
        t_blocks = triton.cdiv(length, _CONV_BWD_BLOCK_T)
        total_blocks = batch * t_blocks
        dy_c = dy if dy.is_contiguous() else dy.contiguous()
        draw = torch.empty((batch, length, channels), device=raw.device, dtype=raw.dtype)
        dw_part = torch.empty((total_blocks, channels, 4), device=raw.device, dtype=torch.float32)
        dbias_part = (
            torch.empty((total_blocks, channels), device=raw.device, dtype=torch.float32)
            if bias is not None
            else dw_part
        )
        ptrs = (
            dy_c.data_ptr(), weight.data_ptr(), 0 if bias is None else bias.data_ptr(),
            0 if starts is None else starts.data_ptr(), 0 if valid is None else valid.data_ptr(),
        )  # fmt: skip
        dev, stream = _direct_ready(ctx.fast_host, raw, ptrs, (length, raw.stride(0), raw.stride(1), t_blocks))
        ce = (channels, bias is not None, starts is not None, valid is not None, _CONV_BWD_BLOCK_T, _CONV_BWD_TILE)
        key = (
            ("csb_in", dev, raw.dtype, dy_c.dtype, weight.dtype, None if bias is None else bias.dtype,
             None if starts is None else starts.dtype, None if valid is None else valid.dtype, ce)
            if dev >= 0 else None
        )  # fmt: skip
        _launch_triton(
            _conv_step_bwd_kernel, (total_blocks, triton.cdiv(channels, _CONV_BWD_TILE), 1), stream, key, ce,
            raw, dy_c, weight, bias, starts, valid, draw, dw_part, dbias_part, length, raw.stride(0), raw.stride(1), t_blocks,
        )  # fmt: skip
        dw = dw_part.sum(0).to(weight.dtype) if ctx.needs_input_grad[2] else None
        dbias = dbias_part.sum(0).to(bias.dtype) if (bias is not None and ctx.needs_input_grad[3]) else None
        ddt, db = _step_gradients(dt, dt_bias, ctx.limits, dstep)
        return draw if ctx.needs_input_grad[0] else None, ddt, dw, dbias, db, None, None, None


def mamba_conv_scan_inputs(projected, inner, channels, weight, bias, dt_bias, limits, starts, mask):
    """Convolve each document and activate its time steps in one launch. The gate stays a projection view."""
    if not projected.is_contiguous():
        projected = projected.contiguous()
    gate, raw, dt = projected.split((inner, channels, dt_bias.numel()), -1)
    if not dt_bias.is_contiguous():
        dt_bias = dt_bias.contiguous()
    if mask is not None and not mask.is_contiguous():
        mask = mask.contiguous()
    convolved, steps = _ConvStep.apply(raw, dt, weight, bias, dt_bias, limits, starts, mask)
    return gate, convolved, steps
