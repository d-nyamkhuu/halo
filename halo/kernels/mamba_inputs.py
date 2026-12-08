"""Prepare Nemotron Mamba time steps from the strided tail of the input projection."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.mamba2_chunk_scan import (
    _direct_ready,
    _launch_triton,
    _mamba_kernel_config,
    mamba_fast_host_enabled,
    mamba_fast_kernels_enabled,
)

_CONV_FWD_BLOCK_T = 64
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


@triton.jit(
    do_not_specialize=["length", "stride_b", "stride_t", "t_blocks", "lo", "hi"],
    do_not_specialize_on_alignment=["dt"],
)
def _conv_step_fwd_tiled_kernel(
    raw, weight, bias, dt, dt_bias, starts, valid, convolved, steps, length, stride_b, stride_t, t_blocks, lo, hi,
    CHANNELS: tl.constexpr, HEADS: tl.constexpr, BIASED: tl.constexpr, PACKED: tl.constexpr, MASKED: tl.constexpr,
    EXACT_CH: tl.constexpr, STRIDE_ALIGN8: tl.constexpr, BLOCK_T: tl.constexpr, TILE: tl.constexpr,
    HEAD_TILE: tl.constexpr,
):  # fmt: skip
    pid0 = tl.program_id(0).to(tl.int64)
    b = pid0 // t_blocks
    t0 = (pid0 % t_blocks) * BLOCK_T
    tile = tl.program_id(1)
    if tile == tl.cdiv(CHANNELS, TILE):
        h = tl.arange(0, HEAD_TILE)
        h_mask = h < HEADS
        b_dt = tl.load(dt_bias + h, h_mask, 0)
        dt_b = dt + b * stride_b
        st_b = steps + b * length * HEADS
        for step in range(0, BLOCK_T):
            t = t0 + step
            if t < length:
                t_val = tl.load(dt_b + t * stride_t + h, h_mask, 0)
                tl.store(st_b + t * HEADS + h, _activate_step(t_val, b_dt, lo, hi), h_mask)
        return

    ch = tl.max_contiguous(tl.multiple_of(tile * TILE + tl.arange(0, TILE), TILE), TILE)
    ch_mask = ch < CHANNELS
    if EXACT_CH:
        w0 = tl.load(weight + ch * 4 + 0).to(tl.float32)
        w1 = tl.load(weight + ch * 4 + 1).to(tl.float32)
        w2 = tl.load(weight + ch * 4 + 2).to(tl.float32)
        w3 = tl.load(weight + ch * 4 + 3).to(tl.float32)
        b_ch = tl.load(bias + ch).to(tl.float32) if BIASED else tl.zeros((TILE,), dtype=tl.float32)
    else:
        w0 = tl.load(weight + ch * 4 + 0, ch_mask, 0.0).to(tl.float32)
        w1 = tl.load(weight + ch * 4 + 1, ch_mask, 0.0).to(tl.float32)
        w2 = tl.load(weight + ch * 4 + 2, ch_mask, 0.0).to(tl.float32)
        w3 = tl.load(weight + ch * 4 + 3, ch_mask, 0.0).to(tl.float32)
        b_ch = tl.load(bias + ch, ch_mask, 0.0).to(tl.float32) if BIASED else tl.zeros((TILE,), dtype=tl.float32)

    st_eff = (stride_t // 8) * 8 if STRIDE_ALIGN8 else stride_t
    sb_eff = (stride_b // 8) * 8 if STRIDE_ALIGN8 else stride_b
    raw_b = raw + b * sb_eff
    out_b = convolved + b * length * CHANNELS
    row_b = b * length

    t_m3, t_m2, t_m1 = t0 - 3, t0 - 2, t0 - 1
    x_m3 = tl.load(raw_b + tl.maximum(t_m3, 0) * st_eff + ch, (t_m3 >= 0) & (t_m3 < length) & ch_mask, 0.0).to(
        tl.float32
    )
    x_m2 = tl.load(raw_b + tl.maximum(t_m2, 0) * st_eff + ch, (t_m2 >= 0) & (t_m2 < length) & ch_mask, 0.0).to(
        tl.float32
    )
    x_m1 = tl.load(raw_b + tl.maximum(t_m1, 0) * st_eff + ch, (t_m1 >= 0) & (t_m1 < length) & ch_mask, 0.0).to(
        tl.float32
    )

    full_block = (t0 + BLOCK_T) <= length
    if PACKED:
        s_first = tl.load(starts + row_b + tl.minimum(t0, length - 1))
        s_last = tl.load(starts + row_b + tl.minimum(t0 + BLOCK_T - 1, length - 1))
        interior = full_block & (s_first == s_last) & (t0 >= s_first + 3)
    else:
        interior = full_block & (t0 >= 3)

    if interior:
        raw_p = raw_b + t0 * st_eff + ch
        out_p = out_b + t0 * CHANNELS + ch
        for step in range(0, BLOCK_T):
            x_0 = (tl.load(raw_p) if EXACT_CH else tl.load(raw_p, ch_mask, 0.0)).to(tl.float32)
            acc = tl.fma(x_m3, w0, b_ch)
            acc = tl.fma(x_m2, w1, acc)
            acc = tl.fma(x_m1, w2, acc)
            acc = tl.fma(x_0, w3, acc)
            y = (acc * tl.sigmoid(acc)).to(raw.dtype.element_ty)
            if MASKED:
                y = (y.to(tl.float32) * tl.load(valid + row_b + t0 + step)).to(raw.dtype.element_ty)
            if EXACT_CH:
                tl.store(out_p, y)
            else:
                tl.store(out_p, y, ch_mask)
            raw_p += st_eff
            out_p += CHANNELS
            x_m3 = x_m2
            x_m2 = x_m1
            x_m1 = x_0
    else:
        for step in range(0, BLOCK_T):
            t = t0 + step
            in_len = t < length
            t_safe = tl.where(in_len, t, 0)
            x_0 = tl.load(raw_b + t_safe * st_eff + ch, in_len & ch_mask, 0.0).to(tl.float32)
            start_t = tl.load(starts + row_b + t_safe, mask=in_len, other=0) if PACKED else 0
            x0_eff = tl.where(t >= start_t + 3, x_m3, 0.0)
            x1_eff = tl.where(t >= start_t + 2, x_m2, 0.0)
            x2_eff = tl.where(t >= start_t + 1, x_m1, 0.0)
            acc = tl.fma(x0_eff, w0, b_ch)
            acc = tl.fma(x1_eff, w1, acc)
            acc = tl.fma(x2_eff, w2, acc)
            acc = tl.fma(x_0, w3, acc)
            y = (acc * tl.sigmoid(acc)).to(raw.dtype.element_ty)
            if MASKED:
                y = (y.to(tl.float32) * tl.load(valid + row_b + t_safe, mask=in_len, other=0)).to(raw.dtype.element_ty)
            tl.store(out_b + t_safe * CHANNELS + ch, y, in_len & ch_mask)
            x_m3 = x_m2
            x_m2 = x_m1
            x_m1 = x_0


@triton.jit(do_not_specialize=["length", "stride_b", "stride_t", "t_blocks"])
def _conv_step_bwd_fast_kernel(
    raw, dy, weight, bias, starts, valid, draw, dw_part, dbias_part, length, stride_b, stride_t, t_blocks,
    CHANNELS: tl.constexpr, BIASED: tl.constexpr, PACKED: tl.constexpr, MASKED: tl.constexpr,
    EXACT_CH: tl.constexpr, STRIDE_ALIGN8: tl.constexpr, BLOCK_T: tl.constexpr, TILE: tl.constexpr,
):  # fmt: skip
    pid0 = tl.program_id(0).to(tl.int64)
    b = pid0 // t_blocks
    t0 = (pid0 % t_blocks) * BLOCK_T
    ch = tl.max_contiguous(tl.multiple_of(tl.program_id(1) * TILE + tl.arange(0, TILE), TILE), TILE)
    ch_mask = ch < CHANNELS

    if EXACT_CH:
        w0 = tl.load(weight + ch * 4 + 0).to(tl.float32)
        w1 = tl.load(weight + ch * 4 + 1).to(tl.float32)
        w2 = tl.load(weight + ch * 4 + 2).to(tl.float32)
        w3 = tl.load(weight + ch * 4 + 3).to(tl.float32)
        b_ch = tl.load(bias + ch).to(tl.float32) if BIASED else tl.zeros((TILE,), dtype=tl.float32)
    else:
        w0 = tl.load(weight + ch * 4 + 0, ch_mask, 0.0).to(tl.float32)
        w1 = tl.load(weight + ch * 4 + 1, ch_mask, 0.0).to(tl.float32)
        w2 = tl.load(weight + ch * 4 + 2, ch_mask, 0.0).to(tl.float32)
        w3 = tl.load(weight + ch * 4 + 3, ch_mask, 0.0).to(tl.float32)
        b_ch = tl.load(bias + ch, ch_mask, 0.0).to(tl.float32) if BIASED else tl.zeros((TILE,), dtype=tl.float32)

    st_eff = (stride_t // 8) * 8 if STRIDE_ALIGN8 else stride_t
    sb_eff = (stride_b // 8) * 8 if STRIDE_ALIGN8 else stride_b
    raw_b = raw + b * sb_eff
    dy_b = dy + b * length * CHANNELS
    draw_b = draw + b * length * CHANNELS
    row_b = b * length

    t_m3, t_m2, t_m1 = t0 - 3, t0 - 2, t0 - 1
    x_m3 = tl.load(raw_b + tl.maximum(t_m3, 0) * st_eff + ch, (t_m3 >= 0) & (t_m3 < length) & ch_mask, 0.0).to(
        tl.float32
    )
    x_m2 = tl.load(raw_b + tl.maximum(t_m2, 0) * st_eff + ch, (t_m2 >= 0) & (t_m2 < length) & ch_mask, 0.0).to(
        tl.float32
    )
    x_m1 = tl.load(raw_b + tl.maximum(t_m1, 0) * st_eff + ch, (t_m1 >= 0) & (t_m1 < length) & ch_mask, 0.0).to(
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

    full_block = (t0 + BLOCK_T + 3) <= length
    if PACKED:
        s_first = tl.load(starts + row_b + tl.minimum(t0, length - 1))
        s_last = tl.load(starts + row_b + tl.minimum(t0 + BLOCK_T + 2, length - 1))
        interior = full_block & (s_first == s_last) & (t0 >= s_first + 3)
    else:
        interior = full_block & (t0 >= 3)

    if interior:
        raw_p = raw_b + t0 * st_eff + ch
        dy_p = dy_b + t0 * CHANNELS + ch
        draw_p = draw_b + t0 * CHANNELS + ch
        # Prologue: 3 steps to prime acc_d0..2 before first draw emit.
        for step in tl.static_range(3):
            x_0 = (tl.load(raw_p) if EXACT_CH else tl.load(raw_p, ch_mask, 0.0)).to(tl.float32)
            pre = tl.fma(x_m3, w0, b_ch)
            pre = tl.fma(x_m2, w1, pre)
            pre = tl.fma(x_m1, w2, pre)
            pre = tl.fma(x_0, w3, pre)
            dy_raw = tl.load(dy_p) if EXACT_CH else tl.load(dy_p, ch_mask, 0.0)
            if MASKED:
                v = tl.load(valid + row_b + t0 + step).to(tl.float32)
                dy_f = (dy_raw.to(tl.float32) * v).to(raw.dtype.element_ty).to(tl.float32)
            else:
                dy_f = dy_raw.to(tl.float32)
            sig = tl.sigmoid(pre)
            ds = dy_f * sig * (1.0 + pre * (1.0 - sig))
            dbias += ds
            dw0 = tl.fma(ds, x_m3, dw0)
            dw1 = tl.fma(ds, x_m2, dw1)
            dw2 = tl.fma(ds, x_m1, dw2)
            dw3 = tl.fma(ds, x_0, dw3)
            acc_d0 = tl.fma(ds, w1, acc_d1)
            acc_d1 = tl.fma(ds, w2, acc_d2)
            acc_d2 = ds * w3
            raw_p += st_eff
            dy_p += CHANNELS
            x_m3 = x_m2
            x_m2 = x_m1
            x_m1 = x_0
        # Main branch-free loop: steps 3 .. BLOCK_T - 1.
        for step in range(3, BLOCK_T):
            x_0 = (tl.load(raw_p) if EXACT_CH else tl.load(raw_p, ch_mask, 0.0)).to(tl.float32)
            pre = tl.fma(x_m3, w0, b_ch)
            pre = tl.fma(x_m2, w1, pre)
            pre = tl.fma(x_m1, w2, pre)
            pre = tl.fma(x_0, w3, pre)
            dy_raw = tl.load(dy_p) if EXACT_CH else tl.load(dy_p, ch_mask, 0.0)
            if MASKED:
                v = tl.load(valid + row_b + t0 + step).to(tl.float32)
                dy_f = (dy_raw.to(tl.float32) * v).to(raw.dtype.element_ty).to(tl.float32)
            else:
                dy_f = dy_raw.to(tl.float32)
            sig = tl.sigmoid(pre)
            ds = dy_f * sig * (1.0 + pre * (1.0 - sig))
            dbias += ds
            dw0 = tl.fma(ds, x_m3, dw0)
            dw1 = tl.fma(ds, x_m2, dw1)
            dw2 = tl.fma(ds, x_m1, dw2)
            dw3 = tl.fma(ds, x_0, dw3)
            emit = tl.fma(ds, w0, acc_d0).to(draw.dtype.element_ty)
            if EXACT_CH:
                tl.store(draw_p, emit)
            else:
                tl.store(draw_p, emit, ch_mask)
            acc_d0 = tl.fma(ds, w1, acc_d1)
            acc_d1 = tl.fma(ds, w2, acc_d2)
            acc_d2 = ds * w3
            raw_p += st_eff
            dy_p += CHANNELS
            draw_p += CHANNELS
            x_m3 = x_m2
            x_m2 = x_m1
            x_m1 = x_0
        # Epilogue: 3 halo steps to flush the last 3 draw rows.
        for step in tl.static_range(3):
            x_0 = (tl.load(raw_p) if EXACT_CH else tl.load(raw_p, ch_mask, 0.0)).to(tl.float32)
            pre = tl.fma(x_m3, w0, b_ch)
            pre = tl.fma(x_m2, w1, pre)
            pre = tl.fma(x_m1, w2, pre)
            pre = tl.fma(x_0, w3, pre)
            dy_raw = tl.load(dy_p) if EXACT_CH else tl.load(dy_p, ch_mask, 0.0)
            if MASKED:
                v = tl.load(valid + row_b + t0 + BLOCK_T + step).to(tl.float32)
                dy_f = (dy_raw.to(tl.float32) * v).to(raw.dtype.element_ty).to(tl.float32)
            else:
                dy_f = dy_raw.to(tl.float32)
            sig = tl.sigmoid(pre)
            ds = dy_f * sig * (1.0 + pre * (1.0 - sig))
            emit = tl.fma(ds, w0, acc_d0).to(draw.dtype.element_ty)
            if EXACT_CH:
                tl.store(draw_p, emit)
            else:
                tl.store(draw_p, emit, ch_mask)
            acc_d0 = tl.fma(ds, w1, acc_d1)
            acc_d1 = tl.fma(ds, w2, acc_d2)
            acc_d2 = ds * w3
            raw_p += st_eff
            dy_p += CHANNELS
            draw_p += CHANNELS
            x_m3 = x_m2
            x_m2 = x_m1
            x_m1 = x_0
    else:
        for step in range(0, BLOCK_T + 3):
            t = t0 + step
            in_len = t < length
            t_safe = tl.where(in_len, t, 0)
            x_0 = tl.load(raw_b + t_safe * st_eff + ch, in_len & ch_mask, 0.0).to(tl.float32)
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
    if EXACT_CH:
        tl.store(dw_base + 0, dw0)
        tl.store(dw_base + 1, dw1)
        tl.store(dw_base + 2, dw2)
        tl.store(dw_base + 3, dw3)
        if BIASED:
            tl.store(dbias_part + pid0 * CHANNELS + ch, dbias)
    else:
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
        fast_kernels = mamba_fast_kernels_enabled()
        if fast_kernels and dt.stride(0) == raw.stride(0) and dt.stride(1) == raw.stride(1):
            dev_idx = (
                (torch.cuda.current_device() if raw.device.index is None else raw.device.index) if raw.is_cuda else -1
            )
            conv_fwd_tile, _, conv_warps, _, _, _ = _mamba_kernel_config(dev_idx)
            t_blocks = triton.cdiv(length, _CONV_FWD_BLOCK_T)
            exact_ch = (channels % conv_fwd_tile) == 0
            stride_align8 = (raw.data_ptr() & 15 == 0) and (raw.stride(0) & 7 == 0) and (raw.stride(1) & 7 == 0)
            ptrs = (
                raw.data_ptr(), weight.data_ptr(), dt_bias.data_ptr(), 0 if bias is None else bias.data_ptr(),
                0 if starts is None else starts.data_ptr(), 0 if valid is None else valid.data_ptr(),
            )  # fmt: skip
            dev, stream = _direct_ready(fast_host, raw, ptrs, (length, raw.stride(0), raw.stride(1), t_blocks))
            ce = (
                channels, heads, bias is not None, starts is not None, valid is not None,
                exact_ch, stride_align8, _CONV_FWD_BLOCK_T, conv_fwd_tile, triton.next_power_of_2(heads),
            )  # fmt: skip
            key = (
                ("csft_in", dev, raw.dtype, weight.dtype, None if bias is None else bias.dtype, dt.dtype, dt_bias.dtype,
                 None if starts is None else starts.dtype, None if valid is None else valid.dtype, ce, conv_warps)
                if dev >= 0 else None
            )  # fmt: skip
            _launch_triton(
                _conv_step_fwd_tiled_kernel, (batch * t_blocks, triton.cdiv(channels, conv_fwd_tile) + 1, 1),
                stream, key, ce, raw, weight, bias, dt, dt_bias, starts, valid, convolved, steps,
                length, raw.stride(0), raw.stride(1), t_blocks, limits[0], limits[1], num_warps=conv_warps,
            )  # fmt: skip
        else:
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
        ctx.fast_kernels = fast_kernels
        return convolved, steps

    @staticmethod
    def backward(ctx, dy, dstep):
        raw, dt, weight, bias, dt_bias, starts, valid = ctx.saved_tensors
        batch, length, channels = raw.shape
        t_blocks = triton.cdiv(length, _CONV_BWD_BLOCK_T)
        total_blocks = batch * t_blocks
        dy_c = dy.contiguous()
        draw = torch.empty((batch, length, channels), device=raw.device, dtype=raw.dtype)
        dw_part = torch.empty((total_blocks, channels, 4), device=raw.device, dtype=torch.float32)
        dbias_part = (
            torch.empty((total_blocks, channels), device=raw.device, dtype=torch.float32)
            if bias is not None
            else dw_part
        )
        if ctx.fast_kernels:
            dev_idx = (
                (torch.cuda.current_device() if raw.device.index is None else raw.device.index) if raw.is_cuda else -1
            )
            _, conv_bwd_tile, conv_warps, _, _, _ = _mamba_kernel_config(dev_idx)
            exact_ch = (channels % conv_bwd_tile) == 0
            stride_align8 = (raw.data_ptr() & 15 == 0) and (raw.stride(0) & 7 == 0) and (raw.stride(1) & 7 == 0)
            ptrs = (
                raw.data_ptr(), dy_c.data_ptr(), weight.data_ptr(), 0 if bias is None else bias.data_ptr(),
                0 if starts is None else starts.data_ptr(), 0 if valid is None else valid.data_ptr(),
            )  # fmt: skip
            dev, stream = _direct_ready(ctx.fast_host, raw, ptrs, (length, raw.stride(0), raw.stride(1), t_blocks))
            ce = (
                channels, bias is not None, starts is not None, valid is not None,
                exact_ch, stride_align8, _CONV_BWD_BLOCK_T, conv_bwd_tile,
            )  # fmt: skip
            key = (
                ("csbf_in", dev, raw.dtype, dy_c.dtype, weight.dtype, None if bias is None else bias.dtype,
                 None if starts is None else starts.dtype, None if valid is None else valid.dtype, ce, conv_warps)
                if dev >= 0 else None
            )  # fmt: skip
            _launch_triton(
                _conv_step_bwd_fast_kernel, (total_blocks, triton.cdiv(channels, conv_bwd_tile), 1), stream, key, ce,
                raw, dy_c, weight, bias, starts, valid, draw, dw_part, dbias_part,
                length, raw.stride(0), raw.stride(1), t_blocks, num_warps=conv_warps,
            )  # fmt: skip
        else:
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
    gate, raw, dt = projected.contiguous().split((inner, channels, dt_bias.numel()), -1)
    convolved, steps = _ConvStep.apply(
        raw, dt, weight, bias, dt_bias.contiguous(), limits, starts, None if mask is None else mask.contiguous()
    )
    return gate, convolved, steps
