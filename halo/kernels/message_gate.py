"""Fused Triton kernels for Inkling-2-Mini's loop message gates.

Fuses the dual unweighted RMSNorm + concat input prep and the ``(1 - tanh(forget)) * hidden + tanh(gain) * message``
epilogue without materializing or saving fp32 copies of ``hidden``, ``message``, or gate activations."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MIX_BLOCK_H = 1024
_DW_MAX_CTAS = 256

_NORM_NO_SPECIALIZE = ["stride_h_row", "stride_m_row", "stride_o_row", "num_rows"]
_NORM_BWD_NO_SPECIALIZE = ["stride_g_row", "stride_h_row", "stride_m_row", "num_rows"]
_MIX_NO_SPECIALIZE = ["stride_h_row", "stride_m_row", "stride_p_row", "num_rows"]
_RMS_CAST_NO_SPEC = ["stride_x_row", "stride_o_row", "num_rows"]
_RMS_CAST_BWD_NO_SPEC = ["stride_g_row", "stride_x_row", "num_rows"]
_MIX_RMS_NO_SPEC = ["stride_h_row", "stride_m_row", "stride_p_row", "stride_o_row", "num_rows"]
_MIX_RMS_BWD_NO_SPEC = ["stride_go_row", "stride_h_row", "stride_m_row", "stride_p_row", "num_rows"]


def _norm_block_h(hidden_size: int) -> int:
    return min(4096, max(64, triton.next_power_of_2(hidden_size)))


def _norm_num_warps(block_h: int) -> int:
    return 8 if block_h >= 2048 else 4


def _mix_rms_num_warps(block_h: int) -> int:
    # Keep <=8 elements/thread at BLOCK_H=4096 (e.g. hidden_size=2304) so the fused mix+RMSNorm live state fits in
    # registers without local-memory spilling across SM90/SM100/SM120.
    if block_h >= 4096:
        return 16
    return 8 if block_h >= 2048 else 4


def _flatten_rows(tensor: torch.Tensor, last_dim: int) -> torch.Tensor:
    """View ``tensor`` as ``[rows, last_dim]`` with unit last stride, zero-copy for uniform-row-stride views
    (such as ``messages.unbind(-2)`` at any batch size)."""
    rows = tensor.numel() // last_dim if last_dim else 0
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
    if tensor.is_contiguous():
        return tensor.view(rows, last_dim)
    if tensor.ndim == 2:
        return tensor
    if tensor.ndim == 3 and (tensor.shape[0] == 1 or tensor.stride(0) == tensor.shape[1] * tensor.stride(1)):
        return torch.as_strided(tensor, (rows, last_dim), (tensor.stride(1), 1))
    try:
        return tensor.view(rows, last_dim)
    except RuntimeError:
        return tensor.reshape(rows, last_dim)


@triton.jit
def _tanh(x):
    """Overflow-free ``tanh(x)`` using pure ``tl.*`` ops for CUDA and ``TRITON_INTERPRET=1``."""
    e2x = tl.exp(-2.0 * tl.abs(x))
    t = (1.0 - e2x) / (1.0 + e2x)
    return tl.where(x < 0.0, -t, t)


@triton.jit(do_not_specialize=_NORM_NO_SPECIALIZE)
def _dual_rms_norm_cat_fwd_kernel(
    hidden_ptr,
    message_ptr,
    out_ptr,
    rstd_ptr,
    stride_h_row,
    stride_m_row,
    stride_o_row,
    num_rows,
    hidden_size,
    eps,
    BLOCK_H: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    h_base = hidden_ptr + row * stride_h_row
    m_base = message_ptr + row * stride_m_row
    o_base = out_ptr + row * stride_o_row

    if SINGLE_TILE:
        cols = tl.arange(0, BLOCK_H)
        mask = cols < hidden_size
        h = tl.load(h_base + cols, mask=mask, other=0.0).to(tl.float32)
        rstd_h = tl.rsqrt(tl.sum(h * h, axis=0) / hidden_size + eps)
        tl.store(rstd_ptr + row * 2, rstd_h)
        tl.store(o_base + cols, h * rstd_h, mask=mask)

        m = tl.load(m_base + cols, mask=mask, other=0.0).to(tl.float32)
        rstd_m = tl.rsqrt(tl.sum(m * m, axis=0) / hidden_size + eps)
        tl.store(rstd_ptr + row * 2 + 1, rstd_m)
        tl.store(o_base + hidden_size + cols, m * rstd_m, mask=mask)
    else:
        sq_h = tl.full((), 0.0, dtype=tl.float32)
        for start in range(0, hidden_size, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            mask = cols < hidden_size
            h = tl.load(h_base + cols, mask=mask, other=0.0).to(tl.float32)
            sq_h += tl.sum(h * h, axis=0)
        rstd_h = tl.rsqrt(sq_h / hidden_size + eps)
        tl.store(rstd_ptr + row * 2, rstd_h)
        for start in range(0, hidden_size, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            mask = cols < hidden_size
            h = tl.load(h_base + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(o_base + cols, h * rstd_h, mask=mask)

        sq_m = tl.full((), 0.0, dtype=tl.float32)
        for start in range(0, hidden_size, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            mask = cols < hidden_size
            m = tl.load(m_base + cols, mask=mask, other=0.0).to(tl.float32)
            sq_m += tl.sum(m * m, axis=0)
        rstd_m = tl.rsqrt(sq_m / hidden_size + eps)
        tl.store(rstd_ptr + row * 2 + 1, rstd_m)
        for start in range(0, hidden_size, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            mask = cols < hidden_size
            m = tl.load(m_base + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(o_base + hidden_size + cols, m * rstd_m, mask=mask)


@triton.jit(do_not_specialize=_NORM_BWD_NO_SPECIALIZE)
def _dual_rms_norm_cat_bwd_kernel(
    grad_out_ptr,
    hidden_ptr,
    message_ptr,
    rstd_ptr,
    grad_hidden_ptr,
    grad_message_ptr,
    stride_g_row,
    stride_h_row,
    stride_m_row,
    num_rows,
    hidden_size,
    WRITE_H: tl.constexpr,
    WRITE_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    g_base = grad_out_ptr + row * stride_g_row
    inv_h = 1.0 / hidden_size

    if WRITE_H:
        h_base = hidden_ptr + row * stride_h_row
        rstd_h = tl.load(rstd_ptr + row * 2).to(tl.float32)
        if SINGLE_TILE:
            cols = tl.arange(0, BLOCK_H)
            mask = cols < hidden_size
            g = tl.load(g_base + cols, mask=mask, other=0.0).to(tl.float32)
            h = tl.load(h_base + cols, mask=mask, other=0.0).to(tl.float32)
            c = (rstd_h * rstd_h * inv_h) * tl.sum(g * h, axis=0)
            tl.store(grad_hidden_ptr + row * hidden_size + cols, rstd_h * (g - c * h), mask=mask)
        else:
            dot = tl.full((), 0.0, dtype=tl.float32)
            for start in range(0, hidden_size, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                mask = cols < hidden_size
                g = tl.load(g_base + cols, mask=mask, other=0.0).to(tl.float32)
                h = tl.load(h_base + cols, mask=mask, other=0.0).to(tl.float32)
                dot += tl.sum(g * h, axis=0)
            c = (rstd_h * rstd_h * inv_h) * dot
            for start in range(0, hidden_size, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                mask = cols < hidden_size
                g = tl.load(g_base + cols, mask=mask, other=0.0).to(tl.float32)
                h = tl.load(h_base + cols, mask=mask, other=0.0).to(tl.float32)
                tl.store(grad_hidden_ptr + row * hidden_size + cols, rstd_h * (g - c * h), mask=mask)

    if WRITE_M:
        m_base = message_ptr + row * stride_m_row
        rstd_m = tl.load(rstd_ptr + row * 2 + 1).to(tl.float32)
        if SINGLE_TILE:
            cols = tl.arange(0, BLOCK_H)
            mask = cols < hidden_size
            g = tl.load(g_base + hidden_size + cols, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(m_base + cols, mask=mask, other=0.0).to(tl.float32)
            c = (rstd_m * rstd_m * inv_h) * tl.sum(g * m, axis=0)
            tl.store(grad_message_ptr + row * hidden_size + cols, rstd_m * (g - c * m), mask=mask)
        else:
            dot = tl.full((), 0.0, dtype=tl.float32)
            for start in range(0, hidden_size, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                mask = cols < hidden_size
                g = tl.load(g_base + hidden_size + cols, mask=mask, other=0.0).to(tl.float32)
                m = tl.load(m_base + cols, mask=mask, other=0.0).to(tl.float32)
                dot += tl.sum(g * m, axis=0)
            c = (rstd_m * rstd_m * inv_h) * dot
            for start in range(0, hidden_size, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                mask = cols < hidden_size
                g = tl.load(g_base + hidden_size + cols, mask=mask, other=0.0).to(tl.float32)
                m = tl.load(m_base + cols, mask=mask, other=0.0).to(tl.float32)
                tl.store(grad_message_ptr + row * hidden_size + cols, rstd_m * (g - c * m), mask=mask)


@triton.jit(do_not_specialize=_MIX_NO_SPECIALIZE)
def _message_gate_packed_fwd_kernel(
    hidden_ptr,
    message_ptr,
    packed_ptr,
    out_ptr,
    stride_h_row,
    stride_m_row,
    stride_p_row,
    num_rows,
    hidden_size,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    cols = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < hidden_size

    h = tl.load(hidden_ptr + row * stride_h_row + cols, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(message_ptr + row * stride_m_row + cols, mask=mask, other=0.0).to(tl.float32)
    fp = tl.load(packed_ptr + row * stride_p_row + cols, mask=mask, other=0.0).to(tl.float32)
    mp = tl.load(packed_ptr + row * stride_p_row + hidden_size + cols, mask=mask, other=0.0).to(tl.float32)

    fg = _tanh(fp)
    mg = _tanh(mp)
    tl.store(out_ptr + row * hidden_size + cols, (1.0 - fg) * h + mg * m, mask=mask)


@triton.jit(do_not_specialize=_MIX_NO_SPECIALIZE + ["stride_go_row"])
def _message_gate_packed_bwd_kernel(
    grad_out_ptr,
    hidden_ptr,
    message_ptr,
    packed_ptr,
    grad_hidden_ptr,
    grad_message_ptr,
    grad_packed_ptr,
    stride_go_row,
    stride_h_row,
    stride_m_row,
    stride_p_row,
    num_rows,
    hidden_size,
    WRITE_H: tl.constexpr,
    WRITE_M: tl.constexpr,
    WRITE_P: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    cols = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < hidden_size

    go = tl.load(grad_out_ptr + row * stride_go_row + cols, mask=mask, other=0.0).to(tl.float32)
    fp = tl.load(packed_ptr + row * stride_p_row + cols, mask=mask, other=0.0).to(tl.float32)
    mp = tl.load(packed_ptr + row * stride_p_row + hidden_size + cols, mask=mask, other=0.0).to(tl.float32)

    fg = _tanh(fp)
    mg = _tanh(mp)

    if WRITE_H:
        tl.store(grad_hidden_ptr + row * hidden_size + cols, go * (1.0 - fg), mask=mask)
    if WRITE_M:
        tl.store(grad_message_ptr + row * hidden_size + cols, go * mg, mask=mask)
    if WRITE_P:
        h = tl.load(hidden_ptr + row * stride_h_row + cols, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(message_ptr + row * stride_m_row + cols, mask=mask, other=0.0).to(tl.float32)
        gp_base = grad_packed_ptr + row * (2 * hidden_size)
        tl.store(gp_base + cols, (-go * h) * (1.0 - fg * fg), mask=mask)
        tl.store(gp_base + hidden_size + cols, (go * m) * (1.0 - mg * mg), mask=mask)


@triton.jit(do_not_specialize=_RMS_CAST_NO_SPEC)
def _rms_norm_cast_fwd_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    stride_x_row,
    stride_o_row,
    num_rows,
    hidden_size,
    eps,
    BLOCK_H: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    x_base = x_ptr + row * stride_x_row
    o_base = out_ptr + row * stride_o_row
    if SINGLE_TILE:
        cols = tl.arange(0, BLOCK_H)
        mask = cols < hidden_size
        x = tl.load(x_base + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden_size + eps)
        tl.store(rstd_ptr + row, rstd)
        tl.store(o_base + cols, (x * rstd) * w, mask=mask)
    else:
        sq = tl.full((), 0.0, dtype=tl.float32)
        for start in range(0, hidden_size, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            mask = cols < hidden_size
            x = tl.load(x_base + cols, mask=mask, other=0.0).to(tl.float32)
            sq += tl.sum(x * x, axis=0)
        rstd = tl.rsqrt(sq / hidden_size + eps)
        tl.store(rstd_ptr + row, rstd)
        for start in range(0, hidden_size, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            mask = cols < hidden_size
            x = tl.load(x_base + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(o_base + cols, (x * rstd) * w, mask=mask)


@triton.jit(do_not_specialize=_RMS_CAST_BWD_NO_SPEC)
def _rms_norm_cast_bwd_kernel(
    grad_out_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    dw_part_ptr,
    stride_g_row,
    stride_x_row,
    num_rows,
    hidden_size,
    WRITE_X: tl.constexpr,
    WRITE_W: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    stride_pid = tl.num_programs(0).to(tl.int64)
    inv_h = 1.0 / hidden_size

    if SINGLE_TILE:
        cols = tl.arange(0, BLOCK_H)
        mask = cols < hidden_size
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        if WRITE_W:
            dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for row in range(pid, num_rows, stride_pid):
                g = tl.load(grad_out_ptr + row * stride_g_row + cols, mask=mask, other=0.0).to(tl.float32)
                x = tl.load(x_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
                rstd = tl.load(rstd_ptr + row).to(tl.float32)
                dw_acc += g * (x * rstd)
                if WRITE_X:
                    gw = g * w
                    c = (rstd * rstd * inv_h) * tl.sum(gw * x, axis=0)
                    tl.store(dx_ptr + row * hidden_size + cols, rstd * (gw - c * x), mask=mask)
            tl.store(dw_part_ptr + pid * hidden_size + cols, dw_acc, mask=mask)
        else:
            row = pid
            if row >= num_rows:
                return
            g = tl.load(grad_out_ptr + row * stride_g_row + cols, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row).to(tl.float32)
            if WRITE_X:
                gw = g * w
                c = (rstd * rstd * inv_h) * tl.sum(gw * x, axis=0)
                tl.store(dx_ptr + row * hidden_size + cols, rstd * (gw - c * x), mask=mask)
    else:
        for row in range(pid, num_rows, stride_pid):
            g_base = grad_out_ptr + row * stride_g_row
            x_base = x_ptr + row * stride_x_row
            rstd = tl.load(rstd_ptr + row).to(tl.float32)
            dot = tl.full((), 0.0, dtype=tl.float32)
            if WRITE_X:
                for start in range(0, hidden_size, BLOCK_H):
                    cols = start + tl.arange(0, BLOCK_H)
                    mask = cols < hidden_size
                    g = tl.load(g_base + cols, mask=mask, other=0.0).to(tl.float32)
                    x = tl.load(x_base + cols, mask=mask, other=0.0).to(tl.float32)
                    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                    dot += tl.sum((g * w) * x, axis=0)
            c = (rstd * rstd * inv_h) * dot
            for start in range(0, hidden_size, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                mask = cols < hidden_size
                g = tl.load(g_base + cols, mask=mask, other=0.0).to(tl.float32)
                x = tl.load(x_base + cols, mask=mask, other=0.0).to(tl.float32)
                if WRITE_W:
                    prev = tl.load(dw_part_ptr + pid * hidden_size + cols, mask=mask, other=0.0)
                    tl.store(dw_part_ptr + pid * hidden_size + cols, prev + g * (x * rstd), mask=mask)
                if WRITE_X:
                    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                    tl.store(dx_ptr + row * hidden_size + cols, rstd * (g * w - c * x), mask=mask)


@triton.jit(do_not_specialize=_MIX_RMS_NO_SPEC)
def _message_gate_packed_rms_fwd_kernel(
    hidden_ptr,
    message_ptr,
    packed_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    stride_h_row,
    stride_m_row,
    stride_p_row,
    stride_o_row,
    num_rows,
    hidden_size,
    eps,
    BLOCK_H: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    h_base = hidden_ptr + row * stride_h_row
    m_base = message_ptr + row * stride_m_row
    p_base = packed_ptr + row * stride_p_row
    o_base = out_ptr + row * stride_o_row

    if SINGLE_TILE:
        cols = tl.arange(0, BLOCK_H)
        mask = cols < hidden_size
        # Stage loads so h/fp die before loading m/mp, and load w only after the reduction (peak 3 vectors vs 6).
        h = tl.load(h_base + cols, mask=mask, other=0.0).to(tl.float32)
        fp = tl.load(p_base + cols, mask=mask, other=0.0).to(tl.float32)
        mix = (1.0 - _tanh(fp)) * h
        m = tl.load(m_base + cols, mask=mask, other=0.0).to(tl.float32)
        mp = tl.load(p_base + hidden_size + cols, mask=mask, other=0.0).to(tl.float32)
        mix = mix + _tanh(mp) * m
        rstd = tl.rsqrt(tl.sum(mix * mix, axis=0) / hidden_size + eps)
        tl.store(rstd_ptr + row, rstd)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(o_base + cols, (mix * rstd) * w, mask=mask)
    else:
        sq = tl.full((), 0.0, dtype=tl.float32)
        for start in range(0, hidden_size, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            mask = cols < hidden_size
            h = tl.load(h_base + cols, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(m_base + cols, mask=mask, other=0.0).to(tl.float32)
            fp = tl.load(p_base + cols, mask=mask, other=0.0).to(tl.float32)
            mp = tl.load(p_base + hidden_size + cols, mask=mask, other=0.0).to(tl.float32)
            mix = (1.0 - _tanh(fp)) * h + _tanh(mp) * m
            sq += tl.sum(mix * mix, axis=0)
        rstd = tl.rsqrt(sq / hidden_size + eps)
        tl.store(rstd_ptr + row, rstd)
        for start in range(0, hidden_size, BLOCK_H):
            cols = start + tl.arange(0, BLOCK_H)
            mask = cols < hidden_size
            h = tl.load(h_base + cols, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(m_base + cols, mask=mask, other=0.0).to(tl.float32)
            fp = tl.load(p_base + cols, mask=mask, other=0.0).to(tl.float32)
            mp = tl.load(p_base + hidden_size + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            mix = (1.0 - _tanh(fp)) * h + _tanh(mp) * m
            tl.store(o_base + cols, (mix * rstd) * w, mask=mask)


@triton.jit(do_not_specialize=_MIX_RMS_BWD_NO_SPEC)
def _message_gate_packed_rms_bwd_kernel(
    grad_out_ptr,
    hidden_ptr,
    message_ptr,
    packed_ptr,
    w_ptr,
    rstd_ptr,
    grad_hidden_ptr,
    grad_message_ptr,
    grad_packed_ptr,
    dw_part_ptr,
    stride_go_row,
    stride_h_row,
    stride_m_row,
    stride_p_row,
    num_rows,
    hidden_size,
    WRITE_H: tl.constexpr,
    WRITE_M: tl.constexpr,
    WRITE_P: tl.constexpr,
    WRITE_W: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    stride_pid = tl.num_programs(0).to(tl.int64)
    inv_h = 1.0 / hidden_size

    if SINGLE_TILE:
        cols = tl.arange(0, BLOCK_H)
        mask = cols < hidden_size
        if WRITE_W:
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for row in range(pid, num_rows, stride_pid):
                go = tl.load(grad_out_ptr + row * stride_go_row + cols, mask=mask, other=0.0).to(tl.float32)
                h = tl.load(hidden_ptr + row * stride_h_row + cols, mask=mask, other=0.0).to(tl.float32)
                m = tl.load(message_ptr + row * stride_m_row + cols, mask=mask, other=0.0).to(tl.float32)
                p_base = packed_ptr + row * stride_p_row
                fg = _tanh(tl.load(p_base + cols, mask=mask, other=0.0).to(tl.float32))
                mg = _tanh(tl.load(p_base + hidden_size + cols, mask=mask, other=0.0).to(tl.float32))
                rstd = tl.load(rstd_ptr + row).to(tl.float32)
                mix = (1.0 - fg) * h + mg * m
                dw_acc += go * (mix * rstd)
                if WRITE_H or WRITE_M or WRITE_P:
                    gw = go * w
                    c = (rstd * rstd * inv_h) * tl.sum(gw * mix, axis=0)
                    g_mix = rstd * (gw - c * mix)
                    if WRITE_H:
                        tl.store(grad_hidden_ptr + row * hidden_size + cols, g_mix * (1.0 - fg), mask=mask)
                    if WRITE_M:
                        tl.store(grad_message_ptr + row * hidden_size + cols, g_mix * mg, mask=mask)
                    if WRITE_P:
                        gp_base = grad_packed_ptr + row * (2 * hidden_size)
                        tl.store(gp_base + cols, (-g_mix * h) * (1.0 - fg * fg), mask=mask)
                        tl.store(gp_base + hidden_size + cols, (g_mix * m) * (1.0 - mg * mg), mask=mask)
            tl.store(dw_part_ptr + pid * hidden_size + cols, dw_acc, mask=mask)
        else:
            row = pid
            if row >= num_rows:
                return
            # Fold go*w immediately and drop go/w/fp/mp early so the 1-row frozen-norm fast path stays register-resident.
            gw = tl.load(grad_out_ptr + row * stride_go_row + cols, mask=mask, other=0.0).to(tl.float32) * tl.load(
                w_ptr + cols, mask=mask, other=0.0
            ).to(tl.float32)
            p_base = packed_ptr + row * stride_p_row
            h = tl.load(hidden_ptr + row * stride_h_row + cols, mask=mask, other=0.0).to(tl.float32)
            fg = _tanh(tl.load(p_base + cols, mask=mask, other=0.0).to(tl.float32))
            m = tl.load(message_ptr + row * stride_m_row + cols, mask=mask, other=0.0).to(tl.float32)
            mg = _tanh(tl.load(p_base + hidden_size + cols, mask=mask, other=0.0).to(tl.float32))
            rstd = tl.load(rstd_ptr + row).to(tl.float32)
            mix = (1.0 - fg) * h + mg * m
            c = (rstd * rstd * inv_h) * tl.sum(gw * mix, axis=0)
            g_mix = rstd * (gw - c * mix)
            if WRITE_H:
                tl.store(grad_hidden_ptr + row * hidden_size + cols, g_mix * (1.0 - fg), mask=mask)
            if WRITE_M:
                tl.store(grad_message_ptr + row * hidden_size + cols, g_mix * mg, mask=mask)
            if WRITE_P:
                gp_base = grad_packed_ptr + row * (2 * hidden_size)
                tl.store(gp_base + cols, (-g_mix * h) * (1.0 - fg * fg), mask=mask)
                tl.store(gp_base + hidden_size + cols, (g_mix * m) * (1.0 - mg * mg), mask=mask)
    else:
        for row in range(pid, num_rows, stride_pid):
            go_base = grad_out_ptr + row * stride_go_row
            h_base = hidden_ptr + row * stride_h_row
            m_base = message_ptr + row * stride_m_row
            p_base = packed_ptr + row * stride_p_row
            rstd = tl.load(rstd_ptr + row).to(tl.float32)
            dot = tl.full((), 0.0, dtype=tl.float32)
            if WRITE_H or WRITE_M or WRITE_P:
                for start in range(0, hidden_size, BLOCK_H):
                    cols = start + tl.arange(0, BLOCK_H)
                    mask = cols < hidden_size
                    go = tl.load(go_base + cols, mask=mask, other=0.0).to(tl.float32)
                    h = tl.load(h_base + cols, mask=mask, other=0.0).to(tl.float32)
                    m = tl.load(m_base + cols, mask=mask, other=0.0).to(tl.float32)
                    fp = tl.load(p_base + cols, mask=mask, other=0.0).to(tl.float32)
                    mp = tl.load(p_base + hidden_size + cols, mask=mask, other=0.0).to(tl.float32)
                    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                    mix = (1.0 - _tanh(fp)) * h + _tanh(mp) * m
                    dot += tl.sum((go * w) * mix, axis=0)
            c = (rstd * rstd * inv_h) * dot
            for start in range(0, hidden_size, BLOCK_H):
                cols = start + tl.arange(0, BLOCK_H)
                mask = cols < hidden_size
                go = tl.load(go_base + cols, mask=mask, other=0.0).to(tl.float32)
                h = tl.load(h_base + cols, mask=mask, other=0.0).to(tl.float32)
                m = tl.load(m_base + cols, mask=mask, other=0.0).to(tl.float32)
                fp = tl.load(p_base + cols, mask=mask, other=0.0).to(tl.float32)
                mp = tl.load(p_base + hidden_size + cols, mask=mask, other=0.0).to(tl.float32)
                fg = _tanh(fp)
                mg = _tanh(mp)
                mix = (1.0 - fg) * h + mg * m
                if WRITE_W:
                    prev = tl.load(dw_part_ptr + pid * hidden_size + cols, mask=mask, other=0.0)
                    tl.store(dw_part_ptr + pid * hidden_size + cols, prev + go * (mix * rstd), mask=mask)
                if WRITE_H or WRITE_M or WRITE_P:
                    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                    g_mix = rstd * (go * w - c * mix)
                    if WRITE_H:
                        tl.store(grad_hidden_ptr + row * hidden_size + cols, g_mix * (1.0 - fg), mask=mask)
                    if WRITE_M:
                        tl.store(grad_message_ptr + row * hidden_size + cols, g_mix * mg, mask=mask)
                    if WRITE_P:
                        gp_base = grad_packed_ptr + row * (2 * hidden_size)
                        tl.store(gp_base + cols, (-g_mix * h) * (1.0 - fg * fg), mask=mask)
                        tl.store(gp_base + hidden_size + cols, (g_mix * m) * (1.0 - mg * mg), mask=mask)


class _FusedDualRMSNormCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        hidden_size = hidden.shape[-1]
        h_flat = _flatten_rows(hidden, hidden_size)
        m_flat = _flatten_rows(message, hidden_size)
        num_rows = h_flat.shape[0]
        out = torch.empty((num_rows, 2 * hidden_size), device=hidden.device, dtype=out_dtype)
        rstd = torch.empty((num_rows, 2), device=hidden.device, dtype=torch.float32)
        if num_rows > 0:
            block_h = _norm_block_h(hidden_size)
            _dual_rms_norm_cat_fwd_kernel[(num_rows,)](
                h_flat,
                m_flat,
                out,
                rstd,
                h_flat.stride(0),
                m_flat.stride(0),
                out.stride(0),
                num_rows,
                hidden_size,
                eps,
                BLOCK_H=block_h,
                SINGLE_TILE=hidden_size <= block_h,
                num_warps=_norm_num_warps(block_h),
            )
        ctx.save_for_backward(h_flat, m_flat, rstd)
        ctx.orig_shape = hidden.shape
        return out.view(*hidden.shape[:-1], 2 * hidden_size)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_h, need_m = ctx.needs_input_grad[:2]
        if not (need_h or need_m):
            return None, None, None, None
        h_flat, m_flat, rstd = ctx.saved_tensors
        num_rows, hidden_size = h_flat.shape
        go_flat = _flatten_rows(grad_out, 2 * hidden_size)
        grad_h = torch.empty((num_rows, hidden_size), device=h_flat.device, dtype=h_flat.dtype) if need_h else None
        grad_m = torch.empty((num_rows, hidden_size), device=m_flat.device, dtype=m_flat.dtype) if need_m else None
        if num_rows > 0:
            block_h = _norm_block_h(hidden_size)
            _dual_rms_norm_cat_bwd_kernel[(num_rows,)](
                go_flat,
                h_flat,
                m_flat,
                rstd,
                grad_h if need_h else h_flat,
                grad_m if need_m else m_flat,
                go_flat.stride(0),
                h_flat.stride(0),
                m_flat.stride(0),
                num_rows,
                hidden_size,
                WRITE_H=need_h,
                WRITE_M=need_m,
                BLOCK_H=block_h,
                SINGLE_TILE=hidden_size <= block_h,
                num_warps=_norm_num_warps(block_h),
            )
        return (
            grad_h.view(ctx.orig_shape) if grad_h is not None else None,
            grad_m.view(ctx.orig_shape) if grad_m is not None else None,
            None,
            None,
        )


class _FusedPackedMessageGateMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, message: torch.Tensor, packed_gates: torch.Tensor) -> torch.Tensor:
        hidden_size = hidden.shape[-1]
        h_flat = _flatten_rows(hidden, hidden_size)
        m_flat = _flatten_rows(message, hidden_size)
        p_flat = _flatten_rows(packed_gates, 2 * hidden_size)
        num_rows = h_flat.shape[0]
        out = torch.empty((num_rows, hidden_size), device=hidden.device, dtype=torch.float32)
        if num_rows > 0:
            block_h = min(_MIX_BLOCK_H, max(16, triton.next_power_of_2(hidden_size)))
            grid = (num_rows, triton.cdiv(hidden_size, block_h))
            _message_gate_packed_fwd_kernel[grid](
                h_flat,
                m_flat,
                p_flat,
                out,
                h_flat.stride(0),
                m_flat.stride(0),
                p_flat.stride(0),
                num_rows,
                hidden_size,
                BLOCK_H=block_h,
            )
        ctx.save_for_backward(h_flat, m_flat, p_flat)
        ctx.orig_shape = hidden.shape
        ctx.packed_shape = packed_gates.shape
        return out.view(hidden.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_h, need_m, need_p = ctx.needs_input_grad
        if not (need_h or need_m or need_p):
            return None, None, None
        h_flat, m_flat, p_flat = ctx.saved_tensors
        num_rows, hidden_size = h_flat.shape
        go_flat = _flatten_rows(grad_out, hidden_size)
        grad_h = torch.empty((num_rows, hidden_size), device=h_flat.device, dtype=h_flat.dtype) if need_h else None
        grad_m = torch.empty((num_rows, hidden_size), device=m_flat.device, dtype=m_flat.dtype) if need_m else None
        grad_p = torch.empty((num_rows, 2 * hidden_size), device=p_flat.device, dtype=p_flat.dtype) if need_p else None
        if num_rows > 0:
            block_h = min(_MIX_BLOCK_H, max(16, triton.next_power_of_2(hidden_size)))
            grid = (num_rows, triton.cdiv(hidden_size, block_h))
            _message_gate_packed_bwd_kernel[grid](
                go_flat,
                h_flat,
                m_flat,
                p_flat,
                grad_h if need_h else h_flat,
                grad_m if need_m else m_flat,
                grad_p if need_p else p_flat,
                go_flat.stride(0),
                h_flat.stride(0),
                m_flat.stride(0),
                p_flat.stride(0),
                num_rows,
                hidden_size,
                WRITE_H=need_h,
                WRITE_M=need_m,
                WRITE_P=need_p,
                BLOCK_H=block_h,
            )
        return (
            grad_h.view(ctx.orig_shape) if grad_h is not None else None,
            grad_m.view(ctx.orig_shape) if grad_m is not None else None,
            grad_p.view(ctx.packed_shape) if grad_p is not None else None,
        )


class _FusedRMSNormCast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        hidden_size = x.shape[-1]
        x_flat = _flatten_rows(x, hidden_size)
        w = weight.contiguous()
        num_rows = x_flat.shape[0]
        out = torch.empty((num_rows, hidden_size), device=x.device, dtype=out_dtype)
        rstd = torch.empty((num_rows,), device=x.device, dtype=torch.float32)
        if num_rows > 0:
            block_h = _norm_block_h(hidden_size)
            _rms_norm_cast_fwd_kernel[(num_rows,)](
                x_flat,
                w,
                out,
                rstd,
                x_flat.stride(0),
                out.stride(0),
                num_rows,
                hidden_size,
                eps,
                BLOCK_H=block_h,
                SINGLE_TILE=hidden_size <= block_h,
                num_warps=_norm_num_warps(block_h),
            )
        ctx.save_for_backward(x_flat, w, rstd)
        ctx.orig_shape = x.shape
        return out.view(x.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_x, need_w = ctx.needs_input_grad[:2]
        if not (need_x or need_w):
            return None, None, None, None
        x_flat, w, rstd = ctx.saved_tensors
        num_rows, hidden_size = x_flat.shape
        go_flat = _flatten_rows(grad_out, hidden_size)
        dx = torch.empty((num_rows, hidden_size), device=x_flat.device, dtype=x_flat.dtype) if need_x else None
        num_ctas = min(num_rows, _DW_MAX_CTAS) if need_w else num_rows
        dw_part = (
            torch.zeros((num_ctas, hidden_size), device=w.device, dtype=torch.float32)
            if need_w and num_rows > 0
            else None
        )
        if num_rows > 0:
            block_h = _norm_block_h(hidden_size)
            _rms_norm_cast_bwd_kernel[(num_ctas,)](
                go_flat,
                x_flat,
                w,
                rstd,
                dx if need_x else x_flat,
                dw_part if dw_part is not None else w,
                go_flat.stride(0),
                x_flat.stride(0),
                num_rows,
                hidden_size,
                WRITE_X=need_x,
                WRITE_W=need_w,
                BLOCK_H=block_h,
                SINGLE_TILE=hidden_size <= block_h,
                num_warps=_mix_rms_num_warps(block_h),
            )
        dw = dw_part.sum(0).to(w.dtype) if dw_part is not None else (torch.zeros_like(w) if need_w else None)
        return dx.view(ctx.orig_shape) if dx is not None else None, dw, None, None


class _FusedPackedMessageGateMixRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        message: torch.Tensor,
        packed_gates: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        hidden_size = hidden.shape[-1]
        h_flat = _flatten_rows(hidden, hidden_size)
        m_flat = _flatten_rows(message, hidden_size)
        p_flat = _flatten_rows(packed_gates, 2 * hidden_size)
        w = weight.contiguous()
        num_rows = h_flat.shape[0]
        out = torch.empty((num_rows, hidden_size), device=hidden.device, dtype=out_dtype)
        rstd = torch.empty((num_rows,), device=hidden.device, dtype=torch.float32)
        if num_rows > 0:
            block_h = _norm_block_h(hidden_size)
            _message_gate_packed_rms_fwd_kernel[(num_rows,)](
                h_flat,
                m_flat,
                p_flat,
                w,
                out,
                rstd,
                h_flat.stride(0),
                m_flat.stride(0),
                p_flat.stride(0),
                out.stride(0),
                num_rows,
                hidden_size,
                eps,
                BLOCK_H=block_h,
                SINGLE_TILE=hidden_size <= block_h,
                num_warps=_mix_rms_num_warps(block_h),
            )
        ctx.save_for_backward(h_flat, m_flat, p_flat, w, rstd)
        ctx.orig_shape = hidden.shape
        ctx.packed_shape = packed_gates.shape
        return out.view(hidden.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_h, need_m, need_p, need_w = ctx.needs_input_grad[:4]
        if not (need_h or need_m or need_p or need_w):
            return None, None, None, None, None, None
        h_flat, m_flat, p_flat, w, rstd = ctx.saved_tensors
        num_rows, hidden_size = h_flat.shape
        go_flat = _flatten_rows(grad_out, hidden_size)
        grad_h = torch.empty((num_rows, hidden_size), device=h_flat.device, dtype=h_flat.dtype) if need_h else None
        grad_m = torch.empty((num_rows, hidden_size), device=m_flat.device, dtype=m_flat.dtype) if need_m else None
        grad_p = torch.empty((num_rows, 2 * hidden_size), device=p_flat.device, dtype=p_flat.dtype) if need_p else None
        num_ctas = min(num_rows, _DW_MAX_CTAS) if need_w else num_rows
        dw_part = (
            torch.zeros((num_ctas, hidden_size), device=w.device, dtype=torch.float32)
            if need_w and num_rows > 0
            else None
        )
        if num_rows > 0:
            block_h = _norm_block_h(hidden_size)
            _message_gate_packed_rms_bwd_kernel[(num_ctas,)](
                go_flat,
                h_flat,
                m_flat,
                p_flat,
                w,
                rstd,
                grad_h if need_h else h_flat,
                grad_m if need_m else m_flat,
                grad_p if need_p else p_flat,
                dw_part if dw_part is not None else w,
                go_flat.stride(0),
                h_flat.stride(0),
                m_flat.stride(0),
                p_flat.stride(0),
                num_rows,
                hidden_size,
                WRITE_H=need_h,
                WRITE_M=need_m,
                WRITE_P=need_p,
                WRITE_W=need_w,
                BLOCK_H=block_h,
                SINGLE_TILE=hidden_size <= block_h,
                num_warps=_mix_rms_num_warps(block_h),
            )
        dw = dw_part.sum(0).to(w.dtype) if dw_part is not None else (torch.zeros_like(w) if need_w else None)
        return (
            grad_h.view(ctx.orig_shape) if grad_h is not None else None,
            grad_m.view(ctx.orig_shape) if grad_m is not None else None,
            grad_p.view(ctx.packed_shape) if grad_p is not None else None,
            dw,
            None,
            None,
        )


def fused_rms_norm_cast(x: torch.Tensor, weight: torch.Tensor, *, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """Compute Gemma-mode ``(x * rsqrt(mean(x^2) + eps) * weight).to(out_dtype)`` in one kernel without casting
    ``weight`` or materializing an intermediate fp32 output or contiguous copy on strided rows."""
    if not (x.is_cuda and weight.is_cuda):
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * weight.float()).to(out_dtype)
    return _FusedRMSNormCast.apply(x, weight, float(eps), out_dtype)


def fused_message_gate_mix_rms_norm(
    hidden: torch.Tensor,
    message: torch.Tensor,
    packed_gates: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fused ``RMSNorm((1 - tanh(forget)) * hidden + tanh(gain) * message, weight, eps).to(out_dtype)`` without
    materializing or saving the intermediate fp32 mix or normalized tensors."""
    if not (hidden.is_cuda and message.is_cuda and packed_gates.is_cuda and weight.is_cuda):
        fp, mp = packed_gates.float().chunk(2, dim=-1)
        mix = (1.0 - torch.tanh(fp)) * hidden.float() + torch.tanh(mp) * message.float()
        return (mix * torch.rsqrt(mix.square().mean(-1, keepdim=True) + eps) * weight.float()).to(out_dtype)
    return _FusedPackedMessageGateMixRMSNorm.apply(hidden, message, packed_gates, weight, float(eps), out_dtype)


def fused_dual_rms_norm_cat(
    hidden: torch.Tensor, message: torch.Tensor, *, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """Compute ``cat([unweighted_rms_norm(hidden), unweighted_rms_norm(message)], dim=-1)`` cast to ``out_dtype``."""
    if not (hidden.is_cuda and message.is_cuda):
        hf, mf = hidden.float(), message.float()
        hn = hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + eps)
        mn = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + eps)
        return torch.cat([hn, mn], dim=-1).to(out_dtype)
    return _FusedDualRMSNormCat.apply(hidden, message, float(eps), out_dtype)


def fused_message_gate_mix(
    hidden: torch.Tensor,
    message: torch.Tensor,
    packed_gates: torch.Tensor | None = None,
    *,
    forget_pre: torch.Tensor | None = None,
    message_pre: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``(1 - tanh(forget)) * hidden + tanh(gain) * message`` in fp32 without saving extra fp32 copies."""
    if packed_gates is not None:
        if not (hidden.is_cuda and message.is_cuda and packed_gates.is_cuda):
            fp, mp = packed_gates.float().chunk(2, dim=-1)
            return (1.0 - torch.tanh(fp)) * hidden.float() + torch.tanh(mp) * message.float()
        return _FusedPackedMessageGateMix.apply(hidden, message, packed_gates)
    if forget_pre is None or message_pre is None:
        raise ValueError("Pass either packed_gates or both forget_pre and message_pre")
    return (1.0 - torch.tanh(forget_pre.float())) * hidden.float() + torch.tanh(message_pre.float()) * message.float()


def warm_message_gate_kernels(
    hidden_sizes: set[int], *, dtypes: tuple[torch.dtype, ...], device: torch.device
) -> None:
    """Precompile dual-RMSNorm-cat, message-gate mix, fused message-gate+RMSNorm, and strided RMSNorm+cast kernels."""
    for hidden_size in sorted(hidden_sizes):
        for h_dtype in dtypes:
            for g_dtype in dtypes:
                h = torch.zeros((2, hidden_size), device=device, dtype=h_dtype, requires_grad=True)
                m = torch.zeros((2, hidden_size), device=device, dtype=torch.float32, requires_grad=True)
                cat = fused_dual_rms_norm_cat(h, m, eps=1e-6, out_dtype=g_dtype)
                torch.autograd.grad(cat.sum(), (h, m))
                packed = torch.zeros((2, 2 * hidden_size), device=device, dtype=g_dtype, requires_grad=True)
                out_p = fused_message_gate_mix(h, m, packed_gates=packed)
                torch.autograd.grad(out_p.sum(), (h, m, packed))
                for train_w in (False, True):
                    w = torch.ones((hidden_size,), device=device, dtype=g_dtype, requires_grad=train_w)
                    out_r = fused_rms_norm_cast(h, w, eps=1e-6, out_dtype=g_dtype)
                    torch.autograd.grad(out_r.float().sum(), (h, w) if train_w else (h,))
                    out_mr = fused_message_gate_mix_rms_norm(h, m, packed, w, eps=1e-6, out_dtype=g_dtype)
                    torch.autograd.grad(out_mr.float().sum(), (h, m, packed, w) if train_w else (h, m, packed))
