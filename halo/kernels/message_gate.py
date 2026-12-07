"""Fused Triton kernels for Inkling-2-Mini's loop message gates.

Fuses the dual unweighted RMSNorm + concat input prep and the ``(1 - tanh(forget)) * hidden + tanh(gain) * message``
epilogue without materializing or saving fp32 copies of ``hidden``, ``message``, or gate activations."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MIX_BLOCK_H = 1024

_NORM_NO_SPECIALIZE = ["stride_h_row", "stride_m_row", "stride_o_row", "num_rows"]
_NORM_BWD_NO_SPECIALIZE = ["stride_g_row", "stride_h_row", "stride_m_row", "num_rows"]
_MIX_NO_SPECIALIZE = ["stride_h_row", "stride_m_row", "stride_p_row", "num_rows"]


def _norm_block_h(hidden_size: int) -> int:
    return min(4096, max(64, triton.next_power_of_2(hidden_size)))


def _norm_num_warps(block_h: int) -> int:
    return 8 if block_h >= 2048 else 4


def _flatten_rows(tensor: torch.Tensor, last_dim: int) -> torch.Tensor:
    rows = tensor.numel() // last_dim if last_dim else 0
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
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
    """Precompile dual-RMSNorm-cat and packed message-gate mix kernels for each hidden size at load."""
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
