"""Fused Triton kernels for Inkling 2's attention projection norms, L2 clips, and output gating.

Eliminates eager fp32 cast/norm/clip/sigmoid/transpose chains and the contiguous copies attention kernels otherwise
need on transposed Q/K/V."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.hardware import device_capability

_CLIP_BLOCK_T = 16
_LEGACY_GATE_CONFIG = (1024, 4)
# Per-(major, minor) (BLOCK_N, num_warps) for 128-bit vectorized sigmoid-gate elementwise passes.
_GATE_CONFIG_BY_CAP: dict[tuple[int, int], tuple[int, int]] = {
    (9, 0): (4096, 8),
    (10, 0): (4096, 8),
    (10, 3): (4096, 8),
    (12, 0): (4096, 8),
    (12, 1): (4096, 8),
}
_GATE_PORTABLE_CONFIG = (4096, 8)


def _gate_config(device: torch.device | None) -> tuple[int, int]:
    if not env_flag("HALO_INKLING2_GATE_MUL_OPT", default=True):
        return _LEGACY_GATE_CONFIG
    if device is not None and device.type == "cuda":
        return _GATE_CONFIG_BY_CAP.get(device_capability(device.index), _GATE_PORTABLE_CONFIG)
    return _GATE_PORTABLE_CONFIG


_CLIP_NO_SPEC = ["B", "S", "pos_stride_b", "n_rows"]
_RMS_NO_SPEC = ["B", "S", "n_rows"]
_GATE_NO_SPEC = ["n_elements"]


@triton.jit
def _safe_sigmoid(x):
    return tl.where(x < -80.0, 0.0, tl.sigmoid(x))


@triton.jit(do_not_specialize=_CLIP_NO_SPEC)
def _l2_clip_fwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    out_ptr,
    B,
    S,
    H,
    D,
    pos_stride_b,
    n_rows,
    threshold,
    log_alpha,
    log_inv_n_floor,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    TRANSPOSE_12: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    head = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    row_mask = rows < n_rows
    d_mask = d < D
    m2 = row_mask[:, None] & d_mask[None, :]

    x_offs = (rows[:, None] * H + head) * D + d[None, :]
    v = tl.load(x_ptr + x_offs, mask=m2, other=0.0).to(tl.float32)
    if HAS_SCALE:
        sc = tl.load(scale_ptr + head * D + d, mask=d_mask, other=0.0).to(tl.float32)
        v = v * sc[None, :]

    norm = tl.sqrt(tl.sum(v * v, axis=1))
    factor = tl.minimum(threshold / (norm + 1e-6), 1.0)
    if HAS_LOG_SCALE:
        b = rows // S
        s = rows % S
        pos = tl.load(pos_ptr + b * pos_stride_b + s, mask=row_mask, other=0).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) * log_inv_n_floor, 1.0)
        factor = factor * (1.0 + log_alpha * tl.log(ratio))

    out = v * factor[:, None]
    if TRANSPOSE_12:
        b = rows // S
        s = rows % S
        out_offs = ((b[:, None] * H + head) * S + s[:, None]) * D + d[None, :]
    else:
        out_offs = x_offs
    tl.store(out_ptr + out_offs, out, mask=m2)


@triton.jit(do_not_specialize=_CLIP_NO_SPEC)
def _l2_clip_bwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    grad_out_ptr,
    dx_ptr,
    dscale_ptr,
    B,
    S,
    H,
    D,
    pos_stride_b,
    n_rows,
    threshold,
    log_alpha,
    log_inv_n_floor,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    TRANSPOSE_12: tl.constexpr,
    WRITE_X: tl.constexpr,
    WRITE_SCALE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    block = tl.program_id(0).to(tl.int64)
    rows = block * BLOCK_T + tl.arange(0, BLOCK_T)
    head = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    row_mask = rows < n_rows
    d_mask = d < D
    m2 = row_mask[:, None] & d_mask[None, :]

    x_offs = (rows[:, None] * H + head) * D + d[None, :]
    x = tl.load(x_ptr + x_offs, mask=m2, other=0.0).to(tl.float32)
    if HAS_SCALE:
        sc = tl.load(scale_ptr + head * D + d, mask=d_mask, other=0.0).to(tl.float32)
        v = x * sc[None, :]
    else:
        v = x

    if TRANSPOSE_12:
        b = rows // S
        s = rows % S
        g_offs = ((b[:, None] * H + head) * S + s[:, None]) * D + d[None, :]
    else:
        g_offs = x_offs
    g = tl.load(grad_out_ptr + g_offs, mask=m2, other=0.0).to(tl.float32)

    if HAS_LOG_SCALE:
        b = rows // S
        s = rows % S
        pos = tl.load(pos_ptr + b * pos_stride_b + s, mask=row_mask, other=0).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) * log_inv_n_floor, 1.0)
        g = g * (1.0 + log_alpha * tl.log(ratio))[:, None]

    norm = tl.sqrt(tl.sum(v * v, axis=1))
    denom = norm + 1e-6
    clipped = denom > threshold
    clip_s = threshold / denom
    dot = tl.sum(g * v, axis=1)
    safe_norm = tl.where(norm > 0.0, norm, 1.0)
    coeff = (clip_s / (denom * safe_norm)) * dot
    dv = tl.where(clipped[:, None], clip_s[:, None] * g - coeff[:, None] * v, g)

    if WRITE_X:
        dx = dv * sc[None, :] if HAS_SCALE else dv
        tl.store(dx_ptr + x_offs, dx, mask=m2)
    if WRITE_SCALE:
        tl.store(dscale_ptr + (block * H + head) * D + d, tl.sum(dv * x, axis=0), mask=d_mask)


@triton.jit(do_not_specialize=_RMS_NO_SPEC)
def _rms_norm_transpose_fwd_kernel(
    x_ptr,
    out_ptr,
    B,
    S,
    H,
    D,
    n_rows,
    eps,
    TRANSPOSE_12: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    head = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    row_mask = rows < n_rows
    d_mask = d < D
    m2 = row_mask[:, None] & d_mask[None, :]

    x_offs = (rows[:, None] * H + head) * D + d[None, :]
    x = tl.load(x_ptr + x_offs, mask=m2, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    out = x * rstd[:, None]
    if TRANSPOSE_12:
        b = rows // S
        s = rows % S
        out_offs = ((b[:, None] * H + head) * S + s[:, None]) * D + d[None, :]
    else:
        out_offs = x_offs
    tl.store(out_ptr + out_offs, out, mask=m2)


@triton.jit(do_not_specialize=_RMS_NO_SPEC)
def _rms_norm_transpose_bwd_kernel(
    x_ptr,
    grad_out_ptr,
    dx_ptr,
    B,
    S,
    H,
    D,
    n_rows,
    eps,
    TRANSPOSE_12: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    head = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    row_mask = rows < n_rows
    d_mask = d < D
    m2 = row_mask[:, None] & d_mask[None, :]

    x_offs = (rows[:, None] * H + head) * D + d[None, :]
    x = tl.load(x_ptr + x_offs, mask=m2, other=0.0).to(tl.float32)
    if TRANSPOSE_12:
        b = rows // S
        s = rows % S
        g_offs = ((b[:, None] * H + head) * S + s[:, None]) * D + d[None, :]
    else:
        g_offs = x_offs
    g = tl.load(grad_out_ptr + g_offs, mask=m2, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    c = (rstd * rstd / D) * tl.sum(g * x, axis=1)
    tl.store(dx_ptr + x_offs, rstd[:, None] * (g - c[:, None] * x), mask=m2)


@triton.jit(do_not_specialize=_GATE_NO_SPEC)
def _sigmoid_gate_mul_fwd_kernel(a_ptr, g_ptr, out_ptr, n_elements, BLOCK_N: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK_N
    offs = base + tl.max_contiguous(tl.arange(0, BLOCK_N), BLOCK_N)
    if base + BLOCK_N <= n_elements:
        a = tl.load(a_ptr + offs).to(tl.float32)
        g = tl.load(g_ptr + offs).to(tl.float32)
        tl.store(out_ptr + offs, a * _safe_sigmoid(g))
    else:
        mask = offs < n_elements
        a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, a * _safe_sigmoid(g), mask=mask)


@triton.jit(do_not_specialize=_GATE_NO_SPEC)
def _sigmoid_gate_mul_bwd_kernel(
    go_ptr,
    a_ptr,
    g_ptr,
    da_ptr,
    dg_ptr,
    n_elements,
    WRITE_A: tl.constexpr,
    WRITE_G: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    base = tl.program_id(0).to(tl.int64) * BLOCK_N
    offs = base + tl.max_contiguous(tl.arange(0, BLOCK_N), BLOCK_N)
    if base + BLOCK_N <= n_elements:
        go = tl.load(go_ptr + offs).to(tl.float32)
        g = tl.load(g_ptr + offs).to(tl.float32)
        s = _safe_sigmoid(g)
        if WRITE_A:
            tl.store(da_ptr + offs, go * s)
        if WRITE_G:
            a = tl.load(a_ptr + offs).to(tl.float32)
            tl.store(dg_ptr + offs, go * a * s * (1.0 - s))
    else:
        mask = offs < n_elements
        go = tl.load(go_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        s = _safe_sigmoid(g)
        if WRITE_A:
            tl.store(da_ptr + offs, go * s, mask=mask)
        if WRITE_G:
            a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(dg_ptr + offs, go * a * s * (1.0 - s), mask=mask)


class _FusedL2Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, position_ids, threshold, log_alpha, log_n_floor, transpose_12):
        x = x.contiguous()
        B, S, H, D = x.shape
        n_rows = B * S
        sc = None if scale is None else scale.contiguous()
        pos = None if position_ids is None else position_ids.contiguous()
        pos_stride_b = 0 if (pos is None or pos.shape[0] == 1) else pos.stride(0)
        out_shape = (B, H, S, D) if transpose_12 else (B, S, H, D)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        block_d = max(16, triton.next_power_of_2(D))
        block_t = 32 if block_d <= 32 else _CLIP_BLOCK_T
        grid = (triton.cdiv(n_rows, block_t), H)
        log_inv_n_floor = 1.0 / log_n_floor
        if n_rows > 0:
            _l2_clip_fwd_kernel[grid](
                x,
                sc,
                pos,
                out,
                B,
                S,
                H,
                D,
                pos_stride_b,
                n_rows,
                threshold,
                log_alpha,
                log_inv_n_floor,
                HAS_SCALE=sc is not None,
                HAS_LOG_SCALE=pos is not None,
                TRANSPOSE_12=transpose_12,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
            )
        ctx.save_for_backward(x, sc, pos)
        ctx.meta = (
            B,
            S,
            H,
            D,
            pos_stride_b,
            n_rows,
            threshold,
            log_alpha,
            log_inv_n_floor,
            transpose_12,
            block_t,
            block_d,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, sc, pos = ctx.saved_tensors
        B, S, H, D, pos_stride_b, n_rows, threshold, log_alpha, log_inv_n_floor, transpose_12, block_t, block_d = (
            ctx.meta
        )
        need_x = ctx.needs_input_grad[0]
        need_sc = sc is not None and ctx.needs_input_grad[1]
        if not (need_x or need_sc):
            return None, None, None, None, None, None, None
        go = grad_out.contiguous()
        dx = torch.empty_like(x) if need_x else None
        grid = (triton.cdiv(n_rows, block_t), H)
        dscale_blocks = (
            torch.empty((grid[0], H, D), device=x.device, dtype=torch.float32) if need_sc and n_rows > 0 else None
        )
        if n_rows > 0:
            _l2_clip_bwd_kernel[grid](
                x,
                sc,
                pos,
                go,
                dx if need_x else x,
                dscale_blocks if need_sc else x,
                B,
                S,
                H,
                D,
                pos_stride_b,
                n_rows,
                threshold,
                log_alpha,
                log_inv_n_floor,
                HAS_SCALE=sc is not None,
                HAS_LOG_SCALE=pos is not None,
                TRANSPOSE_12=transpose_12,
                WRITE_X=need_x,
                WRITE_SCALE=need_sc,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
            )
        dscale = (
            dscale_blocks.sum(0).to(sc.dtype)
            if dscale_blocks is not None
            else (torch.zeros_like(sc) if need_sc else None)
        )
        return dx, dscale, None, None, None, None, None


class _FusedRMSNormTranspose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, eps, transpose_12):
        x = x.contiguous()
        B, S, H, D = x.shape
        n_rows = B * S
        out_shape = (B, H, S, D) if transpose_12 else (B, S, H, D)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        block_d = max(16, triton.next_power_of_2(D))
        block_t = 32 if block_d <= 32 else _CLIP_BLOCK_T
        if n_rows > 0:
            _rms_norm_transpose_fwd_kernel[(triton.cdiv(n_rows, block_t), H)](
                x,
                out,
                B,
                S,
                H,
                D,
                n_rows,
                eps,
                TRANSPOSE_12=transpose_12,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
            )
        ctx.save_for_backward(x)
        ctx.meta = (B, S, H, D, n_rows, eps, transpose_12, block_t, block_d)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        (x,) = ctx.saved_tensors
        B, S, H, D, n_rows, eps, transpose_12, block_t, block_d = ctx.meta
        dx = torch.empty_like(x)
        if n_rows > 0:
            _rms_norm_transpose_bwd_kernel[(triton.cdiv(n_rows, block_t), H)](
                x,
                grad_out.contiguous(),
                dx,
                B,
                S,
                H,
                D,
                n_rows,
                eps,
                TRANSPOSE_12=transpose_12,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
            )
        return dx, None, None


class _FusedSigmoidGateMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_out, gate_pre):
        a = attn_out.contiguous()
        g = gate_pre.contiguous()
        n = a.numel()
        out = torch.empty_like(a)
        if n > 0:
            block_n, num_warps = _gate_config(a.device)
            _sigmoid_gate_mul_fwd_kernel[(triton.cdiv(n, block_n),)](
                a, g, out, n, BLOCK_N=block_n, num_warps=num_warps
            )
        ctx.save_for_backward(a, g)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        need_a, need_g = ctx.needs_input_grad
        if not (need_a or need_g):
            return None, None
        a, g = ctx.saved_tensors
        go = grad_out.contiguous()
        n = a.numel()
        da = torch.empty_like(a) if need_a else None
        dg = torch.empty_like(g) if need_g else None
        if n > 0:
            block_n, num_warps = _gate_config(a.device)
            _sigmoid_gate_mul_bwd_kernel[(triton.cdiv(n, block_n),)](
                go,
                a,
                g,
                da if need_a else a,
                dg if need_g else g,
                n,
                WRITE_A=need_a,
                WRITE_G=need_g,
                BLOCK_N=block_n,
                num_warps=num_warps,
            )
        return da, dg


def fused_l2_clip(
    x: torch.Tensor,
    threshold: float,
    *,
    scale: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    log_alpha: float = 0.0,
    log_n_floor: float = 1.0,
    transpose_12: bool = False,
) -> torch.Tensor:
    """Fused L2 clip with optional learned ``scale [H, D]``, log position scaling, and ``[B, S, H, D] -> [B, H, S, D]``
    contiguous transpose."""
    if not x.is_cuda or x.ndim != 4:
        v = x.float() * scale.float() if scale is not None else x.float()
        norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
        out = v * (threshold / (norm + 1e-6)).clamp(max=1.0)
        if position_ids is not None:
            tau = 1.0 + log_alpha * torch.log(((position_ids + 1).float() / log_n_floor).clamp(min=1.0))
            out = out * tau[..., None, None]
        out = out.to(x.dtype)
        return out.transpose(1, 2).contiguous() if transpose_12 else out
    return _FusedL2Clip.apply(
        x, scale, position_ids, float(threshold), float(log_alpha), float(log_n_floor), bool(transpose_12)
    )


def fused_unweighted_rms_norm_transpose(x: torch.Tensor, *, eps: float, transpose_12: bool = True) -> torch.Tensor:
    """Fused unweighted RMSNorm over the last dim with optional ``[B, S, H, D] -> [B, H, S, D]`` contiguous transpose."""
    if not x.is_cuda or x.ndim != 4:
        xf = x.float()
        out = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(x.dtype)
        return out.transpose(1, 2).contiguous() if transpose_12 else out
    return _FusedRMSNormTranspose.apply(x, float(eps), bool(transpose_12))


def fused_sigmoid_gate_mul(attn_out: torch.Tensor, gate_pre: torch.Tensor) -> torch.Tensor:
    """Fused ``(attn_out.float() * sigmoid(gate_pre.float())).to(attn_out.dtype)`` without saving fp32 copies."""
    if not (attn_out.is_cuda and gate_pre.is_cuda):
        return (attn_out.float() * torch.sigmoid(gate_pre.float())).to(attn_out.dtype)
    return _FusedSigmoidGateMul.apply(attn_out, gate_pre)


def warm_attention_norm_gate_kernels(
    clip_sigs: set[tuple[int, int, bool, bool, bool]],
    rms_sigs: set[tuple[int, int]],
    *,
    dtypes: tuple[torch.dtype, ...],
    device: torch.device,
) -> None:
    """Precompile attention clip, norm, and gate kernels at model load."""
    for dtype in dtypes:
        a = torch.zeros((2, 16), device=device, dtype=dtype, requires_grad=True)
        g = torch.zeros((2, 16), device=device, dtype=dtype, requires_grad=True)
        torch.autograd.grad(fused_sigmoid_gate_mul(a, g).float().sum(), (a, g))

        for heads, dim, has_scale, has_log, transpose_12 in sorted(clip_sigs):
            x = torch.zeros((1, 2, heads, dim), device=device, dtype=dtype, requires_grad=True)
            pos = torch.arange(2, device=device).unsqueeze(0) if has_log else None
            for train_scale in (False, True) if has_scale else (False,):
                sc = (
                    torch.ones((heads, dim), device=device, dtype=dtype, requires_grad=train_scale)
                    if has_scale
                    else None
                )
                out = fused_l2_clip(
                    x, 8.0, scale=sc, position_ids=pos, log_alpha=0.1, log_n_floor=8192.0, transpose_12=transpose_12
                )
                torch.autograd.grad(out.float().sum(), (x, sc) if train_scale else (x,))

        for heads, dim in sorted(rms_sigs):
            x = torch.zeros((1, 2, heads, dim), device=device, dtype=dtype, requires_grad=True)
            out = fused_unweighted_rms_norm_transpose(x, eps=1e-6, transpose_12=True)
            torch.autograd.grad(out.float().sum(), (x,))
