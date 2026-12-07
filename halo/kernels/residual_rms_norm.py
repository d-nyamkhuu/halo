"""Fused residual-add + RMSNorm Triton kernels (GPT-OSS ``add_rms_norm``)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

import halo.hardware as _hardware
from halo.env import env_flag

try:
    from halo.kernels.triton_fast_launch import launch_triton_fast
except ImportError:

    def launch_triton_fast(jit_fn, grid, _cache_key, args, *, device_index, kwargs=None):
        jit_fn[grid](*args, **(kwargs or {}))


_FP_NO_FUSION = {"enable_fp_fusion": False}
_BWD_KWARGS = {"num_warps": 8, "enable_fp_fusion": False}


def residual_rms_norm_enabled() -> bool:
    """Whether fused residual-add + RMSNorm is enabled (default on)."""
    return env_flag("HALO_RESIDUAL_RMS_NORM", True)


@triton.jit(do_not_specialize_on_alignment=["R", "D", "W", "S", "Y", "RSTD"])
def _add_rms_norm_fwd(R, D, W, S, Y, RSTD, width: tl.constexpr, eps: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    mask = col < width
    idx = row * width + col
    r = tl.load(R + idx, mask, other=0)
    d = tl.load(D + idx, mask, other=0)
    s = r + d
    tl.store(S + idx, s, mask)
    sf = s.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(sf * sf, axis=0) / width + eps)
    w = tl.load(W + col, mask, other=0).to(tl.float32)
    tl.store(Y + idx, (sf * rstd * w).to(s.dtype), mask)
    tl.store(RSTD + row, rstd)


@triton.jit(
    do_not_specialize=["n_rows"], do_not_specialize_on_alignment=["S", "W", "RSTD", "DY", "DS_IN", "DX", "DW_PART"]
)
def _add_rms_norm_bwd(
    S,
    W,
    RSTD,
    DY,
    DS_IN,
    DX,
    DW_PART,
    n_rows,
    width: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_PROGS: tl.constexpr,
    HAS_DS_IN: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DW: tl.constexpr,
):
    pid = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < width
    w = tl.load(W + col, mask, other=0).to(tl.float32)
    dw = tl.zeros((BLOCK,), dtype=tl.float32)
    row = pid.to(tl.int64)
    while row < n_rows:
        idx = row * width + col
        s_raw = tl.load(S + idx, mask, other=0)
        s = s_raw.to(tl.float32)
        dy = tl.load(DY + idx, mask, other=0).to(tl.float32)
        rstd = tl.load(RSTD + row)
        xhat = s * rstd
        if NEED_DW:
            dw += dy * xhat
        if NEED_DX:
            m = dy * w
            c = tl.sum(m * xhat, axis=0) / width
            dx = (m - xhat * c) * rstd
            if HAS_DS_IN:
                dx = dx + tl.load(DS_IN + idx, mask, other=0).to(tl.float32)
            tl.store(DX + idx, dx.to(s_raw.dtype), mask)
        row += NUM_PROGS
    if NEED_DW:
        tl.store(DW_PART + pid.to(tl.int64) * width + col, dw, mask)


class _AddRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float):
        width = residual.shape[-1]
        residual_c = residual.contiguous()
        delta_c = delta.contiguous()
        weight_c = weight.contiguous()
        s = torch.empty_like(residual_c)
        y = torch.empty_like(residual_c)
        n_rows = residual_c.numel() // width
        rstd = torch.empty((n_rows,), dtype=torch.float32, device=residual_c.device)
        if n_rows:
            block = triton.next_power_of_2(width)
            launch_triton_fast(
                _add_rms_norm_fwd,
                (n_rows,),
                (residual_c.dtype, delta_c.dtype, weight_c.dtype, width, eps),
                (residual_c, delta_c, weight_c, s, y, rstd, width, eps, block),
                device_index=residual_c.device.index,
                kwargs=_FP_NO_FUSION,
            )
        ctx.save_for_backward(s, weight_c, rstd)
        return y, s

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor | None, grad_s: torch.Tensor | None):
        s, weight, rstd = ctx.saved_tensors
        needs_r, needs_d, needs_w = ctx.needs_input_grad[:3]
        needs_x = needs_r or needs_d
        if grad_y is None:
            dx = grad_s if needs_x else None
            dw = torch.zeros_like(weight) if needs_w else None
            return (dx if needs_r else None), (dx if needs_d else None), dw, None
        width = s.shape[-1]
        n_rows = s.numel() // width
        if n_rows == 0:
            dx = torch.empty_like(s) if needs_x else None
            dw = torch.zeros_like(weight) if needs_w else None
            return (dx if needs_r else None), (dx if needs_d else None), dw, None
        grad_y_c = grad_y.contiguous()
        has_ds = grad_s is not None
        grad_s_c = grad_s.contiguous() if has_ds else grad_y_c
        dx = torch.empty_like(s) if needs_x else s
        dev = torch.cuda.current_device() if s.device.index is None else s.device.index
        num_progs = 2 * _hardware.device_sm_count(dev)
        dw_part = torch.empty((num_progs, width), dtype=torch.float32, device=s.device) if needs_w else weight
        block = triton.next_power_of_2(width)
        launch_triton_fast(
            _add_rms_norm_bwd,
            (num_progs,),
            (
                s.dtype,
                weight.dtype,
                grad_y_c.dtype,
                grad_s_c.dtype,
                dw_part.dtype,
                width,
                num_progs,
                has_ds,
                needs_x,
                needs_w,
            ),
            (
                s,
                weight,
                rstd,
                grad_y_c,
                grad_s_c,
                dx,
                dw_part,
                n_rows,
                width,
                block,
                num_progs,
                has_ds,
                needs_x,
                needs_w,
            ),
            device_index=dev,
            kwargs=_BWD_KWARGS,
        )
        dw = dw_part.sum(dim=0).to(weight.dtype) if needs_w else None
        return (dx if needs_r else None), (dx if needs_d else None), dw, None


def add_rms_norm(
    residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``s = residual + delta`` in activation dtype and ``y = rms_norm(s, weight, eps)`` in fp32."""
    if (
        residual.is_cuda
        and residual.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and residual_rms_norm_enabled()
    ):
        return _AddRMSNorm.apply(residual, delta, weight, eps)
    s = residual + delta
    y = F.rms_norm(s, (s.shape[-1],), weight, eps)
    return y, s
