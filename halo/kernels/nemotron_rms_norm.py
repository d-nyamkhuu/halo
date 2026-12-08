"""Fused single-pass Gemma-mode RMSNorm with optional in-block residual-gradient fusion for Nemotron-H.

Replaces PyTorch's 3-kernel ``F.rms_norm`` (forward + separate ``grad_input`` and ``GammaBetaBackward`` passes) and
folds the block's backward residual addition (``dx_total = dx_norm + grad_residual``) into the same single-pass
persistent Triton backward kernel without crossing layer or gradient-checkpoint boundaries.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.hardware import device_capability, device_sm_count
from halo.kernels.triton_fast_launch import launch_triton_fast
from halo.log import report_backend


@dataclass(frozen=True)
class _ArchTuning:
    fwd_warps: int
    bwd_warps: int
    bwd_ctas_per_sm: int


# Per-(major, minor) tuning across Hopper (SM90), datacenter Blackwell (SM100/103), and workstation Blackwell (SM120),
# plus a conservative portable fallback for any other architecture.
# bwd_ctas_per_sm=2 keeps 1 balanced wave (n_regs=80 @ 8 warps = 20,480 regs/CTA -> <=3 CTAs/SM max) and halves
# the partial weight-gradient reduction buffer.
_ARCH_TUNING: dict[tuple[int, int], _ArchTuning] = {
    (9, 0): _ArchTuning(fwd_warps=8, bwd_warps=8, bwd_ctas_per_sm=2),
    (10, 0): _ArchTuning(fwd_warps=8, bwd_warps=8, bwd_ctas_per_sm=2),
    (10, 3): _ArchTuning(fwd_warps=8, bwd_warps=8, bwd_ctas_per_sm=2),
    (12, 0): _ArchTuning(fwd_warps=8, bwd_warps=8, bwd_ctas_per_sm=2),
}
_PORTABLE_TUNING = _ArchTuning(fwd_warps=8, bwd_warps=8, bwd_ctas_per_sm=2)


@functools.cache
def _cached_device_l2_bytes(index: int) -> int:
    return int(getattr(torch.cuda.get_device_properties(index), "L2_cache_size", 0) or 0)


def rms_norm_min_bytes(device: torch.device) -> int:
    """Minimum activation footprint (half the GPU's L2 cache) above which the fused single-pass Triton RMSNorm +
    residual-grad backward beats C++ ``F.rms_norm`` + ``add``. Below this threshold activations stay L2-resident and
    C++ ATen dispatch has lower host overhead."""
    if device.type != "cuda":
        return 0
    idx = torch.cuda.current_device() if device.index is None else device.index
    l2_bytes = _cached_device_l2_bytes(idx)
    return l2_bytes // 2 if l2_bytes > 0 else 0


def nemotron_norm_fusion_enabled() -> bool:
    """Resolved ``HALO_NEMOTRON_NORM_FUSION`` kill-switch (controls fused Nemotron-H block RMSNorm + backward
    residual-grad add and fused BF16 output cast in Mamba gated RMSNorm)."""
    return env_flag("HALO_NEMOTRON_NORM_FUSION", default=True)


def _arch_tuning(device: torch.device) -> _ArchTuning:
    if device.type != "cuda":
        return _PORTABLE_TUNING
    return _ARCH_TUNING.get(device_capability(device.index), _PORTABLE_TUNING)


def _warps_for_block(block: int, target_warps: int) -> int:
    if block <= 256:
        return 2
    if block <= 1024:
        return min(4, target_warps)
    return target_warps


def _device_index(device: torch.device) -> int | None:
    if device.type != "cuda":
        return None
    return torch.cuda.current_device() if device.index is None else device.index


@triton.jit(
    do_not_specialize=["n_rows"],
    do_not_specialize_on_alignment=["X", "W", "Y", "RSTD"],
)
def _nemotron_rms_norm_fwd_kernel(
    X,
    W,
    Y,
    RSTD,
    n_rows,
    eps,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    col = tl.arange(0, BLOCK)
    mask = col < WIDTH
    idx = row * WIDTH + col
    x_raw = tl.load(X + idx, mask=mask, other=0.0)
    x = x_raw.to(tl.float32)
    w = tl.load(W + col, mask=mask, other=0.0).to(tl.float32)
    eps_f = tl.cast(eps, tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + eps_f)
    y = (x * rstd * w).to(x_raw.dtype)
    tl.store(Y + idx, y, mask=mask)
    tl.store(RSTD + row, rstd)


@triton.jit(
    do_not_specialize=["n_rows", "num_progs"],
    do_not_specialize_on_alignment=["X", "W", "RSTD", "DY", "GRAD_RES", "DX", "DW_PART"],
)
def _nemotron_rms_norm_bwd_kernel(
    X,
    W,
    RSTD,
    DY,
    GRAD_RES,
    DX,
    DW_PART,
    n_rows,
    num_progs,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_GRAD_RES: tl.constexpr,
    NEED_DX: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
):
    pid = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < WIDTH
    w = tl.load(W + col, mask=mask, other=0.0).to(tl.float32)
    if COMPUTE_DW:
        dw = tl.zeros((BLOCK,), dtype=tl.float32)
    row = pid.to(tl.int64)
    while row < n_rows:
        idx = row * WIDTH + col
        dy = tl.load(DY + idx, mask=mask, other=0.0).to(tl.float32)
        x_raw = tl.load(X + idx, mask=mask, other=0.0)
        x = x_raw.to(tl.float32)
        rstd = tl.load(RSTD + row)
        xhat = x * rstd
        if COMPUTE_DW:
            dw += dy * xhat
        if NEED_DX:
            m = dy * w
            c = tl.sum(m * xhat, axis=0) / WIDTH
            dx_f = (m - xhat * c) * rstd
            if HAS_GRAD_RES:
                gr = tl.load(GRAD_RES + idx, mask=mask, other=0.0).to(tl.float32)
                dx_out = (dx_f.to(x_raw.dtype).to(tl.float32) + gr).to(x_raw.dtype)
            else:
                dx_out = dx_f.to(x_raw.dtype)
            tl.store(DX + idx, dx_out, mask=mask)
        row += num_progs
    if COMPUTE_DW:
        tl.store(DW_PART + pid.to(tl.int64) * WIDTH + col, dw, mask=mask)


class _NemotronRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        grad_box: list[torch.Tensor | None] | None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        width = orig_shape[-1]
        x_c = x.contiguous()
        w_c = weight.contiguous()
        n_rows = x_c.numel() // width
        y = torch.empty_like(x_c)
        rstd = torch.empty((n_rows,), dtype=torch.float32, device=x_c.device)
        if n_rows > 0:
            block = triton.next_power_of_2(width)
            tuning = _arch_tuning(x_c.device)
            num_warps = _warps_for_block(block, tuning.fwd_warps)
            launch_triton_fast(
                _nemotron_rms_norm_fwd_kernel,
                (n_rows,),
                (x_c.dtype, w_c.dtype, width, block, num_warps),
                (x_c, w_c, y, rstd, n_rows, float(eps), width, block),
                device_index=_device_index(x_c.device),
                kwargs={"num_warps": num_warps},
            )
        ctx.save_for_backward(x_c, w_c, rstd)
        ctx.orig_shape = orig_shape
        ctx.grad_box = grad_box
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, w_c, rstd = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        width = orig_shape[-1]
        n_rows = x_c.numel() // width
        need_dx = ctx.needs_input_grad[0]
        compute_dw = ctx.needs_input_grad[1]

        grad_res: torch.Tensor | None = None
        if ctx.grad_box is not None:
            grad_res = ctx.grad_box[0]
            ctx.grad_box[0] = None

        if n_rows == 0:
            dx = torch.empty_like(x_c).view(orig_shape) if need_dx else None
            dw = torch.zeros_like(w_c) if compute_dw else None
            return dx, dw, None, None

        dy_c = grad_out.contiguous()
        has_grad_res = False
        grad_res_c = dy_c
        extra_res: torch.Tensor | None = None
        if need_dx and grad_res is not None:
            if grad_res.dtype == x_c.dtype and grad_res.shape == orig_shape:
                grad_res_c = grad_res.contiguous()
                has_grad_res = True
            else:
                extra_res = grad_res

        dx = torch.empty_like(x_c) if need_dx else x_c
        block = triton.next_power_of_2(width)
        tuning = _arch_tuning(x_c.device)
        num_warps = _warps_for_block(block, tuning.bwd_warps)
        if x_c.is_cuda:
            num_progs = min(n_rows, max(1, tuning.bwd_ctas_per_sm * device_sm_count(x_c.device.index)))
        else:
            num_progs = min(n_rows, 4)
        dw_part = torch.empty((num_progs, width), dtype=torch.float32, device=x_c.device) if compute_dw else rstd

        launch_triton_fast(
            _nemotron_rms_norm_bwd_kernel,
            (num_progs,),
            (x_c.dtype, w_c.dtype, dy_c.dtype, width, block, has_grad_res, need_dx, compute_dw, num_warps),
            (
                x_c,
                w_c,
                rstd,
                dy_c,
                grad_res_c,
                dx,
                dw_part,
                n_rows,
                num_progs,
                width,
                block,
                has_grad_res,
                need_dx,
                compute_dw,
            ),
            device_index=_device_index(x_c.device),
            kwargs={"num_warps": num_warps},
        )
        dx_out = dx.view(orig_shape) if need_dx else None
        if dx_out is not None and extra_res is not None:
            dx_out = dx_out + extra_res
        dw_out = dw_part.sum(dim=0).to(w_c.dtype) if compute_dw else None
        return dx_out, dw_out, None, None


class _ResidualAddBridge(torch.autograd.Function):
    """Forward ``residual + mixer_out``; backward stashes ``grad_out`` in ``grad_box`` for the paired block RMSNorm
    backward to fold into ``dx`` in one kernel instead of launching a separate residual-gradient addition."""

    @staticmethod
    def forward(
        ctx,
        mixer_out: torch.Tensor,
        residual: torch.Tensor,
        grad_box: list[torch.Tensor | None],
    ) -> torch.Tensor:
        ctx.grad_box = grad_box
        return residual + mixer_out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        ctx.grad_box[0] = grad_out
        return grad_out, None, None


@torch.compiler.disable
def nemotron_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    grad_box: list[torch.Tensor | None] | None = None,
) -> torch.Tensor:
    """Single-pass Gemma-mode RMSNorm (``(x.float() * rstd * w.float()).to(x.dtype)``) with optional fused
    in-block residual-gradient addition via ``grad_box``."""
    if x.is_cuda:
        report_backend("nemotron_rms_norm", "triton")
    return _NemotronRMSNormFn.apply(x, weight, eps, grad_box)


@torch.compiler.disable
def residual_add_bridge(
    mixer_out: torch.Tensor,
    residual: torch.Tensor,
    grad_box: list[torch.Tensor | None],
) -> torch.Tensor:
    """Add ``residual + mixer_out`` and route the skip gradient into ``grad_box`` for :func:`nemotron_rms_norm`."""
    return _ResidualAddBridge.apply(mixer_out, residual, grad_box)


def warm_nemotron_rms_norm_kernels(
    width: int,
    eps: float,
    dtype: torch.dtype,
    weight_dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Pre-compile forward and backward binaries (with and without ``grad_res`` and weight grad) before timed steps."""
    for need_w in (True, False):
        for fuse_res in (True, False):
            x = torch.zeros((2, width), dtype=dtype, device=device, requires_grad=True)
            w = torch.ones((width,), dtype=weight_dtype, device=device, requires_grad=need_w)
            box: list[torch.Tensor | None] | None = [None] if fuse_res else None
            y = nemotron_rms_norm(x, w, eps, grad_box=box)
            out = residual_add_bridge(y, x, box) if fuse_res else y
            wrt = (x, w) if need_w else (x,)
            torch.autograd.grad(out.float().sum(), wrt)
