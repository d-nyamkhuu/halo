"""The squared ReLU of gateless MoE experts on Triton, one pass each way: ``relu(x) ** 2`` where the eager form runs a
ReLU and a square forward and two kernels back. Bit for bit the eager form's: each output rounds once from an exact
fp32 value, as the eager square and its gradient do, a NaN propagates and a non-positive input takes a +0 gradient."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag
from halo.log import report_backend

# Elements per program.
_BLOCK = 2048


@triton.jit(do_not_specialize=["numel"], do_not_specialize_on_alignment=["x_ptr", "out_ptr"])
def _squared_relu_fwd_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK
    offs = tl.max_contiguous(tl.multiple_of(base + tl.arange(0, BLOCK), 8), BLOCK)
    if base + BLOCK <= numel:
        x = tl.maximum(tl.load(x_ptr + offs).to(tl.float32), 0.0, propagate_nan=tl.PropagateNan.ALL)
        tl.store(out_ptr + offs, (x * x).to(out_ptr.dtype.element_ty))
    else:
        mask = offs < numel
        x = tl.maximum(
            tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32), 0.0, propagate_nan=tl.PropagateNan.ALL
        )
        tl.store(out_ptr + offs, (x * x).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["numel"], do_not_specialize_on_alignment=["x_ptr", "grad_out_ptr", "grad_x_ptr"])
def _squared_relu_bwd_kernel(x_ptr, grad_out_ptr, grad_x_ptr, numel, BLOCK: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK
    offs = tl.max_contiguous(tl.multiple_of(base + tl.arange(0, BLOCK), 8), BLOCK)
    if base + BLOCK <= numel:
        x = tl.maximum(tl.load(x_ptr + offs).to(tl.float32), 0.0, propagate_nan=tl.PropagateNan.ALL)
        grad_out = tl.load(grad_out_ptr + offs).to(tl.float32)
        # ReLU's backward zeroes where its output is not positive: +0, never the -0 a negative gradient times zero gives.
        twice = (2.0 * x).to(x_ptr.dtype.element_ty).to(tl.float32)
        grad_x = tl.where(x <= 0.0, 0.0, grad_out * twice)
        tl.store(grad_x_ptr + offs, grad_x.to(grad_x_ptr.dtype.element_ty))
    else:
        mask = offs < numel
        x = tl.maximum(
            tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32), 0.0, propagate_nan=tl.PropagateNan.ALL
        )
        grad_out = tl.load(grad_out_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        # ReLU's backward zeroes where its output is not positive: +0, never the -0 a negative gradient times zero gives.
        twice = (2.0 * x).to(x_ptr.dtype.element_ty).to(tl.float32)
        grad_x = tl.where(x <= 0.0, 0.0, grad_out * twice)
        tl.store(grad_x_ptr + offs, grad_x.to(grad_x_ptr.dtype.element_ty), mask=mask)


class _SquaredReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.numel() > 0:
            _squared_relu_fwd_kernel[(triton.cdiv(x.numel(), _BLOCK),)](x, out, x.numel(), BLOCK=_BLOCK)
        ctx.save_for_backward(x)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        grad_x = torch.empty_like(x)
        if x.numel() > 0:
            _squared_relu_bwd_kernel[(triton.cdiv(x.numel(), _BLOCK),)](
                x, grad_out.contiguous(), grad_x, x.numel(), BLOCK=_BLOCK
            )
        return grad_x


def squared_relu_enabled() -> bool:
    """Whether the Triton squared-ReLU kernel is enabled on CUDA."""
    return env_flag("HALO_SQUARED_RELU", default=True)


# Eager under torch.compile, as the kernels are already fused.
@torch.compiler.disable
def squared_relu(x: torch.Tensor) -> torch.Tensor:
    """``relu(x) ** 2`` in ``x``'s dtype, differentiable. The saved input is ``x`` itself."""
    enabled = squared_relu_enabled()
    if x.is_cuda:
        report_backend("squared_relu", "triton" if enabled else "eager")
    if (x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1") and enabled:
        return _SquaredReLU.apply(x)
    return F.relu(x).square()
