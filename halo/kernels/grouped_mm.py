"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``), int32 offsets, and QuACK dispatch."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.kernels.moe_route_sort import get_cu_seqlens
from halo.kernels.quack_grouped_mm import (
    can_run_quack_grouped_mm,
    quack_grouped_mm_2d2d,
    quack_grouped_mm_2d3d,
    resolve_cu_seqlens,
)
from halo.log import report_backend


def _report_torch_backend() -> None:
    report_backend("grouped_mm", "torch")


def dispatch_grouped_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs: torch.Tensor | None,
    *,
    cu_seqlens: torch.Tensor | None = None,
    ep_size: int = 1,
) -> torch.Tensor:
    if can_run_quack_grouped_mm(mat_a, mat_b, offs, ep_size=ep_size):
        if mat_b.ndim == 3:
            return quack_grouped_mm_2d3d(mat_a, mat_b, offs, cu_seqlens=cu_seqlens, ep_size=ep_size)
        return quack_grouped_mm_2d2d(mat_a, mat_b, offs, cu_seqlens=cu_seqlens, ep_size=ep_size)
    _report_torch_backend()
    return F.grouped_mm(mat_a, mat_b, offs=offs)


_dispatch_grouped_mm = dispatch_grouped_mm


# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128


def _materialize_grad_output(grad_output: torch.Tensor) -> torch.Tensor:
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            return torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        return grad_output.contiguous()
    return grad_output


def grouped_mm_grads(
    mat_a,
    mat_b,
    grad_output,
    offs,
    needs_a: bool,
    needs_b: bool,
    *,
    cu_seqlens: torch.Tensor | None = None,
    ep_size: int = 1,
):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    grad_output = _materialize_grad_output(grad_output)
    grad_a = (
        _dispatch_grouped_mm(grad_output, mat_b.transpose(-2, -1), offs, cu_seqlens=cu_seqlens, ep_size=ep_size)
        if needs_a
        else None
    )
    grad_b = (
        _dispatch_grouped_mm(mat_a.transpose(-2, -1), grad_output, offs, cu_seqlens=cu_seqlens, ep_size=ep_size)
        if needs_b
        else None
    )
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs, cu_seqlens, split_weight, ep_size):
        if offs is not None and offs.dtype != torch.int32:
            offs = offs.to(torch.int32)
        if cu_seqlens is None and offs is not None:
            cu_seqlens = get_cu_seqlens(offs)
            if cu_seqlens is None and can_run_quack_grouped_mm(mat_a, mat_b, offs, ep_size=ep_size):
                cu_seqlens = resolve_cu_seqlens(offs)
        ctx.split_weight = split_weight
        ctx.ep_size = ep_size
        ctx.save_for_backward(
            mat_a if ctx.needs_input_grad[1] else None,
            mat_b if ctx.needs_input_grad[0] else None,
            offs,
            cu_seqlens,
        )
        return _dispatch_grouped_mm(mat_a, mat_b, offs, cu_seqlens=cu_seqlens, ep_size=ep_size)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs, cu_seqlens = ctx.saved_tensors
        needs_weight = ctx.needs_input_grad[1] and (not ctx.split_weight or torch.is_grad_enabled())
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a,
            mat_b,
            grad_output,
            offs,
            ctx.needs_input_grad[0],
            needs_weight,
            cu_seqlens=cu_seqlens,
            ep_size=ctx.ep_size,
        )
        return grad_mat_a, grad_mat_b, None, None, None, None


def grouped_mm(mat_a, mat_b, *, offs=None, cu_seqlens=None, ep_size: int = 1):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs, cu_seqlens, False, ep_size)
