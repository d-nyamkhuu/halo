"""Split-backward grouped GEMM autograd edge for side-stream EP weight-gradient overlap."""

from __future__ import annotations

from contextlib import nullcontext
from functools import cache

import torch
from torch.autograd import Function

from halo.kernels.grouped_mm import _GroupedMMFunction, grouped_mm_grads
from halo.kernels.moe_route_sort import get_cu_seqlens
from halo.kernels.quack_grouped_mm import can_run_quack_grouped_mm, resolve_cu_seqlens


@cache
def _weight_gradient_stream(device: torch.device) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


class _WeightDerivative(Function):
    """Give the weight derivative its own autograd stream and a shape-only forward edge."""

    @staticmethod
    def forward(ctx, activation, weight, offsets, cu_seqlens, ep_size):
        ctx.ep_size = ep_size
        ctx.save_for_backward(activation, offsets, cu_seqlens)
        return weight.new_empty(()).expand(activation.size(0), weight.size(-1))

    @staticmethod
    def backward(ctx, gradient):
        activation, offsets, cu_seqlens = ctx.saved_tensors
        if activation.is_cuda:
            stream = torch.cuda.current_stream(activation.device)
            activation.record_stream(stream)
            if offsets is not None:
                offsets.record_stream(stream)
            if cu_seqlens is not None:
                cu_seqlens.record_stream(stream)
        _, grad_weight = grouped_mm_grads(
            activation, None, gradient, offsets, False, True, cu_seqlens=cu_seqlens, ep_size=ctx.ep_size
        )
        return None, grad_weight, None, None, None


class _ProductDerivatives(Function):
    @staticmethod
    def forward(ctx, product, weight_edge):
        return product

    @staticmethod
    def backward(ctx, gradient):
        # On a first-order backward, the separate edge supplies the weight derivative.  When higher-order
        # derivatives are requested, keep the attached product's weight edge instead so its graph is retained.
        return gradient, None if torch.is_grad_enabled() else gradient


def grouped_mm_split_backward(mat_a, mat_b, *, offs=None, cu_seqlens=None, ep_size: int = 1):
    """Run dgrad and wgrad through independent autograd edges so CUDA can overlap their kernels safely.

    The weight edge is an ordinary autograd input rather than a manual ``.grad`` write.  Parameter hooks,
    ``autograd.grad`` and restricted-input backward therefore retain their normal semantics.
    """
    if offs is not None and offs.dtype != torch.int32:
        offs = offs.to(torch.int32)
    if cu_seqlens is None and offs is not None:
        cu_seqlens = get_cu_seqlens(offs)
        if cu_seqlens is None and can_run_quack_grouped_mm(mat_a, mat_b, offs, ep_size=ep_size):
            cu_seqlens = resolve_cu_seqlens(offs)
    product = _GroupedMMFunction.apply(mat_a, mat_b, offs, cu_seqlens, True, ep_size)
    side = _weight_gradient_stream(mat_a.device) if mat_a.is_cuda else None
    with torch.cuda.stream(side) if side is not None else nullcontext():
        # Keep the activation attached: the first derivative is returned only through ``product``, while the
        # derivative graph in ``_WeightDerivative.backward`` remains available to higher-order autograd.
        edge = _WeightDerivative.apply(mat_a, mat_b, offs, cu_seqlens, ep_size)
    return _ProductDerivatives.apply(product, edge)
