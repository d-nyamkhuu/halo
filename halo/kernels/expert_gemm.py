"""Grouped GEMM for MoE expert FFNs, by quantization format: bf16 (the production path), or a block-scaled format on
the fake-quant oracle or the native DeepGEMM kernels."""

from __future__ import annotations

import torch

from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.grouped_mm_split import grouped_mm_split_backward
from halo.kernels.lowp.deepgemm import deepgemm_grouped_gemm
from halo.kernels.lowp.quantization import cached_fake_quant, fake_quant
from halo.kernels.lowp.spec import LOWP_RECIPES, LowpSpec


def expert_gemm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    *,
    offs: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    lowp: LowpSpec | None = None,
    weight_cacheable: bool = True,
    overlap_weight_grad: bool = False,
    ep_size: int = 1,
) -> torch.Tensor:
    """``[total_tokens, K]`` activations stacked by expert times ``[num_experts, K, N]`` weights, bf16 without a
    ``lowp``. ``weight_cacheable`` is False for FSDP2-managed weights, as FSDP2 pins the unsharded param's version counter and a cache keyed on it
    would serve the step-0 quantization forever."""
    if lowp is None or not lowp.enabled:
        if overlap_weight_grad and torch.is_grad_enabled() and mat_a.requires_grad and mat_b.requires_grad:
            return grouped_mm_split_backward(mat_a, mat_b, offs=offs, cu_seqlens=cu_seqlens, ep_size=ep_size)
        return grouped_mm(mat_a, mat_b, offs=offs, cu_seqlens=cu_seqlens, ep_size=ep_size)
    if lowp.native:
        return deepgemm_grouped_gemm(mat_a, mat_b, offs=offs, lowp=lowp, weight_cacheable=weight_cacheable)
    quant_format = LOWP_RECIPES[lowp.precision].quant_format
    quantize_weight = cached_fake_quant if weight_cacheable else fake_quant
    # mat_b is [E, K, N]: the contraction is axis 1.
    return grouped_mm(
        fake_quant(mat_a, quant_format, axis=-1),
        quantize_weight(mat_b, quant_format, axis=1),
        offs=offs,
        cu_seqlens=cu_seqlens,
        ep_size=ep_size,
    )
