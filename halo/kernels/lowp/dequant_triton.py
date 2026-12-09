"""Fused Triton dequantization of a block-scaled expert bank (NVFP4 or MXFP8) to bf16: one kernel reads the packed
weights and their block scales once and writes the bf16 weights, bit-identical to the eager
:func:`~halo.kernels.lowp.quantization.dequantize`."""

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.lowp.fake_quant_triton import mul_rn, pow2
from halo.kernels.lowp.quantization import E8M0_BIAS, E8M0_NAN

# Output elements per program: a multiple of both formats' block sizes (16, 32) that divides 2304 and 4608.
FUSED_DEQUANT_BLOCK = 256
# A kernel reads a module-level value only as a constexpr.
_E8M0_BIAS = tl.constexpr(E8M0_BIAS)
_E8M0_NAN = tl.constexpr(E8M0_NAN)


def frozen_bank_fast_enabled() -> bool:
    """Enable vectorized multi-row frozen-bank dequant, zero-token skip, recompute reuse, and QuACK dispatch on
    frozen-quantized-expert models (Inkling-2-Small, Muse Spark via ``EPFrozenBankMixin``; no effect on bf16 models)."""
    return env_flag("HALO_FROZEN_BANK_FAST", default=True)


@triton.jit
def _e2m1(code):
    """fp32 value of each e2m1 code (bit 3 the sign): 0, 0.5, 1, 1.5, 2, 3, 4, 6; code 8 is -0.0."""
    magnitude = code & 7
    mag_bits = tl.where(magnitude <= 1, magnitude * 0x3F000000, (magnitude << 22) + 0x3F000000)
    sign_bits = tl.where((code & 8) != 0, -2147483648, 0)
    return (sign_bits | mag_bits).to(tl.float32, bitcast=True)


# One binary per ``K``: a one-expert slice hands in a 1-row count or a global scale off 16-byte alignment, and
# neither compiles another. ``rows_per_expert > 0`` skips zero-token experts via ``offs_ptr`` without host sync.
@triton.jit(
    do_not_specialize=["total_rows", "rows_per_scale", "rows_per_expert"],
    do_not_specialize_on_alignment=["global_ptr", "offs_ptr"],
)
def _nvfp4_bank_kernel(
    data_ptr,
    scales_ptr,
    global_ptr,
    out_ptr,
    offs_ptr,
    total_rows,
    rows_per_scale,
    rows_per_expert,
    K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Rows ``[r0, r0 + BLOCK_R)`` of ``[E * N, K]`` across all ``K`` columns: low nibble first, a fp8 scale per 16
    elements times the fp32 global scale of the row's group (``rows_per_scale`` rows each, contiguous ``[E, G]``),
    as eager multiplies them."""
    r0 = tl.program_id(0).to(tl.int64) * BLOCK_R
    if rows_per_expert > 0:
        expert = r0 // rows_per_expert
        start = 0 if expert == 0 else tl.load(offs_ptr + expert - 1)
        end = tl.load(offs_ptr + expert)
        if end <= start:
            return
    rows = r0 + tl.arange(0, BLOCK_R)
    rmask = rows < total_rows
    gscale = tl.load(global_ptr + rows // rows_per_scale, mask=rmask, other=0.0)
    col_p = tl.arange(0, BLOCK_K // 2)
    col_s = tl.arange(0, BLOCK_K // 16)
    col_o = tl.arange(0, BLOCK_K)
    for col0 in range(0, K, BLOCK_K):
        packed = tl.load(
            data_ptr + rows[:, None] * (K // 2) + (col0 // 2 + col_p)[None, :],
            mask=rmask[:, None],
            other=0,
        ).to(tl.int32)
        elements = tl.reshape(tl.join(_e2m1(packed & 0x0F), _e2m1(packed >> 4)), [BLOCK_R, BLOCK_K // 16, 16])
        scales = tl.load(
            scales_ptr + rows[:, None] * (K // 16) + (col0 // 16 + col_s)[None, :],
            mask=rmask[:, None],
            other=0.0,
        ).to(tl.float32)
        scales = mul_rn(scales, gscale[:, None])
        out = tl.reshape(mul_rn(elements, scales[:, :, None]), [BLOCK_R, BLOCK_K])
        tl.store(out_ptr + rows[:, None] * K + (col0 + col_o)[None, :], out.to(tl.bfloat16), mask=rmask[:, None])


# A one-expert slice's scales start at a multiple of 8 bytes, off 16-byte alignment at an odd row count.
@triton.jit(
    do_not_specialize=["total_rows", "rows_per_expert"],
    do_not_specialize_on_alignment=["scales_ptr", "offs_ptr"],
)
def _mxfp8_bank_kernel(
    data_ptr,
    scales_ptr,
    out_ptr,
    offs_ptr,
    total_rows,
    rows_per_expert,
    K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Rows ``[r0, r0 + BLOCK_R)`` of ``[E * N, K]``: e4m3 elements times an e8m0 power-of-two scale per 32, NaN for
    code 255."""
    r0 = tl.program_id(0).to(tl.int64) * BLOCK_R
    if rows_per_expert > 0:
        expert = r0 // rows_per_expert
        start = 0 if expert == 0 else tl.load(offs_ptr + expert - 1)
        end = tl.load(offs_ptr + expert)
        if end <= start:
            return
    rows = r0 + tl.arange(0, BLOCK_R)
    rmask = rows < total_rows
    col_o = tl.arange(0, BLOCK_K)
    col_s = tl.arange(0, BLOCK_K // 32)
    for col0 in range(0, K, BLOCK_K):
        elements = tl.load(
            data_ptr + rows[:, None] * K + (col0 + col_o)[None, :],
            mask=rmask[:, None],
            other=0.0,
        ).to(tl.float32)
        codes = tl.load(
            scales_ptr + rows[:, None] * (K // 32) + (col0 // 32 + col_s)[None, :],
            mask=rmask[:, None],
            other=0,
        ).to(tl.int32)
        scales = tl.where(codes == _E8M0_NAN, float("nan"), pow2(codes - _E8M0_BIAS))
        out = tl.reshape(
            mul_rn(tl.reshape(elements, [BLOCK_R, BLOCK_K // 32, 32]), scales[:, :, None]),
            [BLOCK_R, BLOCK_K],
        )
        tl.store(out_ptr + rows[:, None] * K + (col0 + col_o)[None, :], out.to(tl.bfloat16), mask=rmask[:, None])


def supports_fused_dequant(data: torch.Tensor, in_features: int) -> bool:
    """Whether :func:`dequantize_bank_triton` takes a bank of packed ``data`` and ``in_features`` (``K``) columns:
    on CUDA, at ``K`` a multiple of :data:`FUSED_DEQUANT_BLOCK`."""
    return data.is_cuda and in_features % FUSED_DEQUANT_BLOCK == 0


def dequantize_bank_triton(
    data: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    quant_format: str,
    *,
    offs: torch.Tensor | None = None,
) -> torch.Tensor:
    """bf16 ``[E, N, K]`` of a bank's contiguous CUDA ``data`` (``[E, N, K/2]`` nibbles or ``[E, N, K]`` e4m3) and
    ``scales`` (one per block along ``K``); NVFP4 takes its ``global_scale``, ``[E]`` or ``[E, G]`` over ``G`` equal
    row groups. When ``HALO_FROZEN_BANK_FAST=1``, uses vectorized multi-row tiles and skips zero-token experts via
    int32 ``offs`` without host sync. Raises off :func:`supports_fused_dequant`."""
    num_experts, rows_per_expert = data.shape[:2]
    in_features = data.shape[2] * (2 if quant_format == "nvfp4" else 1)
    if not supports_fused_dequant(data, in_features):
        raise ValueError(
            f"the fused dequant takes a CUDA bank at K a multiple of {FUSED_DEQUANT_BLOCK}, got K={in_features} on "
            f"{data.device}"
        )
    # Skipped zero-token experts (when offs is given) are left uninitialized in torch.empty; only feed grouped GEMM
    # consumers that skip M == 0 groups, never reductions over experts.
    out = torch.empty((num_experts, rows_per_expert, in_features), dtype=torch.bfloat16, device=data.device)
    total_rows = num_experts * rows_per_expert
    fast = frozen_bank_fast_enabled()
    if fast:
        block_k = 512 if in_features % 512 == 0 else FUSED_DEQUANT_BLOCK
        if quant_format == "nvfp4":
            block_r = 4
            num_warps = 8 if block_k >= 512 else 4
        else:
            block_r = 4 if block_k >= 512 else 8
            num_warps = 8
        skip_rows = rows_per_expert if (offs is not None and rows_per_expert % block_r == 0) else 0
    else:
        block_k = FUSED_DEQUANT_BLOCK
        block_r = 1
        num_warps = 4
        skip_rows = 0
    # Always pass an int32 pointer so ``offs=None`` and ``offs!=None`` share the single warmed binary.
    offs_arg = (
        offs.to(torch.int32).contiguous() if skip_rows > 0 else torch.empty(0, dtype=torch.int32, device=data.device)
    )
    grid = (triton.cdiv(total_rows, block_r),)
    if quant_format == "nvfp4":
        scale_groups = global_scale.shape[1] if global_scale.dim() == 2 else 1
        _nvfp4_bank_kernel[grid](
            data.contiguous(),
            scales.contiguous(),
            global_scale.float().contiguous(),
            out,
            offs_arg,
            total_rows,
            rows_per_expert // scale_groups,
            skip_rows,
            K=in_features,
            BLOCK_R=block_r,
            BLOCK_K=block_k,
            num_warps=num_warps,
        )
    else:
        _mxfp8_bank_kernel[grid](
            data.contiguous(),
            scales.contiguous(),
            out,
            offs_arg,
            total_rows,
            skip_rows,
            K=in_features,
            BLOCK_R=block_r,
            BLOCK_K=block_k,
            num_warps=num_warps,
        )
    return out
