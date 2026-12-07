"""Matmuls with an fp32 (or wider) result that keep half-precision CUDA inputs on the tensor cores."""

import torch
import torch.nn.functional as F

from halo.env import env_flag
from halo.log import report_backend

# Dtypes whose CUDA GEMM runs on the tensor cores and can return an fp32 result.
_TENSOR_CORE_DTYPES = (torch.float16, torch.bfloat16)
# A bf16 GEMM runs 4-9x slower when either dimension of its second operand is off a multiple of this; fp32 is flat.
GEMM_ALIGNMENT = 8
# Below this token count the 3-slice split overhead can outweigh SIMT SGEMM savings.
_TC_SPLIT_MIN_ROWS = 64


def gemm_dtype(t: torch.Tensor) -> torch.dtype:
    """``t``'s half dtype on CUDA, where the tensor cores accumulate in fp32, and fp32 otherwise. Half operands are
    never upcast there, as under the pinned ``highest`` fp32 matmul precision they would run on the CUDA cores."""
    return t.dtype if t.is_cuda and t.dtype in _TENSOR_CORE_DTYPES else torch.float32


def wide_dtype(dtype: torch.dtype) -> torch.dtype:
    """What an fp32-result matmul of ``dtype`` operands returns."""
    return torch.promote_types(dtype, torch.float32)


def to_autocast_dtype(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Autocast casts SDPA's inputs, fp64 excepted; a kernel calling ``out_dtype`` matmuls or running with autocast off
    is outside its reach."""
    device_type = tensors[0].device.type
    if not torch.is_autocast_enabled(device_type):
        return tensors
    dtype = torch.get_autocast_dtype(device_type)
    return tuple(t if t.dtype == torch.float64 else t.to(dtype) for t in tensors)


def bmm_fp32(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """``a @ b`` per batch entry at a width of at least fp32, or ``out += a @ b`` into such an ``out``, which a half CUDA
    GEMM accumulates itself. ``out_dtype`` has no derivative and no CPU kernel; a caller needing gradients wraps this
    itself."""
    wide = wide_dtype(a.dtype)
    if gemm_dtype(a) != torch.float32:
        if out is None:
            return torch.bmm(a, b, out_dtype=wide)
        return torch.baddbmm(out, a, b, out_dtype=wide, out=out)
    product = torch.bmm(a.to(wide), b.to(wide))
    return product if out is None else out.add_(product)


def mm_fp32(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """``a @ b`` as fp32, or ``out += a @ b`` into an fp32 ``out``. With a half-precision CUDA ``b`` both operands take
    its dtype and the tensor-core GEMM accumulates in fp32, so neither product nor sum rounds to half precision."""
    dtype = gemm_dtype(b)
    if dtype != torch.float32:
        a = a.to(dtype)
        if out is None:
            return torch.mm(a, b, out_dtype=torch.float32)
        return torch.addmm(out, a, b, out_dtype=torch.float32, out=out)
    product = a.float() @ b.float()
    return product if out is None else out.add_(product)


def fp32_linear_tc_split_enabled() -> bool:
    """Resolved ``HALO_FP32_LINEAR_TC_SPLIT`` flag (default on)."""
    return env_flag("HALO_FP32_LINEAR_TC_SPLIT", default=True)


def _report_tc_split() -> None:
    report_backend("linear_fp32", "tc_split")


def _can_tc_split(x_2d: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        fp32_linear_tc_split_enabled()
        and x_2d.is_cuda
        and x_2d.dtype == torch.bfloat16
        and weight.dtype in (torch.bfloat16, torch.float32)
        and x_2d.shape[0] >= _TC_SPLIT_MIN_ROWS
        and x_2d.shape[1] % GEMM_ALIGNMENT == 0
        and weight.shape[0] % GEMM_ALIGNMENT == 0
    )


def _bf16_split3_rows(t: torch.Tensor) -> torch.Tensor:
    """Split an fp32 2D tensor ``[R, C]`` into three stacked bf16 slices ``[3*R, C]`` covering all 24 mantissa bits."""
    hi = t.to(torch.bfloat16)
    r1 = t - hi.float()
    mid = r1.to(torch.bfloat16)
    lo = (r1 - mid.float()).to(torch.bfloat16)
    return torch.cat((hi, mid, lo), dim=0)


def _bf16_split3_cols(t: torch.Tensor) -> torch.Tensor:
    """Split an fp32 2D tensor ``[R, C]`` into three column-concatenated bf16 slices ``[R, 3*C]``."""
    hi = t.to(torch.bfloat16)
    r1 = t - hi.float()
    mid = r1.to(torch.bfloat16)
    lo = (r1 - mid.float()).to(torch.bfloat16)
    return torch.cat((hi, mid, lo), dim=1)


class _LinearFp32(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        ctx.bias_dtype = None if bias is None else bias.dtype
        x_2d = x.reshape(-1, x.shape[-1])
        with torch.autocast(x.device.type, enabled=False):
            if _can_tc_split(x_2d, weight):
                _report_tc_split()
                n_rows = x_2d.shape[0]
                out_features = weight.shape[0]
                x_c = x_2d.contiguous()
                if weight.dtype == torch.bfloat16:
                    out = torch.mm(x_c, weight.t(), out_dtype=torch.float32)
                else:
                    w_pack = _bf16_split3_rows(weight)
                    out = torch.mm(x_c, w_pack.t(), out_dtype=torch.float32).view(n_rows, 3, out_features).sum(dim=1)
                if bias is not None:
                    out = out + bias.float()
                return out.view(*x.shape[:-1], out_features)
            return F.linear(x.float(), weight.float(), None if bias is None else bias.float())

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        # The eager form's fp32 products, so each gradient rounds once, to its input's dtype.
        x, weight = ctx.saved_tensors
        grad_2d = grad.reshape(-1, grad.shape[-1])
        x_2d = x.reshape(-1, x.shape[-1])
        grad_x = grad_weight = grad_bias = None
        use_tc = _can_tc_split(x_2d, weight)
        with torch.autocast(grad.device.type, enabled=False):
            if ctx.needs_input_grad[0]:
                if use_tc:
                    grad_f = grad_2d.float()
                    g_hi = grad_f.to(torch.bfloat16)
                    g_lo = (grad_f - g_hi.float()).to(torch.bfloat16)
                    if weight.dtype == torch.bfloat16:
                        dx = torch.mm(g_hi, weight, out_dtype=torch.float32)
                        torch.addmm(dx, g_lo, weight, out_dtype=torch.float32, out=dx)
                    else:
                        w_hi = weight.to(torch.bfloat16)
                        w_mid = (weight - w_hi.float()).to(torch.bfloat16)
                        g_cat = torch.cat((g_hi, g_hi, g_lo), dim=1)
                        w_cat = torch.cat((w_hi, w_mid, w_hi), dim=0)
                        dx = torch.mm(g_cat, w_cat, out_dtype=torch.float32)
                    grad_x = dx.to(x.dtype).view(x.shape)
                else:
                    grad_x = (grad_2d @ weight.float()).to(x.dtype).view(x.shape)
            if ctx.needs_input_grad[1]:
                if use_tc:
                    out_features, in_features = weight.shape
                    g_pack = _bf16_split3_cols(grad_2d.float())
                    dw3 = torch.mm(g_pack.t(), x_2d.contiguous(), out_dtype=torch.float32)
                    grad_weight = dw3.view(3, out_features, in_features).sum(dim=0).to(weight.dtype)
                else:
                    grad_weight = (grad_2d.t() @ x_2d.float()).to(weight.dtype)
            if ctx.bias_dtype is not None and ctx.needs_input_grad[2]:
                grad_bias = grad_2d.sum(dim=0).to(ctx.bias_dtype)
        return grad_x, grad_weight, grad_bias


def linear_fp32(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """Use the fp32 linear projection for routing and retain its operands at their original precision for backward."""
    return _LinearFp32.apply(x, weight, bias)
