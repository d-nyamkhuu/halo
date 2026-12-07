"""Gated RMSNorm per group on Triton, forward and backward: ``weight * norm(x * silu(gate))``, each group of
``group_size`` features normalized alone, as a Mamba-2 mixer applies it before its output projection. The roundings are
the eager form's: the gated product and its statistics in fp32, the normalized value rounded to x's dtype before the
weight multiplies it. One read of x and the gate each way, where the eager form writes five intermediates."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.log import report_backend

# Rows per backward program: each sums its rows' weight gradient into one partial, which torch adds.
_ROWS_PER_PROGRAM = 64


@triton.jit(do_not_specialize=["rows"])
def _gated_norm_fwd_kernel(
    x_ptr, gate_ptr, weight_ptr, out_ptr, rstd_ptr, rows, stride_x, stride_gate, eps,
    WIDTH: tl.constexpr, GROUP: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    row, group = tl.program_id(0).to(tl.int64), tl.program_id(1)
    lane = tl.arange(0, BLOCK)
    mask = lane < GROUP
    cols = group * GROUP + lane
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
    gated = x * (gate * tl.sigmoid(gate))
    rstd = tl.rsqrt(tl.sum(gated * gated, axis=0) / GROUP + eps)
    normed = (gated * rstd).to(x_ptr.dtype.element_ty).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * WIDTH + cols, (weight * normed).to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(rstd_ptr + row * (WIDTH // GROUP) + group, rstd)


@triton.jit(do_not_specialize=["rows"])
def _gated_norm_bwd_kernel(
    x_ptr, gate_ptr, weight_ptr, rstd_ptr, grad_out_ptr, grad_x_ptr, grad_gate_ptr, grad_weight_ptr, rows, stride_x,
    stride_gate, WIDTH: tl.constexpr, GROUP: tl.constexpr, BLOCK: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    # The cast to x's dtype passes its gradient through, as autograd's does; the weight's gradient reads the rounded
    # value the forward multiplied.
    block, group = tl.program_id(0), tl.program_id(1)
    lane = tl.arange(0, BLOCK)
    in_group = lane < GROUP
    cols = group * GROUP + lane
    weight = tl.load(weight_ptr + cols, mask=in_group, other=0.0).to(tl.float32)
    grad_weight = tl.zeros((BLOCK,), dtype=tl.float32)
    for step in range(0, ROWS):
        row = block.to(tl.int64) * ROWS + step
        mask = in_group & (row < rows)
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row * (WIDTH // GROUP) + group, mask=row < rows, other=0.0)
        sigmoid = tl.sigmoid(gate)
        silu = gate * sigmoid
        gated = x * silu
        normed = gated * rstd
        grad_out = tl.load(grad_out_ptr + row * WIDTH + cols, mask=mask, other=0.0).to(tl.float32)
        grad_weight += grad_out * normed.to(x_ptr.dtype.element_ty).to(tl.float32)
        grad_normed = grad_out * weight
        grad_gated = rstd * (grad_normed - normed * (tl.sum(grad_normed * normed, axis=0) / GROUP))
        grad_x = grad_gated * silu
        grad_gate = grad_gated * x * sigmoid * (1.0 + gate * (1.0 - sigmoid))
        tl.store(grad_x_ptr + row * WIDTH + cols, grad_x.to(grad_x_ptr.dtype.element_ty), mask=mask)
        tl.store(grad_gate_ptr + row * WIDTH + cols, grad_gate.to(grad_gate_ptr.dtype.element_ty), mask=mask)
    tl.store(grad_weight_ptr + block.to(tl.int64) * WIDTH + cols, grad_weight, mask=in_group)


def _rows_of(tensor: torch.Tensor, width: int) -> torch.Tensor:
    """``tensor`` as ``[rows, width]`` with a dense last dimension, a view wherever one exists."""
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
    return tensor.reshape(-1, width)


class _GatedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float, group_size: int):
        width = x.shape[-1]
        x_rows, gate_rows = _rows_of(x, width), _rows_of(gate, width)
        rows = x_rows.shape[0]
        out = torch.empty((rows, width), dtype=torch.result_type(weight, x), device=x.device)
        rstd = torch.empty((rows, width // group_size), dtype=torch.float32, device=x.device)
        block = triton.next_power_of_2(group_size)
        _gated_norm_fwd_kernel[(rows, width // group_size)](
            x_rows, gate_rows, weight, out, rstd, rows, x_rows.stride(0), gate_rows.stride(0), eps,
            WIDTH=width, GROUP=group_size, BLOCK=block,
        )  # fmt: skip
        ctx.save_for_backward(x_rows, gate_rows, weight, rstd)
        ctx.group_size, ctx.shapes = group_size, (x.shape, gate.shape)
        return out.view(*x.shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_rows, gate_rows, weight, rstd = ctx.saved_tensors
        rows, width = x_rows.shape
        group_size = ctx.group_size
        blocks = triton.cdiv(rows, _ROWS_PER_PROGRAM)
        grad_x = torch.empty((rows, width), dtype=x_rows.dtype, device=x_rows.device)
        grad_gate = torch.empty((rows, width), dtype=gate_rows.dtype, device=x_rows.device)
        grad_weight = torch.empty((blocks, width), dtype=torch.float32, device=x_rows.device)
        _gated_norm_bwd_kernel[(blocks, width // group_size)](
            x_rows, gate_rows, weight, rstd, grad_out.reshape(rows, width).contiguous(), grad_x, grad_gate,
            grad_weight, rows, x_rows.stride(0), gate_rows.stride(0), WIDTH=width, GROUP=group_size,
            BLOCK=triton.next_power_of_2(group_size), ROWS=_ROWS_PER_PROGRAM,
        )  # fmt: skip
        x_shape, gate_shape = ctx.shapes
        return (
            grad_x.view(x_shape),
            grad_gate.view(gate_shape),
            grad_weight.sum(0).to(weight.dtype) if ctx.needs_input_grad[2] else None,
            None,
            None,
        )


# Eager under torch.compile, as the kernels are already fused.
@torch.compiler.disable
def gated_rms_norm(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float, group_size: int
) -> torch.Tensor:
    """``weight * (h * rsqrt(mean(h^2) + eps)).to(x.dtype)`` with ``h = x * silu(gate)`` in fp32 and the mean over
    each group of ``group_size`` features of the last dimension, in the dtype ``weight * x`` promotes to.
    Differentiable in ``x``, ``gate`` and ``weight``; reads a gate whose rows are strided in place."""
    width = x.shape[-1]
    if gate.shape != x.shape or weight.shape != (width,) or width % group_size:
        raise ValueError(
            f"gated_rms_norm takes x and gate of one shape and a weight over x's last dimension, split in whole groups: "
            f"x {tuple(x.shape)}, gate {tuple(gate.shape)}, weight {tuple(weight.shape)}, group_size {group_size}"
        )
    if x.is_cuda:
        report_backend("gated_rms_norm", "triton")
    return _GatedRMSNorm.apply(x, gate, weight, eps, group_size)


def warm_gated_rms_norm_kernels(
    width: int,
    group_size: int,
    eps: float,
    x_dtype: torch.dtype,
    gate_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    gate_row_stride: int,
    device: torch.device,
) -> None:
    """Compile the forward and backward for one layout: the gate read as rows ``gate_row_stride`` apart, as a slice
    of a wider projection. One call covers every row count. Rank-local."""
    x = torch.zeros((2, width), dtype=x_dtype, device=device, requires_grad=True)
    projected = torch.zeros((2, gate_row_stride), dtype=gate_dtype, device=device, requires_grad=True)
    weight = torch.ones(width, dtype=weight_dtype, device=device, requires_grad=True)
    out = gated_rms_norm(x, projected[:, :width], weight, eps, group_size)
    torch.autograd.grad(out.float().sum(), (x, projected, weight))
