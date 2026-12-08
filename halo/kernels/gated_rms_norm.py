"""Gated RMSNorm per group on Triton, forward and backward: ``weight * norm(x * silu(gate))``, each group of
``group_size`` features normalized alone, as a Mamba-2 mixer applies it before its output projection. The roundings are
the eager form's: the gated product and its statistics in fp32, the normalized value rounded to x's dtype before the
weight multiplies it. One read of x and the gate each way, where the eager form writes five intermediates."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.hardware import device_capability, device_sm_count
from halo.kernels.triton_fast_launch import launch_triton_fast
from halo.log import report_backend

# Default rows per backward program (CPU/interpret fallback and test-overridable tiling knob).
_DEFAULT_ROWS_PER_PROGRAM = 64
_ROWS_PER_PROGRAM = _DEFAULT_ROWS_PER_PROGRAM

# Per-(major, minor) target CTAs per SM for the persistent backward grid across Hopper (SM90),
# datacenter Blackwell (SM100/103), and workstation Blackwell (SM120), plus a portable fallback.
_BWD_CTAS_PER_SM_BY_CAP: dict[tuple[int, int], int] = {
    (9, 0): 4,
    (10, 0): 4,
    (10, 3): 4,
    (12, 0): 4,
}
_PORTABLE_BWD_CTAS_PER_SM = 4


def _bwd_num_blocks(rows: int, num_groups: int, device: torch.device) -> int:
    """Choose the persistent row-program count along dim 0 so small batches saturate SMs while large batches keep the
    partial weight-gradient buffer small. Respects test overrides of ``_ROWS_PER_PROGRAM``."""
    if rows <= 0:
        return 0
    if device.type != "cuda" or _ROWS_PER_PROGRAM != _DEFAULT_ROWS_PER_PROGRAM:
        return triton.cdiv(rows, _ROWS_PER_PROGRAM)
    ctas_per_sm = _BWD_CTAS_PER_SM_BY_CAP.get(device_capability(device.index), _PORTABLE_BWD_CTAS_PER_SM)
    target_ctas = ctas_per_sm * device_sm_count(device.index)
    target_blocks = max(1, triton.cdiv(target_ctas, max(1, num_groups)))
    return min(rows, target_blocks)


@triton.jit(
    do_not_specialize=["rows"],
    do_not_specialize_on_alignment=["x_ptr", "gate_ptr", "weight_ptr", "out_ptr", "rstd_ptr"],
)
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


@triton.jit(
    do_not_specialize=["rows", "num_blocks"],
    do_not_specialize_on_alignment=[
        "x_ptr",
        "gate_ptr",
        "weight_ptr",
        "rstd_ptr",
        "grad_out_ptr",
        "grad_x_ptr",
        "grad_gate_ptr",
        "grad_weight_ptr",
    ],
)
def _gated_norm_bwd_kernel(
    x_ptr, gate_ptr, weight_ptr, rstd_ptr, grad_out_ptr, grad_x_ptr, grad_gate_ptr, grad_weight_ptr, rows, num_blocks,
    stride_x, stride_gate, WIDTH: tl.constexpr, GROUP: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    # The cast to x's dtype passes its gradient through, as autograd's does; the weight's gradient reads the rounded
    # value the forward multiplied.
    block, group = tl.program_id(0), tl.program_id(1)
    lane = tl.arange(0, BLOCK)
    in_group = lane < GROUP
    cols = group * GROUP + lane
    weight = tl.load(weight_ptr + cols, mask=in_group, other=0.0).to(tl.float32)
    grad_weight = tl.zeros((BLOCK,), dtype=tl.float32)
    row = block.to(tl.int64)
    while row < rows:
        x = tl.load(x_ptr + row * stride_x + cols, mask=in_group, other=0.0).to(tl.float32)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=in_group, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row * (WIDTH // GROUP) + group)
        sigmoid = tl.sigmoid(gate)
        silu = gate * sigmoid
        gated = x * silu
        normed = gated * rstd
        grad_out = tl.load(grad_out_ptr + row * WIDTH + cols, mask=in_group, other=0.0).to(tl.float32)
        grad_weight += grad_out * normed.to(x_ptr.dtype.element_ty).to(tl.float32)
        grad_normed = grad_out * weight
        grad_gated = rstd * (grad_normed - normed * (tl.sum(grad_normed * normed, axis=0) / GROUP))
        grad_x = grad_gated * silu
        grad_gate = grad_gated * x * sigmoid * (1.0 + gate * (1.0 - sigmoid))
        tl.store(grad_x_ptr + row * WIDTH + cols, grad_x.to(grad_x_ptr.dtype.element_ty), mask=in_group)
        tl.store(grad_gate_ptr + row * WIDTH + cols, grad_gate.to(grad_gate_ptr.dtype.element_ty), mask=in_group)
        row += num_blocks
    tl.store(grad_weight_ptr + block.to(tl.int64) * WIDTH + cols, grad_weight, mask=in_group)


def _rows_of(tensor: torch.Tensor, width: int) -> torch.Tensor:
    """``tensor`` as ``[rows, width]`` with a dense last dimension, a view wherever one exists."""
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
    return tensor.reshape(-1, width)


class _GatedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        gate: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        group_size: int,
        out_dtype: torch.dtype | None,
    ):
        width = x.shape[-1]
        x_rows, gate_rows = _rows_of(x, width), _rows_of(gate, width)
        rows = x_rows.shape[0]
        resolved_out_dtype = torch.result_type(weight, x) if out_dtype is None else out_dtype
        out = torch.empty((rows, width), dtype=resolved_out_dtype, device=x.device)
        rstd = torch.empty((rows, width // group_size), dtype=torch.float32, device=x.device)
        if rows > 0:
            block = triton.next_power_of_2(group_size)
            dev_idx = (
                (torch.cuda.current_device() if x.device.index is None else x.device.index) if x.is_cuda else None
            )
            launch_triton_fast(
                _gated_norm_fwd_kernel,
                (rows, width // group_size),
                (x_rows.dtype, gate_rows.dtype, weight.dtype, resolved_out_dtype, width, group_size, block),
                (
                    x_rows,
                    gate_rows,
                    weight,
                    out,
                    rstd,
                    rows,
                    x_rows.stride(0),
                    gate_rows.stride(0),
                    eps,
                    width,
                    group_size,
                    block,
                ),
                device_index=dev_idx,
            )
        ctx.save_for_backward(x_rows, gate_rows, weight, rstd)
        ctx.group_size, ctx.shapes = group_size, (x.shape, gate.shape)
        return out.view(*x.shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_rows, gate_rows, weight, rstd = ctx.saved_tensors
        rows, width = x_rows.shape
        group_size = ctx.group_size
        num_groups = width // group_size
        grad_x = torch.empty((rows, width), dtype=x_rows.dtype, device=x_rows.device)
        grad_gate = torch.empty((rows, width), dtype=gate_rows.dtype, device=x_rows.device)
        if rows > 0:
            blocks = _bwd_num_blocks(rows, num_groups, x_rows.device)
            grad_weight_part = torch.empty((blocks, width), dtype=torch.float32, device=x_rows.device)
            grad_out_c = grad_out.reshape(rows, width).contiguous()
            block = triton.next_power_of_2(group_size)
            dev_idx = (
                (torch.cuda.current_device() if x_rows.device.index is None else x_rows.device.index)
                if x_rows.is_cuda
                else None
            )
            launch_triton_fast(
                _gated_norm_bwd_kernel,
                (blocks, num_groups),
                (x_rows.dtype, gate_rows.dtype, weight.dtype, grad_out_c.dtype, width, group_size, block),
                (
                    x_rows,
                    gate_rows,
                    weight,
                    rstd,
                    grad_out_c,
                    grad_x,
                    grad_gate,
                    grad_weight_part,
                    rows,
                    blocks,
                    x_rows.stride(0),
                    gate_rows.stride(0),
                    width,
                    group_size,
                    block,
                ),
                device_index=dev_idx,
            )
            grad_weight = grad_weight_part.sum(0).to(weight.dtype) if ctx.needs_input_grad[2] else None
        else:
            grad_weight = (
                torch.zeros(width, dtype=weight.dtype, device=x_rows.device) if ctx.needs_input_grad[2] else None
            )
        x_shape, gate_shape = ctx.shapes
        return (
            grad_x.view(x_shape),
            grad_gate.view(gate_shape),
            grad_weight,
            None,
            None,
            None,
        )


# Eager under torch.compile, as the kernels are already fused.
@torch.compiler.disable
def gated_rms_norm(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    group_size: int,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """``weight * (h * rsqrt(mean(h^2) + eps)).to(x.dtype)`` with ``h = x * silu(gate)`` in fp32 and the mean over
    each group of ``group_size`` features of the last dimension, cast directly to ``out_dtype`` (defaulting to the
    dtype ``weight * x`` promotes to). Differentiable in ``x``, ``gate`` and ``weight``; reads a gate whose rows are
    strided in place."""
    width = x.shape[-1]
    if gate.shape != x.shape or weight.shape != (width,) or width % group_size:
        raise ValueError(
            f"gated_rms_norm takes x and gate of one shape and a weight over x's last dimension, split in whole groups: "
            f"x {tuple(x.shape)}, gate {tuple(gate.shape)}, weight {tuple(weight.shape)}, group_size {group_size}"
        )
    if x.is_cuda:
        report_backend("gated_rms_norm", "triton")
    return _GatedRMSNorm.apply(x, gate, weight, eps, group_size, out_dtype)


def warm_gated_rms_norm_kernels(
    width: int,
    group_size: int,
    eps: float,
    x_dtype: torch.dtype,
    gate_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    gate_row_stride: int,
    device: torch.device,
    *,
    out_dtype: torch.dtype | None = None,
) -> None:
    """Compile the forward and backward for one layout: the gate read as rows ``gate_row_stride`` apart, as a slice
    of a wider projection. One call covers every row count. Rank-local."""
    x = torch.zeros((2, width), dtype=x_dtype, device=device, requires_grad=True)
    projected = torch.zeros((2, gate_row_stride), dtype=gate_dtype, device=device, requires_grad=True)
    weight = torch.ones(width, dtype=weight_dtype, device=device, requires_grad=True)
    out = gated_rms_norm(x, projected[:, :width], weight, eps, group_size, out_dtype=out_dtype)
    torch.autograd.grad(out.float().sum(), (x, projected, weight))
