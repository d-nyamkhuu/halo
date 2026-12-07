"""Aligned, bounded-chunk fused linear cross-entropy over Liger's Triton CE kernel.

Keeps BF16/FP16 head projections on 16-aligned TensorCore tiles even when a family truncates a padded vocabulary
(e.g. Inkling 2's 200,058 of 201,024 columns), and bounds transient chunk memory without shrinking chunks to a few rows."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from liger_kernel.ops.cross_entropy import liger_cross_entropy_kernel
from liger_kernel.ops.fused_linear_cross_entropy import MAX_FUSED_SIZE

from halo.env import env_flag, env_non_negative_int
from halo.hardware import device_capability, device_sm_count, device_total_memory
from halo.log import report_backend

# Transient logits buffer cap (~400 MiB): gives 1024 rows at V=201k (bf16), halving grad_weight RMW passes vs 512 rows.
_TARGET_CHUNK_BYTES = 400 * 1024 * 1024
_MIN_SCALED_CHUNK_BYTES = 128 * 1024 * 1024
_SMALL_RECENT_MAX_CHUNK_BYTES = 512 * 1024 * 1024
# Chunk tiers scale proportionally with device VRAM (~1/70 of total_memory) on Hopper and Blackwell families,
# capping transient logits at 1 GiB (2048 rows) on 80-96 GiB GPUs and 2 GiB (4096 rows) on >=140 GiB datacenter GPUs.
_LARGE_HBM_CAPS = frozenset({(9, 0), (10, 0), (10, 3), (11, 0)})
_SM120_CAPS = frozenset({(12, 0), (12, 1)})
_RECENT_ARCH_CAPS = _LARGE_HBM_CAPS | _SM120_CAPS
_VRAM_BUDGET_DIVISOR = 70
_SMALL_VRAM_BUDGET_DIVISOR = 80
_MED_HBM_CHUNK_BYTES = 1024 * 1024 * 1024
_MED_HBM_MAX_CHUNK_ROWS = 2048
_LARGE_HBM_CHUNK_BYTES = 2048 * 1024 * 1024
_LARGE_HBM_MAX_CHUNK_ROWS = 4096
_GEMM_ALIGN = 16
_MIN_PAD_WEIGHT_TOKENS = 256
_MIN_CHUNK_ROWS = 64
_MAX_CHUNK_ROWS = 1024
_MAX_ENV_CHUNK_ROWS = 16384
_SCALE_BLOCK = 1024


def _report_aligned_ce_backend(chunk_rows: int) -> None:
    report_backend("aligned_ce", "aligned", chunk_rows=chunk_rows)


def _resolve_ce_launch_config(device: torch.device, ce_cols: int, softcap: float | None) -> tuple[int, int]:
    """Return ``(block_size, num_warps)`` for ``liger_cross_entropy_kernel``.

    On SM120 family ``(12, 0)`` / ``(12, 1)``, ``MAX_FUSED_SIZE=65536`` with ``num_warps=32`` spills registers under
    softcapping. Default-on SM120/SM121, opt-in elsewhere via ``HALO_CE_TILE_TUNE``."""
    default_block = min(MAX_FUSED_SIZE, triton.next_power_of_2(ce_cols))
    if device.type != "cuda":
        return default_block, 32
    cap = device_capability(device)
    if cap in _SM120_CAPS:
        tune = env_flag("HALO_CE_TILE_TUNE", default=True)
    else:
        tune = env_flag("HALO_CE_TILE_TUNE", default=False)
    if not tune:
        return default_block, 32
    max_block = 16384 if softcap is not None else 32768
    return min(max_block, default_block), 16


def _device_chunk_budget(device: torch.device | int | None) -> tuple[int, int]:
    cap = device_capability(device)
    total_memory = device_total_memory(device)
    scaled_tier = total_memory // _VRAM_BUDGET_DIVISOR
    if cap in _LARGE_HBM_CAPS and scaled_tier >= _LARGE_HBM_CHUNK_BYTES:
        return _LARGE_HBM_CHUNK_BYTES, _LARGE_HBM_MAX_CHUNK_ROWS
    if cap in _RECENT_ARCH_CAPS and scaled_tier >= _MED_HBM_CHUNK_BYTES:
        return _MED_HBM_CHUNK_BYTES, _MED_HBM_MAX_CHUNK_ROWS
    # Scale smoothly (~1.25% of VRAM, 16 MiB granularity) for smaller GPUs so 16-24 GiB cards don't over-allocate.
    scaled = (total_memory // _SMALL_VRAM_BUDGET_DIVISOR) & ~((16 * 1024 * 1024) - 1)
    upper = _SMALL_RECENT_MAX_CHUNK_BYTES if cap in _RECENT_ARCH_CAPS else _TARGET_CHUNK_BYTES
    budget = max(_MIN_SCALED_CHUNK_BYTES, min(upper, scaled))
    return budget, _MAX_CHUNK_ROWS


@triton.jit(do_not_specialize=["numel", "grid_stride"])
def _scale_if_not_one_kernel(x_ptr, scale_ptr, numel, grid_stride, BLOCK: tl.constexpr):
    """SM-persistent in-place scale by ``*scale_ptr`` when it differs from 1.0, launching only ~2xSM CTAs so
    unit-gradient backward calls exit in microseconds with zero HBM traffic."""
    scale = tl.load(scale_ptr).to(tl.float32)
    if scale == 1.0:
        return
    base = tl.program_id(0).to(tl.int64) * BLOCK
    lane = tl.arange(0, BLOCK)
    while base < numel:
        offs = base + lane
        mask = offs < numel
        vals = tl.load(x_ptr + offs, mask=mask)
        tl.store(x_ptr + offs, (vals.to(tl.float32) * scale).to(x_ptr.dtype.element_ty), mask=mask)
        base += grid_stride


@triton.jit(do_not_specialize=["numel", "grid_stride"])
def _div_by_scalar_kernel(in_ptr, out_ptr, div_ptr, numel, grid_stride, BLOCK: tl.constexpr):
    """SM-persistent fp32 division by a 0-dim CUDA scalar ``*div_ptr``, writing in ``out_ptr``'s dtype."""
    inv = 1.0 / tl.load(div_ptr).to(tl.float32)
    base = tl.program_id(0).to(tl.int64) * BLOCK
    lane = tl.arange(0, BLOCK)
    while base < numel:
        offs = base + lane
        mask = offs < numel
        vals = tl.load(in_ptr + offs, mask=mask).to(tl.float32)
        tl.store(out_ptr + offs, (vals * inv).to(out_ptr.dtype.element_ty), mask=mask)
        base += grid_stride


def _persistent_grid(numel: int, device: torch.device) -> tuple[int, int]:
    n_blocks = triton.cdiv(numel, _SCALE_BLOCK)
    programs = min(n_blocks, max(1, 2 * device_sm_count(device)))
    return programs, programs * _SCALE_BLOCK


def _scale_grad_if_not_one(tensor: torch.Tensor | None, grad_output: torch.Tensor) -> torch.Tensor | None:
    if tensor is None or tensor.numel() == 0:
        return tensor
    scale_scalar = grad_output.reshape(())
    if tensor.is_cuda and scale_scalar.is_cuda and tensor.is_contiguous():
        programs, grid_stride = _persistent_grid(tensor.numel(), tensor.device)
        _scale_if_not_one_kernel[(programs,)](tensor, scale_scalar, tensor.numel(), grid_stride, BLOCK=_SCALE_BLOCK)
        return tensor
    return tensor * scale_scalar.to(tensor.dtype)


def _div_tensor_by_device_scalar(tensor: torch.Tensor, divisor: torch.Tensor, *, in_place: bool) -> torch.Tensor:
    out = tensor if in_place else torch.empty_like(tensor)
    if tensor.numel() == 0:
        return out
    div_scalar = divisor.reshape(())
    if tensor.is_cuda and div_scalar.is_cuda and tensor.is_contiguous() and out.is_contiguous():
        programs, grid_stride = _persistent_grid(tensor.numel(), tensor.device)
        _div_by_scalar_kernel[(programs,)](tensor, out, div_scalar, tensor.numel(), grid_stride, BLOCK=_SCALE_BLOCK)
        return out
    scaled = (tensor.float() / div_scalar.to(torch.float32)).to(tensor.dtype)
    if in_place:
        tensor.copy_(scaled)
        return tensor
    return scaled


def _can_mask_pad_cols_for_ce(
    pad_cols: int, label_smoothing: float, lse_square_scale: float, softcap: float | None
) -> bool:
    """Whether padding columns ``[valid_vocab, aligned_vocab)`` can be filled with ``-inf`` so
    ``liger_cross_entropy_kernel`` runs over the 16-aligned width with vectorized loads/stores."""
    return pad_cols > 0 and label_smoothing == 0.0 and lse_square_scale == 0.0 and softcap is None


def _host_divisor(loss_divisor: float | int | torch.Tensor | None) -> float | None:
    """Return a positive Python float without triggering a GPU sync, or ``None`` if ``loss_divisor`` lives on CUDA."""
    if loss_divisor is None:
        return None
    if isinstance(loss_divisor, (int, float)):
        val = float(loss_divisor)
        return val if val > 0.0 else None
    if isinstance(loss_divisor, torch.Tensor) and loss_divisor.device.type == "cpu":
        val = float(loss_divisor.item())
        return val if val > 0.0 else None
    return None


def resolve_aligned_vocab(valid_vocab: int, full_vocab: int, dtype: torch.dtype) -> int:
    """Pad ``valid_vocab`` up to a 16-column TensorCore tile within ``full_vocab`` for 16-bit GEMMs."""
    if valid_vocab <= 0 or valid_vocab > full_vocab:
        raise ValueError(f"valid_vocab ({valid_vocab}) must be in [1, {full_vocab}].")
    if dtype not in (torch.bfloat16, torch.float16):
        return valid_vocab
    aligned = ((valid_vocab + _GEMM_ALIGN - 1) // _GEMM_ALIGN) * _GEMM_ALIGN
    return min(aligned, full_vocab)


def resolve_chunk_rows(
    num_tokens: int, aligned_vocab: int, element_size: int, device: torch.device | None = None
) -> int:
    """Bounded, balanced token chunk size targeting ~400 MiB (or 2 GiB on large-HBM Hopper/Blackwell GPUs) of
    transient logits, aligned to 16 rows.

    Absorbs tiny tail chunks (<= 1/8 of a chunk) into the preceding chunks so a 1-token overhang never
    triggers an extra full-vocab ``grad_weight`` accumulation pass."""
    if num_tokens <= 0:
        return 0
    row_bytes = max(aligned_vocab * element_size, 1)
    chunk_mb = env_non_negative_int("HALO_ALIGNED_HEAD_CHUNK_MB", 0)
    if chunk_mb > 0:
        target_bytes = chunk_mb * 1024 * 1024
        max_rows = _MAX_ENV_CHUNK_ROWS
    elif device is not None and device.type == "cuda":
        target_bytes, max_rows = _device_chunk_budget(device)
    else:
        target_bytes = _TARGET_CHUNK_BYTES
        max_rows = _MAX_CHUNK_ROWS
    cap_rows = (target_bytes // row_bytes // _GEMM_ALIGN) * _GEMM_ALIGN
    cap_rows = max(_MIN_CHUNK_ROWS, min(max_rows, cap_rows))
    if num_tokens <= cap_rows + cap_rows // 8:
        return num_tokens
    n_chunks = (num_tokens + cap_rows - 1) // cap_rows
    if n_chunks > 1 and num_tokens <= (n_chunks - 1) * cap_rows + cap_rows // 8:
        n_chunks -= 1
    balanced = (num_tokens + n_chunks - 1) // n_chunks
    aligned = ((balanced + _GEMM_ALIGN - 1) // _GEMM_ALIGN) * _GEMM_ALIGN
    return min(num_tokens, aligned)


def _can_use_mm_out(hidden: torch.Tensor, weight: torch.Tensor) -> bool:
    if (
        hidden.device.type != "cuda"
        or torch.is_grad_enabled()
        or hidden.dtype != weight.dtype
        or hidden.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return False
    if torch.is_autocast_enabled():
        return hidden.dtype == torch.get_autocast_dtype("cuda")
    return True


class _AlignedFusedLinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        bias: torch.Tensor | None,
        valid_vocab: int,
        ignore_index: int,
        lse_square_scale: float,
        label_smoothing: float,
        reduction: str,
        softcap: float | None,
        accum_dtype: torch.dtype | None,
        return_token_accuracy: bool,
        return_predicted_tokens: bool,
        loss_divisor: float | None,
        device_divisor: torch.Tensor | None,
        all_supervised: bool,
    ):
        device = hidden.device
        num_tokens, _ = hidden.shape
        full_vocab = weight.shape[0]
        aligned_vocab = resolve_aligned_vocab(valid_vocab, full_vocab, weight.dtype)
        # When the weight matrix itself has an unaligned row count (e.g. Inkling 2 Mini's 200,058 rows, % 8 == 2),
        # pad by a few zero rows so the 16-bit head GEMMs stay on aligned TensorCore kernels instead of falling
        # back to an unaligned align2 GEMM.
        padded_weight_rows = 0
        if (
            weight.is_cuda
            and weight.dtype in (torch.bfloat16, torch.float16)
            and aligned_vocab % 8 != 0
            and num_tokens >= _MIN_PAD_WEIGHT_TOKENS
        ):
            padded_vocab = ((valid_vocab + _GEMM_ALIGN - 1) // _GEMM_ALIGN) * _GEMM_ALIGN
            padded_weight_rows = padded_vocab - full_vocab
            aligned_vocab = padded_vocab
            weight_slice = F.pad(weight, (0, 0, 0, padded_weight_rows))
            bias_slice = F.pad(bias, (0, padded_weight_rows)) if bias is not None else None
        else:
            weight_slice = weight[:aligned_vocab]
            bias_slice = bias[:aligned_vocab] if bias is not None else None

        input_needs_grad = hidden.requires_grad
        weight_needs_grad = weight.requires_grad
        bias_needs_grad = bias is not None and bias.requires_grad
        compute_grads = input_needs_grad or weight_needs_grad or bias_needs_grad

        grad_input = torch.zeros_like(hidden) if input_needs_grad else None
        grad_weight_dtype = accum_dtype or weight.dtype
        grad_weight_shape = (aligned_vocab, weight.shape[1]) if padded_weight_rows else weight.shape
        grad_bias_shape = (aligned_vocab,) if padded_weight_rows else (bias.shape if bias is not None else ())
        grad_bias = (
            torch.zeros(grad_bias_shape, dtype=accum_dtype or bias.dtype, device=device) if bias_needs_grad else None
        )

        loss_1d = torch.zeros(num_tokens, dtype=torch.float32, device=device)
        token_accuracy_1d = (
            torch.zeros(num_tokens, dtype=torch.float32, device=device) if return_token_accuracy else None
        )
        predicted_tokens_1d = (
            torch.full((num_tokens,), -1, dtype=torch.int64, device=device) if return_predicted_tokens else None
        )

        if num_tokens == 0:
            total_n_non_ignore = 0
        elif all_supervised:
            total_n_non_ignore = num_tokens
        else:
            total_n_non_ignore = int((targets != ignore_index).sum().item())
        has_active = num_tokens > 0 and total_n_non_ignore > 0
        kernel_reduction = "mean" if loss_divisor is not None else reduction
        kernel_divisor = float(loss_divisor) if loss_divisor is not None else float(max(total_n_non_ignore, 1))
        # When aligned_vocab covers the full weight and at least one chunk runs, chunk 0 writes grad_weight
        # directly via torch.mm, avoiding a full-vocab zero-fill and read of zeros.
        overwrite_first_grad_weight = (
            weight_needs_grad
            and has_active
            and (aligned_vocab == full_vocab or padded_weight_rows > 0)
            and (
                (grad_weight_dtype == torch.float32 and hidden.dtype in (torch.float16, torch.bfloat16))
                or (
                    grad_weight_dtype == hidden.dtype
                    and hidden.dtype in (torch.float16, torch.bfloat16, torch.float32)
                )
            )
        )
        if not weight_needs_grad:
            grad_weight = None
        elif overwrite_first_grad_weight:
            grad_weight = torch.empty(grad_weight_shape, dtype=grad_weight_dtype, device=device)
        else:
            grad_weight = torch.zeros(grad_weight_shape, dtype=grad_weight_dtype, device=device)

        if has_active:
            chunk_size = resolve_chunk_rows(num_tokens, aligned_vocab, hidden.element_size(), device=device)
            _report_aligned_ce_backend(chunk_size)
            use_mm_out = _can_use_mm_out(hidden, weight_slice)
            logits_storage = (
                torch.empty((chunk_size, aligned_vocab), dtype=hidden.dtype, device=device)
                if use_mm_out and (bias_slice is None or bias_slice.dtype == hidden.dtype)
                else None
            )
            pad_cols = aligned_vocab - valid_vocab
            mask_pad_as_neg_inf = _can_mask_pad_cols_for_ce(pad_cols, label_smoothing, lse_square_scale, softcap)
            ce_cols = aligned_vocab if mask_pad_as_neg_inf else valid_vocab
            block_size, ce_num_warps = _resolve_ce_launch_config(device, ce_cols, softcap)
            grad_weight_aligned = grad_weight[:aligned_vocab] if grad_weight is not None else None
            grad_bias_aligned = grad_bias[:aligned_vocab] if grad_bias is not None else None
            w_t = weight_slice.t()
            # Fold a CUDA loss_divisor onto [num_tokens, H] hidden states once (~20 MB) instead of scaling
            # [V, H] grad_weight (~1.2-2.3 GB) in backward.
            hidden_for_wgrad = (
                _div_tensor_by_device_scalar(hidden, device_divisor, in_place=False)
                if (device_divisor is not None and grad_weight_aligned is not None)
                else hidden
            )

            for start in range(0, num_tokens, chunk_size):
                end = min(start + chunk_size, num_tokens)
                rows = end - start
                h_chunk = hidden[start:end]
                h_w_chunk = hidden_for_wgrad[start:end]
                if logits_storage is not None:
                    logits = logits_storage[:rows]
                    torch.mm(h_chunk, w_t, out=logits)
                    if bias_slice is not None:
                        logits.add_(bias_slice)
                else:
                    logits = h_chunk @ w_t
                    if bias_slice is not None:
                        logits = logits + bias_slice
                logits = logits.contiguous()
                if mask_pad_as_neg_inf:
                    logits[:, valid_vocab:].fill_(float("-inf"))
                t_chunk = targets[start:end].contiguous()

                loss_slice = loss_1d[start:end]
                acc_slice = token_accuracy_1d[start:end] if return_token_accuracy else None
                pred_slice = predicted_tokens_1d[start:end] if return_predicted_tokens else None

                liger_cross_entropy_kernel[(rows,)](
                    X_ptr=logits,
                    X_stride=logits.stride(-2),
                    Y_ptr=t_chunk,
                    Y_stride=t_chunk.stride(-1),
                    weight_ptr=None,
                    loss_ptr=loss_slice,
                    z_loss_ptr=None,
                    loss_stride=loss_slice.stride(-1),
                    token_accuracy_ptr=acc_slice,
                    token_accuracy_stride=acc_slice.stride(-1) if return_token_accuracy else 0,
                    predicted_tokens_ptr=pred_slice,
                    predicted_tokens_stride=pred_slice.stride(-1) if return_predicted_tokens else 0,
                    n_cols=ce_cols,
                    n_non_ignore=kernel_divisor,
                    sum_non_ignore_weight=kernel_divisor,
                    weight_sum=0.0,
                    ignore_index=ignore_index,
                    lse_square_scale=lse_square_scale,
                    label_smoothing=label_smoothing,
                    reduction=kernel_reduction,
                    softcap=softcap,
                    RETURN_Z_LOSS=False,
                    RETURN_TOKEN_ACCURACY=return_token_accuracy,
                    RETURN_PREDICTED_TOKENS=return_predicted_tokens,
                    HAS_WEIGHT=False,
                    HAS_SOFTCAPPING=softcap is not None,
                    HAS_GRADIENTS=compute_grads,
                    BLOCK_SIZE=block_size,
                    num_warps=ce_num_warps,
                )

                if compute_grads:
                    if pad_cols and not mask_pad_as_neg_inf:
                        logits[:, valid_vocab:].zero_()
                    if grad_input is not None:
                        if use_mm_out and logits.dtype == grad_input.dtype:
                            torch.mm(logits, weight_slice, out=grad_input[start:end])
                        else:
                            grad_input[start:end] = logits @ weight_slice
                    if grad_weight_aligned is not None:
                        logits_t = logits.t()
                        first_overwrite = overwrite_first_grad_weight and start == 0
                        if grad_weight_aligned.dtype == torch.float32 and logits_t.dtype in (
                            torch.float16,
                            torch.bfloat16,
                        ):
                            h_in = h_w_chunk if h_w_chunk.dtype == logits_t.dtype else h_w_chunk.to(logits_t.dtype)
                            if first_overwrite:
                                torch.mm(logits_t, h_in, out_dtype=torch.float32, out=grad_weight_aligned)
                            else:
                                torch.addmm(
                                    grad_weight_aligned,
                                    logits_t,
                                    h_in,
                                    out_dtype=torch.float32,
                                    out=grad_weight_aligned,
                                )
                        elif grad_weight_aligned.dtype == logits_t.dtype and logits_t.dtype in (
                            torch.float16,
                            torch.bfloat16,
                            torch.float32,
                        ):
                            h_in = h_w_chunk if h_w_chunk.dtype == logits_t.dtype else h_w_chunk.to(logits_t.dtype)
                            if first_overwrite:
                                torch.mm(logits_t, h_in, out=grad_weight_aligned)
                            else:
                                torch.addmm(grad_weight_aligned, logits_t, h_in, out=grad_weight_aligned)
                        else:
                            grad_weight_aligned.add_(torch.mm(logits_t, h_w_chunk).to(grad_weight_aligned.dtype))
                    if grad_bias_aligned is not None:
                        grad_bias_aligned.add_(logits.sum(dim=0).to(grad_bias_aligned.dtype))

            del logits_storage
            if device_divisor is not None:
                if grad_input is not None:
                    _div_tensor_by_device_scalar(grad_input, device_divisor, in_place=True)
                if grad_bias is not None:
                    _div_tensor_by_device_scalar(grad_bias, device_divisor, in_place=True)

        if padded_weight_rows:
            if grad_weight is not None:
                grad_weight = grad_weight[:full_vocab].contiguous()
            if grad_bias is not None:
                grad_bias = grad_bias[:full_vocab].contiguous()

        loss = loss_1d.sum()
        if device_divisor is not None:
            loss = loss / device_divisor.reshape(()).to(loss.dtype)
        token_accuracy = (
            token_accuracy_1d.sum() / max(total_n_non_ignore, 1) if return_token_accuracy else hidden.new_empty(())
        )
        predicted_tokens = predicted_tokens_1d if return_predicted_tokens else targets.new_empty(0)
        if grad_weight is not None and grad_weight.dtype != weight.dtype:
            grad_weight = grad_weight.to(weight.dtype)
        if grad_bias is not None and grad_bias.dtype != bias.dtype:
            grad_bias = grad_bias.to(bias.dtype)

        ctx.save_for_backward(
            grad_input.detach() if grad_input is not None else None,
            grad_weight.detach() if grad_weight is not None else None,
            grad_bias.detach() if grad_bias is not None else None,
        )
        ctx.mark_non_differentiable(token_accuracy, predicted_tokens)
        return loss, token_accuracy, predicted_tokens

    @staticmethod
    def backward(ctx, grad_output, _grad_acc, _grad_pred):
        grad_input, grad_weight, grad_bias = ctx.saved_tensors
        grad_input = _scale_grad_if_not_one(grad_input, grad_output)
        grad_weight = _scale_grad_if_not_one(grad_weight, grad_output)
        grad_bias = _scale_grad_if_not_one(grad_bias, grad_output)
        return (
            grad_input,
            grad_weight,
            None,
            grad_bias,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def aligned_fused_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    valid_vocab: int | None = None,
    ignore_index: int = -100,
    lse_square_scale: float = 0.0,
    label_smoothing: float = 0.0,
    reduction: str = "mean",
    softcap: float | None = None,
    accum_dtype: torch.dtype | None = None,
    return_token_accuracy: bool = False,
    return_predicted_tokens: bool = False,
    loss_divisor: float | int | torch.Tensor | None = None,
    all_supervised: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Fused linear cross-entropy on CUDA keeping 16-aligned TensorCore GEMM widths over truncated vocabularies."""
    if reduction not in ("mean", "sum"):
        raise ValueError(f"aligned_fused_linear_cross_entropy supports reduction 'mean' or 'sum', got {reduction!r}.")
    effective_vocab = weight.shape[0] if valid_vocab is None else valid_vocab
    folded_divisor = _host_divisor(loss_divisor)
    device_divisor = (
        loss_divisor.detach()
        if (folded_divisor is None and isinstance(loss_divisor, torch.Tensor) and loss_divisor.is_cuda)
        else None
    )
    loss, token_accuracy, predicted_tokens = _AlignedFusedLinearCrossEntropy.apply(
        hidden,
        weight,
        targets,
        bias,
        effective_vocab,
        ignore_index,
        float(lse_square_scale),
        float(label_smoothing),
        "sum" if (loss_divisor is not None and folded_divisor is None) else reduction,
        softcap,
        accum_dtype,
        return_token_accuracy,
        return_predicted_tokens,
        folded_divisor,
        device_divisor,
        all_supervised,
    )
    if loss_divisor is not None and folded_divisor is None and device_divisor is None:
        loss = loss / loss_divisor
    return (
        loss,
        token_accuracy if return_token_accuracy else None,
        predicted_tokens if return_predicted_tokens else None,
    )
