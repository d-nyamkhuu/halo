"""Fused BF16/FP16 single-adapter forward for PEFT ``lora.Linear`` on CUDA.

Avoids PEFT's BF16->FP32->BF16 input roundtrip under autocast, runs dropout at the activation's half dtype, and fuses
``lora_B(h) * scaling + base_out`` via ``torch.addmm`` with rank-``r`` backward scaling."""

from __future__ import annotations

import functools
from typing import Any

import peft.tuners.lora.layer as peft_lora_layer
import torch
import torch.nn as nn
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.log import report_backend
from halo.models.gradient_checkpointing import patch_layer_forward

_PATCHED_ATTR = "_halo_fused_lora_linear"
_zero_scalar_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _zero_scalar(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    zero = _zero_scalar_cache.get(key)
    if zero is None:
        zero = torch.zeros((1, 1), device=device, dtype=dtype)
        _zero_scalar_cache[key] = zero
    return zero


def fused_lora_linear_enabled() -> bool:
    """Whether the fused BF16/FP16 single-adapter PEFT ``lora.Linear`` path is enabled."""
    return env_flag("HALO_FUSED_LORA_LINEAR", default=True)


def _has_hooks(module: nn.Module) -> bool:
    hooks = nn.modules.module
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or hooks._global_backward_hooks
        or hooks._global_backward_pre_hooks
    )


def _weights_match_compute_dtype(dtype: torch.dtype, a_weight: torch.Tensor, b_weight: torch.Tensor) -> bool:
    if a_weight.dtype == dtype and b_weight.dtype == dtype:
        return True
    return torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == dtype


def _resolve_fused_lora(
    layer: peft_lora_layer.Linear,
    x: torch.Tensor,
    adapter_names: Any,
    variant_kwargs: dict[str, Any],
) -> tuple[tuple[nn.Linear, nn.Linear, nn.Module, float] | None, str | None]:
    """Return ``((lora_A, lora_B, dropout, scaling), None)`` when the fused CUDA half path applies, else ``(None, reason)``."""
    if not fused_lora_linear_enabled():
        return None, "env_disabled"
    if layer.disable_adapters:
        return None, "adapters_disabled"
    if layer.merged:
        return None, "merged"
    if adapter_names is not None:
        return None, "adapter_names"
    if any(value is not None for value in variant_kwargs.values()):
        return None, "variant_kwargs"
    if torch.compiler.is_compiling():
        return None, "compiling"
    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        return None, "non_cuda"
    if x.dtype not in (torch.bfloat16, torch.float16):
        return None, "dtype"
    if x.ndim < 2 or x.numel() == 0:
        return None, "shape"
    active = layer.active_adapters
    if len(active) != 1:
        return None, "multi_adapter"
    adapter = active[0]
    if adapter not in layer.lora_A or adapter in layer.lora_variant:
        return None, "unsupported_adapter"
    lora_a = layer.lora_A[adapter]
    lora_b = layer.lora_B[adapter]
    if (
        not isinstance(layer.base_layer, nn.Linear)
        or type(lora_a) is not nn.Linear
        or type(lora_b) is not nn.Linear
        or lora_a.bias is not None
        or lora_b.bias is not None
        or _has_hooks(lora_a)
        or _has_hooks(lora_b)
        or type(lora_a.weight.data) is not torch.Tensor
        or type(lora_b.weight.data) is not torch.Tensor
    ):
        return None, "unsupported_module"
    if not _weights_match_compute_dtype(x.dtype, lora_a.weight, lora_b.weight):
        return None, "weight_dtype"
    return (lora_a, lora_b, layer.lora_dropout[adapter], float(layer.scaling[adapter])), None


def _can_use_fused_lora(
    layer: peft_lora_layer.Linear,
    x: torch.Tensor,
    adapter_names: Any,
    variant_kwargs: dict[str, Any],
) -> tuple[nn.Linear, nn.Linear, nn.Module, float] | None:
    """Return ``(lora_A, lora_B, dropout, scaling)`` when the vanilla single-adapter CUDA half fast path applies."""
    fused, _ = _resolve_fused_lora(layer, x, adapter_names, variant_kwargs)
    return fused


def _mm_to_weight_dtype(lhs: torch.Tensor, rhs: torch.Tensor, weight_dtype: torch.dtype) -> torch.Tensor:
    if weight_dtype == torch.float32 and lhs.dtype in (torch.bfloat16, torch.float16) and lhs.is_cuda:
        return torch.mm(lhs, rhs, out_dtype=torch.float32)
    out = torch.mm(lhs, rhs)
    return out if out.dtype == weight_dtype else out.to(weight_dtype)


def _scaled_mm(lhs: torch.Tensor, rhs: torch.Tensor, out_dtype: torch.dtype, scaling: float) -> torch.Tensor:
    """``scaling * (lhs @ rhs)`` folding ``scaling`` into cuBLAS ``addmm(..., beta=0.0, alpha=scaling)`` on CUDA."""
    if scaling == 1.0:
        return _mm_to_weight_dtype(lhs, rhs, out_dtype)
    if lhs.is_cuda:
        zero = _zero_scalar(lhs.device, out_dtype).expand(lhs.shape[0], rhs.shape[1])
        if out_dtype == lhs.dtype:
            return torch.addmm(zero, lhs, rhs, beta=0.0, alpha=scaling)
        if out_dtype == torch.float32 and lhs.dtype in (torch.bfloat16, torch.float16):
            return torch.addmm(zero, lhs, rhs, beta=0.0, alpha=scaling, out_dtype=torch.float32)
    return _mm_to_weight_dtype(lhs, rhs, out_dtype).mul_(scaling)


class _FusedLoraLinear(torch.autograd.Function):
    """Single-node ``x @ base.T + scaling * (x @ A.T @ B.T)`` for frozen no-bias base linears without active dropout.

    Folds ``grad_x_base + grad_x_lora`` into a single ``addmm_`` epilogue and folds ``scaling`` into cuBLAS ``alpha``,
    eliminating per-projection ``aten::add_``, ``aten::mul_``, and ``MmBackward0`` nodes."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_weight: torch.Tensor,
        a_weight: torch.Tensor,
        b_weight: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        compute_dtype = x.dtype
        x_2d = x.reshape(-1, x.shape[-1])
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        a_w = a_weight if a_weight.dtype == compute_dtype else a_weight.to(compute_dtype)
        b_w = b_weight if b_weight.dtype == compute_dtype else b_weight.to(compute_dtype)
        h = torch.mm(x_2d, a_w.t())
        out = torch.mm(x_2d, base_weight.t())
        out.addmm_(h, b_w.t(), beta=1.0, alpha=scaling)

        need_x, need_a, need_b = ctx.needs_input_grad[0], ctx.needs_input_grad[2], ctx.needs_input_grad[3]
        ctx.save_for_backward(
            x_2d if need_a else None,
            h if need_b else None,
            base_weight if need_x else None,
            a_weight if need_x else None,
            b_weight if (need_x or need_a) else None,
        )
        ctx.scaling = scaling
        ctx.x_shape = x.shape
        ctx.compute_dtype = compute_dtype
        ctx.weight_dtypes = (a_weight.dtype, b_weight.dtype)
        return out.view(*x.shape[:-1], base_weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, h, base_weight, a_weight, b_weight = ctx.saved_tensors
        scaling = ctx.scaling
        compute_dtype = ctx.compute_dtype
        a_dtype, b_dtype = ctx.weight_dtypes

        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if dy_2d.dtype != compute_dtype:
            dy_2d = dy_2d.to(compute_dtype)
        if dy_2d.stride(-1) != 1:
            dy_2d = dy_2d.contiguous()

        grad_b_w = _scaled_mm(dy_2d.t(), h, b_dtype, scaling) if ctx.needs_input_grad[3] else None

        grad_h = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[2]:
            b_w = b_weight if b_weight.dtype == compute_dtype else b_weight.to(compute_dtype)
            grad_h = _scaled_mm(dy_2d, b_w, compute_dtype, scaling)

        grad_a_w = _mm_to_weight_dtype(grad_h.t(), x_2d, a_dtype) if ctx.needs_input_grad[2] else None

        grad_x = None
        if ctx.needs_input_grad[0]:
            a_w = a_weight if a_weight.dtype == compute_dtype else a_weight.to(compute_dtype)
            grad_x = torch.mm(dy_2d, base_weight)
            grad_x.addmm_(grad_h, a_w, beta=1.0, alpha=1.0)
            grad_x = grad_x.view(ctx.x_shape)

        return grad_x, None, grad_a_w, grad_b_w, None


class _FusedLoraDelta(torch.autograd.Function):
    """Computes ``base_out + scaling * (x @ a_weight.T @ b_weight.T)`` with a single ``addmm`` epilogue."""

    @staticmethod
    def forward(
        ctx,
        base_out: torch.Tensor,
        x_drop: torch.Tensor,
        a_weight: torch.Tensor,
        b_weight: torch.Tensor,
        scaling: float,
        inplace_base: bool = False,
    ) -> torch.Tensor:
        compute_dtype = x_drop.dtype
        x_2d = x_drop.reshape(-1, x_drop.shape[-1])
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        a_w = a_weight if a_weight.dtype == compute_dtype else a_weight.to(compute_dtype)
        b_w = b_weight if b_weight.dtype == compute_dtype else b_weight.to(compute_dtype)
        h = torch.mm(x_2d, a_w.t())
        if inplace_base and base_out.is_contiguous():
            base_2d = base_out.view(-1, base_out.shape[-1])
            base_2d.addmm_(h, b_w.t(), beta=1.0, alpha=scaling)
            ctx.mark_dirty(base_out)
            out = base_out
        else:
            base_2d = base_out.reshape(-1, base_out.shape[-1])
            if base_2d.stride(-1) != 1:
                base_2d = base_2d.contiguous()
            out = torch.addmm(base_2d, h, b_w.t(), beta=1.0, alpha=scaling).view_as(base_out)

        ctx.save_for_backward(
            x_2d if ctx.needs_input_grad[2] else None,
            h if ctx.needs_input_grad[3] else None,
            a_weight if ctx.needs_input_grad[1] else None,
            b_weight if (ctx.needs_input_grad[1] or ctx.needs_input_grad[2]) else None,
        )
        ctx.scaling = scaling
        ctx.x_shape = x_drop.shape
        ctx.compute_dtype = compute_dtype
        ctx.weight_dtypes = (a_weight.dtype, b_weight.dtype)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, h, a_weight, b_weight = ctx.saved_tensors
        scaling = ctx.scaling
        compute_dtype = ctx.compute_dtype
        a_dtype, b_dtype = ctx.weight_dtypes

        grad_base = grad_out if ctx.needs_input_grad[0] else None
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if dy_2d.dtype != compute_dtype:
            dy_2d = dy_2d.to(compute_dtype)
        if dy_2d.stride(-1) != 1:
            dy_2d = dy_2d.contiguous()

        grad_b_w = _scaled_mm(dy_2d.t(), h, b_dtype, scaling) if ctx.needs_input_grad[3] else None

        grad_h = None
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            b_w = b_weight if b_weight.dtype == compute_dtype else b_weight.to(compute_dtype)
            grad_h = _scaled_mm(dy_2d, b_w, compute_dtype, scaling)

        grad_a_w = _mm_to_weight_dtype(grad_h.t(), x_2d, a_dtype) if ctx.needs_input_grad[2] else None

        grad_x = None
        if ctx.needs_input_grad[1]:
            a_w = a_weight if a_weight.dtype == compute_dtype else a_weight.to(compute_dtype)
            grad_x = torch.mm(grad_h, a_w).view(ctx.x_shape)

        return grad_base, grad_x, grad_a_w, grad_b_w, None, None


def _apply_dropout(dropout: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if isinstance(dropout, nn.Identity):
        return x
    if type(dropout) is nn.Dropout and (dropout.p == 0.0 or not dropout.training):
        return x
    return dropout(x)


def patch_peft_lora_linear() -> None:
    """Install the fused single-adapter BF16/FP16 fast path on ``peft.tuners.lora.layer.Linear.forward``. Idempotent."""
    linear_cls = peft_lora_layer.Linear
    if getattr(linear_cls.forward, _PATCHED_ATTR, False):
        return
    original_forward = linear_cls.forward
    variant_keys = peft_lora_layer.VARIANT_KWARG_KEYS

    @functools.wraps(original_forward)
    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        adapter_names = kwargs.get("adapter_names")
        variant_kwargs = {k: kwargs.get(k) for k in variant_keys if k in kwargs}
        fused, reason = _resolve_fused_lora(self, x, adapter_names, variant_kwargs)
        if fused is None:
            report_backend("lora_linear", "eager", reason=reason)
            return original_forward(self, x, *args, **kwargs)
        self._check_forward_args(x, *args, **kwargs)
        clean_kwargs = (
            {k: v for k, v in kwargs.items() if k != "adapter_names" and k not in variant_keys} if kwargs else {}
        )
        lora_a, lora_b, dropout, scaling = fused
        x_drop = _apply_dropout(dropout, x)
        base = self.base_layer
        if (
            not args
            and not clean_kwargs
            and x_drop is x
            and type(base) is nn.Linear
            and base.bias is None
            and not _has_hooks(base)
            and type(base.weight.data) is torch.Tensor
            and not base.weight.requires_grad
            and base.weight.dtype == x.dtype
            and base.weight.device == x.device
            and base.weight.shape[0] == lora_b.weight.shape[0]
            and base.weight.shape[1] == x.shape[-1]
        ):
            report_backend("lora_linear", "fused")
            return _FusedLoraLinear.apply(x, base.weight, lora_a.weight, lora_b.weight, scaling)
        base_out = base(x, *args, **clean_kwargs)
        if (
            not isinstance(base_out, torch.Tensor)
            or not base_out.is_cuda
            or base_out.dtype != x.dtype
            or base_out.shape[:-1] != x.shape[:-1]
            or base_out.shape[-1] != lora_b.weight.shape[0]
        ):
            report_backend("lora_linear", "eager", reason="base_output")
            x_cast = self._cast_input_dtype(x, lora_a.weight.dtype)
            return base_out + lora_b(lora_a(dropout(x_cast))) * scaling
        report_backend("lora_linear", "fused")
        # Fresh F.linear output has no other consumers and nn.Linear's backward does not save its output; in-place
        # addmm_ avoids a full [N, out_features] D2D copy on every LoRA projection.
        inplace_base = (
            type(base) is nn.Linear
            and not _has_hooks(base)
            and base_out.is_contiguous()
            and not (base_out.is_leaf and base_out.requires_grad)
        )
        return _FusedLoraDelta.apply(base_out, x_drop, lora_a.weight, lora_b.weight, scaling, inplace_base)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(linear_cls, forward)
