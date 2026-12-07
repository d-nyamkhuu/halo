"""GPT-OSS decoder residual-add + RMSNorm fusion."""

from __future__ import annotations

from functools import wraps

import torch
from transformers.models.gpt_oss import modeling_gpt_oss

from halo.kernels.residual_rms_norm import add_rms_norm, residual_rms_norm_enabled
from halo.log import report_backend
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

_warmed_norms: set[tuple] = set()


def _norm_eps(norm: torch.nn.Module) -> float | None:
    eps = getattr(norm, "variance_epsilon", None)
    return eps if eps is not None else getattr(norm, "eps", None)


def _add_norm(norm: torch.nn.Module, residual: torch.Tensor, delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    weight = getattr(norm, "weight", None)
    eps = _norm_eps(norm)
    if (
        weight is not None
        and eps is not None
        and (residual.device, residual.dtype, residual.shape[-1], eps) in _warmed_norms
        and type(weight) in (torch.nn.Parameter, torch.Tensor)
        and residual.dtype == delta.dtype == weight.dtype
        and getattr(norm, "native_rms_casting_mode", None) == "gemma"
        and not (norm._forward_pre_hooks or norm._forward_hooks or norm._backward_pre_hooks or norm._backward_hooks)
        and residual.numel()
        and residual_rms_norm_enabled()
    ):
        if residual.is_cuda:
            report_backend("add_rms_norm", "fused")
        return add_rms_norm(residual, delta, weight, eps)
    updated_residual = residual + delta
    return norm(updated_residual), updated_residual


def _decoder_forward(original):
    @wraps(original)
    @takes_legacy_cache_names
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if not _warmed_norms:
            return original(
                self,
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states, residual = _add_norm(self.post_attention_layernorm, residual, hidden_states)
        hidden_states, _ = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states

    return forward


def warm_gpt_oss_norms(model: torch.nn.Module) -> None:
    """Warm the fused residual-add + RMSNorm forward and backward once per CUDA weight layout."""
    for layer in model.modules():
        if not isinstance(layer, modeling_gpt_oss.GptOssDecoderLayer):
            continue
        norm = layer.post_attention_layernorm
        weight = getattr(norm, "weight", None)
        eps = _norm_eps(norm)
        if weight is None or eps is None:
            continue
        layout = (weight.device, weight.dtype, layer.hidden_size, eps)
        if (
            layout in _warmed_norms
            or weight.device.type != "cuda"
            or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or getattr(norm, "native_rms_casting_mode", None) != "gemma"
        ):
            continue
        with torch.inference_mode(False), torch.enable_grad():
            x = torch.ones((2, layer.hidden_size), device=weight.device, dtype=weight.dtype, requires_grad=True)
            d = torch.ones_like(x, requires_grad=True)
            w = torch.ones_like(x[0], requires_grad=True)
            y, s = add_rms_norm(x, d, w, eps)
            torch.autograd.grad(y.sum() + s.sum(), (x, d, w))
        _warmed_norms.add(layout)


def patch_gpt_oss_decoder() -> None:
    cls = modeling_gpt_oss.GptOssDecoderLayer
    if getattr(cls.forward, "_halo_add_rms_norm", False):
        return
    verify_upstream_parameters(
        cls.forward,
        (
            "self",
            "hidden_states",
            "attention_mask",
            "position_ids",
            "cache",
            "use_cache",
            "position_embeddings",
            "kwargs",
        ),
        "patch_gpt_oss_decoder",
    )
    wrapped = _decoder_forward(cls.forward)
    wrapped._halo_add_rms_norm = True
    patch_layer_forward(cls, wrapped)
    register_kernel_warmup(warm_gpt_oss_norms)
