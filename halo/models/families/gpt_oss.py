"""GPT-OSS decoder residual-add + RMSNorm fusion."""

from __future__ import annotations

from functools import wraps

import torch
from transformers.models.gpt_oss import modeling_gpt_oss

from halo.kernels.residual_rms_norm import add_rms_norm, residual_rms_norm_enabled
from halo.log import report_backend
from halo.models.attention.backend_setup import is_position_ids_packed
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.scoped_cudagraph import (
    BENIGN_DECODER_KWARGS,
    attach_scoped_graph_group,
    run_scoped_graph_region,
    scoped_cuda_graphs_enabled,
)
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

_warmed_norms: set[tuple] = set()
_GRAPH_ATTN_IMPLS = frozenset({"flash_attention_4", "flash_attention_3", "flash_attention_2", "sdpa", "eager"})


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


def _gpt_oss_region_params(layer: torch.nn.Module) -> list[torch.Tensor]:
    router_getter = getattr(layer.mlp, "_scoped_graph_router", None)
    router = router_getter() if callable(router_getter) else None
    submodules = (layer.input_layernorm, layer.self_attn, layer.post_attention_layernorm) + (
        (router,) if router is not None else ()
    )
    return [p for mod in submodules for p in mod.parameters()]


def _single_doc_varlen_tensors(kwargs: dict, seq_len: int) -> tuple[bool, tuple[torch.Tensor, torch.Tensor] | None]:
    """Validate optional varlen kwargs: allow absent/None or single-document ``[0, seq_len]`` markers."""
    cu_q = kwargs.get("cu_seq_lens_q")
    cu_k = kwargs.get("cu_seq_lens_k")
    max_q = kwargs.get("max_length_q")
    max_k = kwargs.get("max_length_k")
    if cu_q is None and cu_k is None and max_q is None and max_k is None:
        return True, None
    if (
        isinstance(cu_q, torch.Tensor)
        and isinstance(cu_k, torch.Tensor)
        and cu_q.is_cuda
        and cu_k.is_cuda
        and cu_q.ndim == 1
        and cu_k.ndim == 1
        and cu_q.numel() == 2
        and cu_k.numel() == 2
        and max_q == seq_len
        and max_k == seq_len
    ):
        return True, (cu_q, cu_k)
    return False, None


def _can_graph_decoder_call(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    position_ids: torch.LongTensor | None,
    cache,
    use_cache: bool | None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
    kwargs: dict,
) -> tuple[torch.nn.Module, tuple[torch.Tensor, torch.Tensor] | None] | None:
    if (
        cache is not None
        or use_cache
        or attention_mask is not None
        or position_embeddings is None
        or hidden_states.ndim != 3
        or hidden_states.shape[0] != 1
    ):
        return None
    if kwargs.get("output_attentions") or kwargs.get("output_hidden_states"):
        return None
    if not all(k in BENIGN_DECODER_KWARGS for k in kwargs):
        unknown = sorted(k for k in kwargs if k not in BENIGN_DECODER_KWARGS)
        report_backend("gpt_oss_cudagraph", "eager", reason="unknown_kwargs", keys=",".join(unknown))
        return None
    varlen_ok, varlen_pair = _single_doc_varlen_tensors(kwargs, int(hidden_states.shape[1]))
    if not varlen_ok:
        report_backend("gpt_oss_cudagraph", "eager", reason="multi_doc_varlen")
        return None
    attn_impl = getattr(getattr(layer.self_attn, "config", None), "_attn_implementation", None)
    if attn_impl not in _GRAPH_ATTN_IMPLS:
        report_backend("gpt_oss_cudagraph", "eager", reason="unsupported_attn", attn=str(attn_impl))
        return None
    router_getter = getattr(layer.mlp, "_scoped_graph_router", None)
    if not callable(router_getter):
        return None
    router = router_getter()
    if router is None:
        report_backend("gpt_oss_cudagraph", "eager", reason="router_ineligible")
        return None
    if varlen_pair is None and is_position_ids_packed(position_ids, int(hidden_states.shape[0])):
        report_backend("gpt_oss_cudagraph", "eager", reason="packed_sequence")
        return None
    return router, varlen_pair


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
        graph_spec = (
            _can_graph_decoder_call(
                self, hidden_states, attention_mask, position_ids, cache, use_cache, position_embeddings, kwargs
            )
            if scoped_cuda_graphs_enabled() and self.training and torch.is_grad_enabled()
            else None
        )
        if graph_spec is not None:
            router, varlen_pair = graph_spec
            cos, sin = position_embeddings
            batch, seq_len = int(hidden_states.shape[0]), int(hidden_states.shape[1])
            autocast_on = torch.is_autocast_enabled("cuda")
            shape_key = (
                tuple(hidden_states.shape),
                hidden_states.dtype,
                hidden_states.device.index,
                hidden_states.requires_grad,
                tuple(cos.shape),
                cos.dtype,
                varlen_pair is not None,
                autocast_on,
                torch.get_autocast_dtype("cuda") if autocast_on else hidden_states.dtype,
            )
            region_inputs = (
                (hidden_states, cos, sin) if varlen_pair is None else (hidden_states, cos, sin, *varlen_pair)
            )

            def _pre_dispatch_region(*args: torch.Tensor):
                h, c, s = args[0], args[1], args[2]
                attn_kw = (
                    {
                        "cu_seq_lens_q": args[3],
                        "cu_seq_lens_k": args[4],
                        "max_length_q": seq_len,
                        "max_length_k": seq_len,
                    }
                    if len(args) == 5
                    else {}
                )
                res = h
                normed = self.input_layernorm(h)
                attn_out, _ = self.self_attn.forward(
                    hidden_states=normed,
                    attention_mask=None,
                    position_ids=None,
                    cache=None,
                    use_cache=False,
                    position_embeddings=(c, s),
                    **attn_kw,
                )
                mlp_in, res = _add_norm(self.post_attention_layernorm, res, attn_out)
                logits, weights, experts = self.mlp._route_for_scoped_graph(mlp_in)
                return res, mlp_in, logits, weights, experts

            graphed = run_scoped_graph_region(
                layer=self,
                shape_key=shape_key,
                num_tokens=batch * seq_len,
                batch_size=batch,
                inputs=region_inputs,
                submodules=(self.input_layernorm, self.self_attn, self.post_attention_layernorm, router),
                region_fn=_pre_dispatch_region,
                allowed_forward_hook_modules=(self.self_attn, router),
                ephemeral_out_indices=(0, 1),
                layer_param_probe=_gpt_oss_region_params,
                component="gpt_oss_cudagraph",
            )
            if graphed is not None:
                residual, mlp_in, logits, weights, experts = graphed
                moe_out = self.mlp._finish_from_scoped_graph(mlp_in, logits, weights, experts)
                return residual + moe_out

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
    layers = [layer for layer in model.modules() if isinstance(layer, modeling_gpt_oss.GptOssDecoderLayer)]
    if layers:
        attach_scoped_graph_group(model, layers)
    for layer in layers:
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
