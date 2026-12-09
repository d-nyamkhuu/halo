"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import functools
import math
import threading
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
from halo.kernels.attention_norm_gate import (
    fused_l2_clip,
    fused_sigmoid_gate_mul,
    fused_unweighted_rms_norm_transpose,
    warm_attention_norm_gate_kernels,
)
from halo.kernels.block_residual_readout import (
    block_residual_fused_norm_enabled,
    block_residual_readout,
    block_residual_readout_rms_norm,
    warm_block_residual_kernels,
)
from halo.kernels.dynamic_short_convolution import dynamic_short_convolution, warm_dynamic_short_convolution_kernels
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.inkling2_relative_attention import inkling2_triton_attn_enabled
from halo.kernels.message_gate import (
    fused_dual_rms_norm_cat,
    fused_message_gate_mix,
    fused_message_gate_mix_rms_norm,
    inkling2_fused_layer_enabled,
    warm_message_gate_kernels,
)
from halo.kernels.short_convolution import short_convolution, warm_short_convolution_kernels
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    FactoredRelativeLogits,
    RelativeLogits,
)
from halo.models.families.inkling2_cudagraph import run_graphed_inkling2_text_model
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import document_ids, positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

try:
    from causal_conv1d import causal_conv1d_fn as _cuda_segmented_conv
except ImportError:
    _cuda_segmented_conv = None

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"
# Set on a pass's ``partial_block_states``: the normalized message states every looped layer of the next pass reads.
_MESSAGE_STATES_ATTR = "_inkling2_message_states"
_SEGMENTS_ATTR = "_inkling2_conv_segments"
_loop_exec_state = threading.local()


def inkling2_recompute_messages_enabled() -> bool:
    """Compute Inkling-2-Mini ``message_input`` inside checkpointed looped layers so 24 fp32 message tensors are not pinned."""
    return env_flag("HALO_INKLING2_RECOMPUTE_MESSAGES", default=True)


def inkling2_packed_qrgs_enabled() -> bool:
    """Pack frozen ``[q, r, gate, sink]`` base attention weights into one cuBLAS GEMM (``sglang#53372``)."""
    return env_flag("HALO_INKLING2_PACKED_QRGS", default=True)


@dataclass(frozen=True)
class _DeferredMessages:
    """Inputs handed across a checkpoint boundary so ``message_input`` runs (and recomputes) inside the layer."""

    module: nn.Module
    block_states: torch.Tensor
    partial_block_states: torch.Tensor
    loop_layer_idx: int


def warm_inkling2_expert_activation(model: nn.Module) -> None:
    """Warm the stock experts' packed projection. EP layers warm their packed combine in their own warm-up."""
    if not fused_glu_enabled() or not torch.cuda.is_available():
        return
    layouts = {
        (
            expert.intermediate_dim,
            expert.act_fn.gate_softcap.softcap,
            expert.act_fn.up_softcap.softcap,
            expert.gate_up_proj.device,
        )
        for expert in model.modules()
        if isinstance(expert, (inkling2_modeling.Inkling2Experts, inkling2_loop_modeling.Inkling2LoopExperts))
    }
    for width, gate_cap, up_cap, device in layouts:
        # The whole-model loader can still hold CPU parameters when it warms kernels for this rank.
        device = device if device.type == "cuda" else torch.device("cuda", torch.cuda.current_device())
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            proj = torch.zeros(8, 2 * width, device=device, dtype=dtype, requires_grad=True)
            act = GluCombine.softcapped_silu(gate_cap, up_cap).packed(proj)
            torch.autograd.grad(act.sum(), proj)


def _has_module_hooks(module: nn.Module) -> bool:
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


def _has_custom_call(module: nn.Module) -> bool:
    return "forward" in vars(module) or _has_module_hooks(module)


_RMS_NORM_NAMES = frozenset({"Inkling2RMSNorm", "Inkling2LoopRMSNorm"})


def _can_fuse_rms_norm(norm: nn.Module) -> bool:
    return (
        type(norm).__name__ in _RMS_NORM_NAMES
        and not _has_module_hooks(norm)
        and hasattr(norm, "weight")
        and norm.weight is not None
        and type(norm.weight.data) is torch.Tensor
        and hasattr(norm, "variance_epsilon")
        and getattr(norm, "offset", 0.0) == 0.0
    )


def _try_block_residual_rms_norm(
    br_mod: nn.Module,
    norm: nn.Module,
    block_states: torch.Tensor,
    hidden_states: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor | None:
    if (
        block_residual_fused_norm_enabled()
        and hidden_states.is_cuda
        and not _has_module_hooks(br_mod)
        and type(br_mod.norm) in _UNWEIGHTED_RMS_NORMS
        and not _has_custom_call(br_mod.norm)
        and _can_fuse_rms_norm(norm)
        and not norm.weight.requires_grad
    ):
        return block_residual_readout_rms_norm(
            block_states,
            hidden_states,
            br_mod.query,
            norm.weight,
            br_eps=br_mod.norm.eps,
            norm_eps=norm.variance_epsilon,
            out_dtype=out_dtype,
        )
    return None


def _apply_message_gate_rms_norm(
    gate: nn.Module, norm: nn.Module, hidden_states: torch.Tensor, message: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    if (
        hidden_states.is_cuda
        and not _has_module_hooks(gate)
        and type(gate.norm) in _UNWEIGHTED_RMS_NORMS
        and not _has_custom_call(gate.norm)
        and _can_fuse_rms_norm(norm)
    ):
        packed = _packed_gate_weight(gate)
        if packed is not None:
            gate_hidden = fused_dual_rms_norm_cat(
                hidden_states, message, eps=gate.norm.eps, out_dtype=gate.down_proj.weight.dtype
            )
            gate_hidden = gate.down_proj(gate_hidden)
            gates = F.linear(gate_hidden.to(packed.dtype), packed)
            return fused_message_gate_mix_rms_norm(
                hidden_states, message, gates, norm.weight, eps=norm.variance_epsilon, out_dtype=out_dtype
            )
    return norm(gate(hidden_states, message)).to(out_dtype)


def _apply_short_conv_residual(
    conv: nn.Module,
    x: torch.Tensor,
    *,
    conv_mask: torch.Tensor | None,
    residual_add: torch.Tensor | None,
    out_dtype: torch.dtype,
    conv_kwargs: dict,
) -> torch.Tensor:
    if (
        x.is_cuda
        and conv_kwargs.get("seq_idx") is None
        and not _has_module_hooks(conv)
        and type(conv.conv1d) is nn.Conv1d
        and not _has_custom_call(conv.conv1d)
        and type(conv.conv1d.weight.data) is torch.Tensor
        and (conv.conv1d.bias is None or type(conv.conv1d.bias.data) is torch.Tensor)
    ):
        limits = _cuda_document_limits(conv, x)
        return short_convolution(
            x,
            conv.conv1d.weight.squeeze(1),
            conv.conv1d.bias,
            padding_mask=conv_mask,
            limits=limits,
            residual_add=residual_add,
            out_dtype=out_dtype,
        )
    out = conv(x, cache=None, conv_mask=conv_mask, **conv_kwargs)
    if residual_add is not None:
        return (residual_add.float() + out.float()).to(out_dtype)
    return out.to(out_dtype)


def _expert_gate(upstream, activation_type, softcap_type):
    def apply_gate(self, gate_up):
        activation = self.act_fn
        if (
            type(activation) is activation_type
            and type(activation.gate_softcap) is softcap_type
            and type(activation.up_softcap) is softcap_type
            and not any(
                _has_custom_call(module) for module in (activation, activation.gate_softcap, activation.up_softcap)
            )
        ):
            return GluCombine.softcapped_silu(activation.gate_softcap.softcap, activation.up_softcap.softcap).packed(
                gate_up
            )
        return upstream(self, gate_up)

    return apply_gate


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


_UNWEIGHTED_RMS_NORMS = (
    inkling2_modeling.Inkling2UnweightedRMSNorm,
    inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm,
)
_L2_CLIPS = (
    inkling2_modeling.Inkling2L2Clip,
    inkling2_loop_modeling.Inkling2LoopL2Clip,
)
_SCALED_L2_CLIPS = (
    inkling2_modeling.Inkling2ScaledL2Clip,
    inkling2_loop_modeling.Inkling2LoopScaledL2Clip,
)
_LOG_SCALED_L2_CLIPS = (
    inkling2_modeling.Inkling2LogScaledL2Clip,
    inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip,
)
_BLOCK_ATTENTION_RESIDUALS = (
    inkling2_modeling.Inkling2BlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual,
)


def _apply_fused_head_norm(
    norm: nn.Module, states: torch.Tensor, position_ids: torch.Tensor | None = None, *, transpose_12: bool = False
) -> torch.Tensor | None:
    """Fused CUDA norm/clip (and optional ``[B, S, H, D] -> [B, H, S, D]`` contiguous transpose) for standard Inkling 2
    attention norms; returns None when hooks/wrappers or non-CUDA inputs require the eager module."""
    if not states.is_cuda or states.ndim != 4 or _has_custom_call(norm):
        return None
    norm_type = type(norm)
    if norm_type in _L2_CLIPS:
        return fused_l2_clip(states, norm.threshold, transpose_12=transpose_12)
    if norm_type in _SCALED_L2_CLIPS:
        return fused_l2_clip(states, norm.threshold, scale=norm.scale, transpose_12=transpose_12)
    if norm_type in _LOG_SCALED_L2_CLIPS and not (_has_custom_call(norm.l2_clip) or _has_custom_call(norm.log_scale)):
        return fused_l2_clip(
            states,
            norm.l2_clip.threshold,
            scale=norm.scale,
            position_ids=position_ids,
            log_alpha=norm.log_scale.log_scaling_alpha,
            log_n_floor=norm.log_scale.log_scaling_n_floor,
            transpose_12=transpose_12,
        )
    if norm_type in _UNWEIGHTED_RMS_NORMS:
        return fused_unweighted_rms_norm_transpose(states, eps=norm.eps, transpose_12=transpose_12)
    return None


def _query_projection_forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    states = self.linear(hidden_states).view(*hidden_states.shape[:-1], -1, self.head_dim)
    fused = _apply_fused_head_norm(self.norm, states, position_ids, transpose_12=True)
    if fused is not None:
        return fused
    return self.norm(states, position_ids).transpose(1, 2)


def _key_value_projection_forward(
    self, hidden_states: torch.Tensor, cache=None, conv_mask=None, cache_offset: int = 0, **kwargs
) -> torch.Tensor:
    states = self.linear(hidden_states)
    states = self.sconv(states, hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
    states = states.view(*states.shape[:-1], -1, self.head_dim)
    fused = _apply_fused_head_norm(self.norm, states, transpose_12=True)
    if fused is not None:
        return fused
    return self.norm(states).transpose(1, 2)


def _unpack_frozen_linear(mod: nn.Module) -> tuple[nn.Linear, nn.Module | None] | None:
    """Return ``(base_linear, lora_wrapper_or_None)`` if ``mod`` has an unwrapped frozen CUDA ``nn.Linear`` base."""
    if _has_module_hooks(mod):
        return None
    if type(mod) is nn.Linear:
        if (
            mod.bias is not None
            or type(mod.weight) is not nn.Parameter
            or type(mod.weight.data) is not torch.Tensor
            or mod.weight.requires_grad
            or mod.weight.is_inference()
            or not mod.weight.is_cuda
        ):
            return None
        return mod, None
    base = getattr(mod, "base_layer", None)
    if (
        type(base) is not nn.Linear
        or not hasattr(mod, "lora_A")
        or not hasattr(mod, "lora_B")
        or getattr(mod, "merged", False)
        or getattr(mod, "lora_variant", None)
        or _has_module_hooks(base)
        or base.bias is not None
        or type(base.weight) is not nn.Parameter
        or type(base.weight.data) is not torch.Tensor
        or base.weight.requires_grad
        or base.weight.is_inference()
        or not base.weight.is_cuda
    ):
        return None
    return base, mod


def _packed_qrgs_info(
    attn: nn.Module,
) -> tuple[torch.Tensor, tuple[int, int, int, int], tuple[nn.Module | None, ...]] | None:
    """Non-persistent packed ``[q, r, gate, sink]`` frozen base weight buffer, auto-invalidated on reload/mutation."""
    if not inkling2_packed_qrgs_enabled() or torch.compiler.is_compiling():
        return None
    mods = (attn.q_proj.linear, attn.relative_position_bias.linear, attn.o_proj.gate_proj, attn.sink_proj)
    unpacked = [_unpack_frozen_linear(m) for m in mods]
    if any(u is None for u in unpacked):
        return None
    bases = tuple(u[0] for u in unpacked)
    loras = tuple(u[1] for u in unpacked)
    w0 = bases[0].weight
    if any(
        b.weight.dtype != w0.dtype or b.weight.device != w0.device or b.in_features != bases[0].in_features
        for b in bases[1:]
    ):
        return None
    sig = tuple((id(b.weight), b.weight.data_ptr(), b.weight._version, b.weight.dtype, b.weight.device) for b in bases)
    if getattr(attn, "_packed_qrgs_signature", None) != sig:
        with torch.inference_mode(False), torch.no_grad():
            packed = torch.cat([b.weight.data for b in bases], dim=0)
            offset = 0
            for b in bases:
                n = b.out_features
                b.weight.data = packed[offset : offset + n]
                offset += n
            attn.register_buffer("_packed_qrgs_weight", packed, persistent=False)
        attn._packed_qrgs_signature = tuple(
            (id(b.weight), b.weight.data_ptr(), b.weight._version, b.weight.dtype, b.weight.device) for b in bases
        )
    splits = tuple(b.out_features for b in bases)
    return attn._packed_qrgs_weight, splits, loras


def _add_lora_delta(lora_mod: nn.Module | None, x: torch.Tensor, base_out: torch.Tensor) -> torch.Tensor:
    if lora_mod is None or getattr(lora_mod, "disable_adapters", False):
        return base_out
    out = base_out
    out_dtype = base_out.dtype
    n_out = base_out.shape[-1]
    for adapter in getattr(lora_mod, "active_adapters", ()):
        if adapter not in lora_mod.lora_A:
            continue
        lora_a = lora_mod.lora_A[adapter]
        lora_b = lora_mod.lora_B[adapter]
        dropout = lora_mod.lora_dropout[adapter]
        scaling = float(lora_mod.scaling[adapter])
        a_w = lora_a.weight if lora_a.weight.dtype == out_dtype else lora_a.weight.to(out_dtype)
        b_w = lora_b.weight if lora_b.weight.dtype == out_dtype else lora_b.weight.to(out_dtype)
        x_in = x if x.dtype == out_dtype else x.to(out_dtype)
        h = F.linear(dropout(x_in), a_w).reshape(-1, a_w.shape[0])
        out = torch.addmm(out.reshape(-1, n_out), h, b_w.t(), alpha=scaling).view_as(base_out)
    return out


def _run_packed_qrgs_attention(
    self: nn.Module,
    *,
    hidden_states: torch.Tensor,
    key_hidden_states: torch.Tensor,
    value_hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    relative_distance: torch.Tensor,
    conv_mask: torch.Tensor | None,
    cache_offset: int,
    extra: dict,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Source-grouped ``[q, r, gate, sink]`` frozen-base GEMM for Inkling 2 full/sliding attention on CUDA."""
    if (
        not hidden_states.is_cuda
        or not getattr(self.relative_position_bias, "emits_compact_logits", False)
        or relative_distance.shape[-2] != relative_distance.shape[-1]
        or _has_custom_call(self.q_proj)
        or _has_custom_call(self.relative_position_bias)
        or _has_custom_call(self.o_proj)
    ):
        return None
    info = _packed_qrgs_info(self)
    if info is None:
        return None
    packed_w, splits, (lora_q, lora_r, lora_g, lora_s) = info
    position_ids = extra["position_ids"]
    input_shape = hidden_states.shape[:-1]

    qrgs = F.linear(hidden_states.to(packed_w.dtype).reshape(-1, hidden_states.shape[-1]), packed_w)
    q_raw, r_raw, g_raw, s_raw = qrgs.split(splits, dim=-1)
    q_raw = _add_lora_delta(lora_q, hidden_states, q_raw)
    r_raw = _add_lora_delta(lora_r, hidden_states, r_raw)
    g_raw = _add_lora_delta(lora_g, hidden_states, g_raw)
    s_raw = _add_lora_delta(lora_s, hidden_states, s_raw)

    q_states = q_raw.view(*input_shape, -1, self.q_proj.head_dim)
    q_fused = _apply_fused_head_norm(self.q_proj.norm, q_states, position_ids, transpose_12=True)
    query_states = q_fused if q_fused is not None else self.q_proj.norm(q_states, position_ids).transpose(1, 2)

    kv_kwargs = dict(extra)
    if cache_offset != 0 or hasattr(self.config, "loop_num_passes"):
        kv_kwargs["cache_offset"] = cache_offset
    key_states = self.k_proj(key_hidden_states, cache=None, conv_mask=conv_mask, **kv_kwargs)
    value_states = self.v_proj(value_hidden_states, cache=None, conv_mask=conv_mask, **kv_kwargs)

    r_states = r_raw.view(*input_shape, self.relative_position_bias.num_heads, -1)
    r_fused = _apply_fused_head_norm(self.relative_position_bias.norm, r_states, position_ids, transpose_12=False)
    r_states = r_fused if r_fused is not None else self.relative_position_bias.norm(r_states, position_ids)
    dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else r_states.dtype
    position_bias = FactoredRelativeLogits(r_states.to(dt), self.relative_position_bias.proj.to(dt))
    sinks = s_raw.view(*input_shape, -1).transpose(1, 2).unsqueeze(-1)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, inkling2_modeling.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        position_bias=position_bias,
        sinks=sinks,
        **extra,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = fused_sigmoid_gate_mul(attn_output, g_raw.view(*input_shape, -1))
    return self.o_proj.linear(attn_output), attn_weights


def _attention_qrgs_forward(upstream, *, is_full: bool):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        if kwargs.get("cache") is not None or not inkling2_packed_qrgs_enabled():
            return upstream(self, *args, **kwargs)
        if is_full:
            if len(args) > 0:
                return upstream(self, *args, **kwargs)
            hidden_states = kwargs.get("hidden_states")
            key_hidden_states = kwargs.get("key_hidden_states")
            value_hidden_states = kwargs.get("value_hidden_states")
        else:
            if len(args) > 0:
                return upstream(self, *args, **kwargs)
            hidden_states = kwargs.get("hidden_states")
            key_hidden_states = kwargs.get("key_hidden_states")
            value_hidden_states = kwargs.get("value_hidden_states")
            if key_hidden_states is None:
                key_hidden_states = hidden_states
            if value_hidden_states is None:
                value_hidden_states = hidden_states
        relative_distance = kwargs.get("relative_distance")
        if (
            hidden_states is None
            or key_hidden_states is None
            or value_hidden_states is None
            or relative_distance is None
            or "position_ids" not in kwargs
        ):
            return upstream(self, *args, **kwargs)
        extra = {
            k: v
            for k, v in kwargs.items()
            if k
            not in (
                "hidden_states",
                "key_hidden_states",
                "value_hidden_states",
                "attention_mask",
                "relative_distance",
                "conv_mask",
                "cache",
                "cache_offset",
            )
        }
        fused = _run_packed_qrgs_attention(
            self,
            hidden_states=hidden_states,
            key_hidden_states=key_hidden_states,
            value_hidden_states=value_hidden_states,
            attention_mask=kwargs.get("attention_mask"),
            relative_distance=relative_distance,
            conv_mask=kwargs.get("conv_mask"),
            cache_offset=kwargs.get("cache_offset", 0),
            extra=extra,
        )
        if fused is not None:
            return fused
        return upstream(self, *args, **kwargs)

    return forward


def _gated_output_projection_forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    gate_pre = self.gate_proj(hidden_states)
    attn_output = fused_sigmoid_gate_mul(attn_output, gate_pre)
    return self.linear(attn_output)


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states. On CUDA runs the streaming Triton readout without
    materializing ``[B, S, blocks, H]`` fp32 stacks; elsewhere runs the two matmuls and softmax directly."""
    if partial_block_states.is_cuda and type(self.norm) in _UNWEIGHTED_RMS_NORMS and not _has_custom_call(self.norm):
        out = block_residual_readout(block_states, partial_block_states, self.query, eps=self.norm.eps)
        return (out.squeeze(-2),) if out.shape[-2] == 1 else out.unbind(-2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query.float().view(-1, hidden_size)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _packed_gate_weight(gate) -> torch.Tensor | None:
    """One derived weight for frozen, unwrapped linears on the one-process LoRA path."""
    if torch.compiler.is_compiling() or (
        torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1
    ):
        return None
    linears = (gate.forget_gate_proj, gate.message_gate_proj)
    if any(
        type(linear) is not nn.Linear
        or linear.bias is not None
        or type(linear.weight) is not nn.Parameter
        or linear.weight.requires_grad
        or linear.weight.is_inference()
        or _has_custom_call(linear)
        for linear in linears
    ):
        return None
    weights = tuple(linear.weight for linear in linears)
    if weights[0].dtype != weights[1].dtype or weights[0].device != weights[1].device:
        return None
    signature = tuple((id(w), w.data_ptr(), w._version, w.dtype, w.device) for w in weights)
    if getattr(gate, "_packed_gate_signature", None) != signature:
        # A cache first built during generation must still be usable by autograd at the next training step.
        with torch.inference_mode(False), torch.no_grad():
            gate.register_buffer("_packed_gate_weight", torch.cat(weights), persistent=False)
        gate._packed_gate_signature = signature
    return gate._packed_gate_weight


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Fuses dual unweighted RMSNorm + concat and the
    gated mix epilogue on CUDA without materializing extra fp32 copies."""
    if hidden_states.is_cuda and type(self.norm) in _UNWEIGHTED_RMS_NORMS and not _has_custom_call(self.norm):
        gate_hidden_states = fused_dual_rms_norm_cat(
            hidden_states, message, eps=self.norm.eps, out_dtype=self.down_proj.weight.dtype
        )
        gate_hidden_states = self.down_proj(gate_hidden_states)
    else:
        gate_hidden_states = torch.cat([self.norm(hidden_states.float()), self.norm(message.float())], dim=-1)
        gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype))
    packed = _packed_gate_weight(self)
    if packed is not None:
        gates = F.linear(gate_hidden_states.to(packed.dtype), packed)
        return fused_message_gate_mix(hidden_states, message, packed_gates=gates)
    gate_hidden_fp32 = gate_hidden_states.float()
    forget_pre = _gate_projection(self.forget_gate_proj, gate_hidden_fp32)
    message_pre = _gate_projection(self.message_gate_proj, gate_hidden_fp32)
    return fused_message_gate_mix(hidden_states, message, forget_pre=forget_pre, message_pre=message_pre)


def _message_states(module: nn.Module, block_states: torch.Tensor, partial_block_states: torch.Tensor) -> torch.Tensor:
    """The previous pass's block states, stacked in fp32 and normalized once per pass: every looped layer of a pass
    reads the same states with its own queries, so the stack and its norm are built and saved for the backward once,
    not once per layer. Kept on ``partial_block_states``, so it is freed with the pass's inputs."""
    key = (module, block_states, torch.is_grad_enabled())
    cached = getattr(partial_block_states, _MESSAGE_STATES_ATTR, None)
    if cached is not None and all(held is wanted for held, wanted in zip(cached[0], key, strict=True)):
        return cached[1]
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = module.norm(stacked_states)
    setattr(partial_block_states, _MESSAGE_STATES_ATTR, (key, stacked_states))
    return stacked_states


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, as :func:`_block_attention_residual_forward`. On CUDA runs the streaming Triton readout
    (eliminating FP32 SGEMM and ``[B, S, blocks, H]`` stacks); elsewhere falls back to cached fp32 matmuls."""
    if (
        partial_block_states.is_cuda
        and getattr(_loop_exec_state, "recompute_msg_mod", None) is self
        and not getattr(_loop_exec_state, "materializing", False)
    ):
        layer = _loop_exec_state.loop_layers[loop_layer_idx]
        pass_idx = _loop_exec_state.pass_counts.get(id(layer), 0)
        if (
            layer.gradient_checkpointing
            and layer.training
            and pass_idx not in getattr(layer, "_halo_unchecked_passes", ())
        ):
            return _DeferredMessages(self, block_states, partial_block_states, loop_layer_idx)
    if partial_block_states.is_cuda and type(self.norm) in _UNWEIGHTED_RMS_NORMS and not _has_custom_call(self.norm):
        return block_residual_readout(
            block_states, partial_block_states, self.query[loop_layer_idx], eps=self.norm.eps
        )
    stacked_states = _message_states(self, block_states, partial_block_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query[loop_layer_idx].float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the token-major ``[batch, q_len, heads, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        fused = _apply_fused_head_norm(self.norm, relative_states, position_ids, transpose_12=False)
        relative_states = fused if fused is not None else self.norm(relative_states, position_ids)
        if relative_states.is_cuda:
            dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else relative_states.dtype
            return FactoredRelativeLogits(relative_states.to(dt), self.proj.to(dt))
        return RelativeLogits(relative_states @ self.proj)

    return forward


def _run_fused_decoder_layer(self, args: tuple, kwargs: dict) -> torch.Tensor | None:
    """Fused Inkling 2 / Inkling-2-Mini decoder layer forward (MessageGate+RMSNorm and ShortConv+residual+cast).
    Returns ``None`` when any argument or device requires the upstream forward."""
    if not inkling2_fused_layer_enabled() or kwargs.get("cache") is not None:
        return None
    is_loop = hasattr(self, "q_message_gate")
    if len(args) < 2 or (not is_loop and len(args) > 2) or (is_loop and len(args) > 3):
        return None
    hidden_states, block_states = args[0], args[1]
    messages = args[2] if len(args) == 3 else kwargs.get("messages")
    if not (isinstance(hidden_states, torch.Tensor) and hidden_states.is_cuda):
        return None
    attention_mask = kwargs.get("attention_mask")
    relative_distance = kwargs.get("relative_distance")
    conv_mask = kwargs.get("conv_mask")
    extra = {
        k: v
        for k, v in kwargs.items()
        if k not in ("messages", "attention_mask", "relative_distance", "conv_mask", "cache")
    }
    if is_loop and "cache_offset" not in extra:
        extra["cache_offset"] = 0

    dtype = hidden_states.dtype
    block_residual = hidden_states
    is_full = hasattr(self, "q_input_layernorm")

    if is_full:
        if self.attention_input is None:
            q_h = k_h = v_h = hidden_states
        else:
            q_h, k_h, v_h = self.attention_input(block_states, hidden_states)
        if messages is not None:
            q_msg, k_msg, v_msg, mlp_msg = messages.unbind(-2)
            q_in = _apply_message_gate_rms_norm(self.q_message_gate, self.q_input_layernorm, q_h, q_msg, dtype)
            k_in = _apply_message_gate_rms_norm(self.k_message_gate, self.k_input_layernorm, k_h, k_msg, dtype)
            v_in = _apply_message_gate_rms_norm(self.v_message_gate, self.v_input_layernorm, v_h, v_msg, dtype)
        else:
            q_in = self.q_input_layernorm(q_h).to(dtype)
            k_in = self.k_input_layernorm(k_h).to(dtype)
            v_in = self.v_input_layernorm(v_h).to(dtype)
        attn_out, _ = self.self_attn(
            hidden_states=q_in,
            key_hidden_states=k_in,
            value_hidden_states=v_in,
            attention_mask=attention_mask,
            relative_distance=relative_distance,
            conv_mask=conv_mask,
            cache=None,
            **extra,
        )
    else:
        if messages is not None:
            if self.attention_input is not None:
                hidden_states = self.attention_input(block_states, hidden_states)[0]
            q_msg, k_msg, v_msg, mlp_msg = messages.unbind(-2)
            q_in = _apply_message_gate_rms_norm(self.q_message_gate, self.input_layernorm, hidden_states, q_msg, dtype)
            k_in = _apply_message_gate_rms_norm(self.k_message_gate, self.input_layernorm, hidden_states, k_msg, dtype)
            v_in = _apply_message_gate_rms_norm(self.v_message_gate, self.input_layernorm, hidden_states, v_msg, dtype)
            attn_out, _ = self.self_attn(
                hidden_states=q_in,
                key_hidden_states=k_in,
                value_hidden_states=v_in,
                attention_mask=attention_mask,
                relative_distance=relative_distance,
                conv_mask=conv_mask,
                cache=None,
                **extra,
            )
        else:
            attn_in = (
                _try_block_residual_rms_norm(
                    self.attention_input, self.input_layernorm, block_states, hidden_states, dtype
                )
                if self.attention_input is not None
                else None
            )
            if attn_in is not None:
                if is_loop:
                    attn_out, _ = self.self_attn(
                        hidden_states=attn_in,
                        key_hidden_states=attn_in,
                        value_hidden_states=attn_in,
                        attention_mask=attention_mask,
                        relative_distance=relative_distance,
                        conv_mask=conv_mask,
                        cache=None,
                        **extra,
                    )
                else:
                    attn_out, _ = self.self_attn(
                        hidden_states=attn_in,
                        attention_mask=attention_mask,
                        relative_distance=relative_distance,
                        conv_mask=conv_mask,
                        cache=None,
                        **extra,
                    )
            else:
                if self.attention_input is not None:
                    hidden_states = self.attention_input(block_states, hidden_states)[0]
                attn_norm = self.input_layernorm(hidden_states)
                if is_loop:
                    attn_out, _ = self.self_attn(
                        hidden_states=attn_norm.to(dtype),
                        key_hidden_states=attn_norm.to(dtype),
                        value_hidden_states=attn_norm.to(dtype),
                        attention_mask=attention_mask,
                        relative_distance=relative_distance,
                        conv_mask=conv_mask,
                        cache=None,
                        **extra,
                    )
                else:
                    attn_out, _ = self.self_attn(
                        hidden_states=attn_norm.to(dtype),
                        attention_mask=attention_mask,
                        relative_distance=relative_distance,
                        conv_mask=conv_mask,
                        cache=None,
                        **extra,
                    )

    if self.is_block_boundary:
        residual = hidden_states = _apply_short_conv_residual(
            self.post_attention_convolution,
            attn_out,
            conv_mask=conv_mask,
            residual_add=None,
            out_dtype=torch.float32,
            conv_kwargs=extra,
        )
        block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
    else:
        residual = hidden_states = _apply_short_conv_residual(
            self.post_attention_convolution,
            attn_out,
            conv_mask=conv_mask,
            residual_add=block_residual,
            out_dtype=torch.float32,
            conv_kwargs=extra,
        )

    if messages is not None:
        hidden_states = self.mlp_input(block_states, hidden_states)[0]
        mlp_in = _apply_message_gate_rms_norm(
            self.mlp_message_gate, self.post_attention_layernorm, hidden_states, mlp_msg, dtype
        )
    else:
        mlp_in = _try_block_residual_rms_norm(
            self.mlp_input, self.post_attention_layernorm, block_states, hidden_states, dtype
        )
        if mlp_in is None:
            hidden_states = self.mlp_input(block_states, hidden_states)[0]
            mlp_in = self.post_attention_layernorm(hidden_states).to(dtype)
    hidden_states = self.mlp(mlp_in)
    return _apply_short_conv_residual(
        self.post_mlp_convolution,
        hidden_states,
        conv_mask=conv_mask,
        residual_add=residual,
        out_dtype=dtype,
        conv_kwargs=extra,
    )


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            fused = _run_fused_decoder_layer(self, args, kwargs)
            if fused is not None:
                return fused
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _convolution_segments(positions: torch.Tensor) -> torch.Tensor | None:
    """Sequence IDs for a canonical packed row. Irregular position numbering keeps the per-tap correction."""
    if not hasattr(positions, _SEGMENTS_ATTR):
        following = positions[:, 1:]
        canonical = (following == 0) | (following == positions[:, :-1] + 1)
        segments = document_ids(positions).int().contiguous() if (canonical.all() & (positions[0, 0] == 0)) else None
        setattr(positions, _SEGMENTS_ATTR, segments)
    return getattr(positions, _SEGMENTS_ATTR)


_DOCUMENT_LIMITS_ATTR = "_halo_inkling2_document_limits"


def _document_limits(positions: torch.Tensor) -> torch.Tensor:
    """Cached int32 ``[S]`` positions per forward for packed-row convolution kernels."""
    limits = getattr(positions, _DOCUMENT_LIMITS_ATTR, None)
    if limits is None:
        limits = positions[0].to(torch.int32).contiguous()
        setattr(positions, _DOCUMENT_LIMITS_ATTR, limits)
    return limits


def _cuda_document_limits(convolution, hidden_states: torch.Tensor) -> torch.Tensor | None:
    """Device-only ``[S]`` limits for one-row CUDA forwards without ``torch.nonzero`` host syncs."""
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return None
    if (
        positions.is_cuda
        and positions.shape[0] == 1
        and hidden_states.shape[0] == 1
        and positions.shape[1] == hidden_states.shape[1]
    ):
        return _document_limits(positions)
    taps = _layer_crossing_taps(convolution, hidden_states)
    return _document_limits(positions) if taps else None


def _short_convolution_forward(upstream):
    """On CUDA full-sequence forwards runs the fused Triton convolution in ``[B, S, C]`` layout; elsewhere runs the
    upstream convolution with packed-row tap masking."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if (
            cache is None
            and hidden_states.is_cuda
            and kwargs.get("seq_idx") is None
            and type(self.conv1d) is nn.Conv1d
            and not _has_custom_call(self.conv1d)
        ):
            limits = _cuda_document_limits(self, hidden_states)
            return short_convolution(
                hidden_states,
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                padding_mask=conv_mask,
                limits=limits,
            )
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        if not context.is_cuda or (
            _cuda_segmented_conv is not None and weight.shape[0] % 8 == 0 and 2 <= self.conv_kernel_size <= 4
        ):
            segments = _convolution_segments(self.document_positions)
            if segments is not None:
                segmented_conv = _cuda_segmented_conv if context.is_cuda else inkling2_modeling.causal_conv1d_fn
                # The CUDA sequence-ID kernel requires channel-last storage.
                context = context.transpose(1, 2).contiguous().transpose(1, 2)
                out = segmented_conv(context, weight, self.conv1d.bias, seq_idx=segments)
                return ((out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)).to(input_dtype)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """A full-sequence forward on CUDA runs the fused kernel, each tap stopping at its document's start on a packed
    row. Elsewhere, on a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the
    previous document; a row holding one document, or a KV-cache step, runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        if cache is None and hidden_states.is_cuda and kwargs.get("seq_idx") is None:
            batch_size, seq_len, _ = hidden_states.shape
            dynamic_weights = self.weight_proj(dynamic_input).view(
                batch_size, seq_len, self.num_heads, self.conv_kernel_size
            )
            limits = _cuda_document_limits(self, hidden_states)
            return dynamic_short_convolution(
                hidden_states, self.static_weight, dynamic_weights, padding_mask=conv_mask, limits=limits
            )
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


def _supports_cudagraph_attention(model: nn.Module, inputs_embeds: torch.Tensor) -> bool:
    attn_impl = getattr(model.config, "_attn_implementation", None)
    if attn_impl == "eager":
        return True
    if attn_impl != INKLING2_RELATIVE_FLEX or not inkling2_triton_attn_enabled():
        return False
    head_dim = getattr(model.config, "head_dim", None)
    swa_head_dim = getattr(model.config, "swa_head_dim", head_dim)
    return (
        inputs_embeds.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and head_dim in (16, 32, 64, 128)
        and swa_head_dim in (16, 32, 64, 128)
    )


def _materialize_messages(dm: _DeferredMessages, prev_blocks: torch.Tensor, prev_hidden: torch.Tensor) -> torch.Tensor:
    prev_mat = getattr(_loop_exec_state, "materializing", False)
    _loop_exec_state.materializing = True
    try:
        return dm.module(prev_blocks, prev_hidden, dm.loop_layer_idx)
    finally:
        _loop_exec_state.materializing = prev_mat


def _loop_layer_call(upstream_call):
    """Supports deferred ``message_input`` recompute inside checkpointed looped layers and per-pass uncheckpointing."""

    @functools.wraps(upstream_call)
    def call(self, *args, **kwargs):
        pass_counts = getattr(_loop_exec_state, "pass_counts", None)
        pass_idx = None
        if pass_counts is not None:
            key = id(self)
            pass_idx = pass_counts.get(key, 0)
            pass_counts[key] = pass_idx + 1
        unchecked = pass_idx is not None and pass_idx in getattr(self, "_halo_unchecked_passes", ())
        if len(args) >= 3 and isinstance(args[2], _DeferredMessages):
            dm = args[2]
            if self.gradient_checkpointing and self.training and not unchecked:

                def _run_deferred(hidden_states, block_states, prev_blocks, prev_hidden, *rest):
                    messages = _materialize_messages(dm, prev_blocks, prev_hidden)
                    prev_gc = self.gradient_checkpointing
                    self.gradient_checkpointing = False
                    try:
                        return nn.Module.__call__(self, hidden_states, block_states, messages, *rest, **kwargs)
                    finally:
                        self.gradient_checkpointing = prev_gc

                return self._gradient_checkpointing_func(
                    _run_deferred, args[0], args[1], dm.block_states, dm.partial_block_states, *args[3:]
                )
            messages = _materialize_messages(dm, dm.block_states, dm.partial_block_states)
            args = (args[0], args[1], messages, *args[3:])
        if unchecked:
            prev_gc = self.gradient_checkpointing
            self.gradient_checkpointing = False
            try:
                return upstream_call(self, *args, **kwargs)
            finally:
                self.gradient_checkpointing = prev_gc
        return upstream_call(self, *args, **kwargs)

    call._halo_loop_call = True
    return call


def _text_model_forward(upstream):
    """Wrap Inkling 2 / Inkling-2-Mini text backbone forward with scoped small-batch CUDA graph capture and
    deferred message recompute / per-pass loop checkpoint tracking."""

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        graphed = run_graphed_inkling2_text_model(
            self,
            upstream,
            args,
            kwargs,
            supports_attention=_supports_cudagraph_attention,
        )
        if graphed is not None:
            return graphed
        if not isinstance(self, inkling2_loop_modeling.Inkling2LoopTextModel) or not self.training:
            return upstream(self, *args, **kwargs)
        loop_layers = self.layers[self.config.loop_layer_index_start : self.config.loop_layer_index_end]
        msg_mod = getattr(self, "message_input", None)
        defer = (
            msg_mod is not None
            and torch.is_grad_enabled()
            and inkling2_recompute_messages_enabled()
            and kwargs.get("cache") is None
            and not kwargs.get("use_cache")
            and not _has_module_hooks(msg_mod)
        )
        has_per_pass = any(getattr(layer, "_halo_unchecked_passes", None) for layer in loop_layers)
        if not defer and not has_per_pass:
            return upstream(self, *args, **kwargs)
        prev = (
            getattr(_loop_exec_state, "pass_counts", None),
            getattr(_loop_exec_state, "recompute_msg_mod", None),
            getattr(_loop_exec_state, "loop_layers", None),
        )
        _loop_exec_state.pass_counts = {}
        _loop_exec_state.recompute_msg_mod = msg_mod if defer else None
        _loop_exec_state.loop_layers = loop_layers
        try:
            return upstream(self, *args, **kwargs)
        finally:
            _loop_exec_state.pass_counts, _loop_exec_state.recompute_msg_mod, _loop_exec_state.loop_layers = prev

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    verify_upstream_parameters(
        cls("QueryProjection").forward,
        ("self", "hidden_states", "position_ids"),
        "_query_projection_forward",
    )
    verify_upstream_parameters(
        cls("KeyValueProjection").forward,
        ("self", "hidden_states", "cache", "conv_mask", "cache_offset", "kwargs"),
        "_key_value_projection_forward",
    )
    verify_upstream_parameters(
        cls("GatedOutputProjection").forward,
        ("self", "attn_output", "hidden_states"),
        "_gated_output_projection_forward",
    )
    experts = cls("Experts")
    verify_upstream_parameters(experts._apply_gate, ("self", "gate_up"), "_expert_gate")
    experts._apply_gate = _expert_gate(experts._apply_gate, cls("SoftcappedSwiGLU"), cls("Softcap"))
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(cls("QueryProjection"), _query_projection_forward)
    patch_layer_forward(cls("KeyValueProjection"), _key_value_projection_forward)
    patch_layer_forward(cls("GatedOutputProjection"), _gated_output_projection_forward)
    full_attn = cls("FullAttention")
    sliding_attn = cls("SlidingAttention")
    patch_layer_forward(full_attn, _attention_qrgs_forward(full_attn.forward, is_full=True))
    patch_layer_forward(sliding_attn, _attention_qrgs_forward(sliding_attn.forward, is_full=False))
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))
    text_model = cls("TextModel")
    patch_layer_forward(text_model, _text_model_forward(text_model.forward))


_SHORT_CONVOLUTIONS = (
    inkling2_modeling.Inkling2ShortConvolution,
    inkling2_loop_modeling.Inkling2LoopShortConvolution,
)
_DYNAMIC_SHORT_CONVOLUTIONS = (
    inkling2_modeling.Inkling2DynamicShortConvolution,
    inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution,
)


def warm_inkling2_short_convolution_kernels(
    model: nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the fused static and dynamic short convolutions for each shape in ``model``, so no rank compiles one
    mid-run. Rank-local; the caller fences it."""
    dynamic_sigs = {
        (module.static_weight.shape[1], module.num_heads, module.conv_kernel_size)
        for module in model.modules()
        if isinstance(module, _DYNAMIC_SHORT_CONVOLUTIONS)
    }
    static_sigs = {
        (module.conv1d.in_channels, module.conv_kernel_size)
        for module in model.modules()
        if isinstance(module, _SHORT_CONVOLUTIONS)
    }
    residual_convs = [
        conv
        for module in model.modules()
        for attr in ("post_attention_convolution", "post_mlp_convolution")
        if isinstance((conv := getattr(module, attr, None)), _SHORT_CONVOLUTIONS)
    ]
    residual_sigs = {(conv.conv1d.in_channels, conv.conv_kernel_size) for conv in residual_convs}
    residual_w_dtypes = tuple(dict.fromkeys(conv.conv1d.weight.dtype for conv in residual_convs)) or None
    if (not dynamic_sigs and not static_sigs) or (device is None and not torch.cuda.is_available()):
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    dtypes = tuple(dict.fromkeys((dtype, torch.float32)))
    if dynamic_sigs:
        for input_dtype in dtypes:
            warm_dynamic_short_convolution_kernels(dynamic_sigs, dtype=input_dtype, device=device)
    if static_sigs:
        warm_short_convolution_kernels(
            static_sigs,
            dtypes=dtypes,
            device=device,
            residual_sigs=residual_sigs,
            residual_weight_dtypes=residual_w_dtypes,
        )


def warm_inkling2_block_residual_kernels(model: nn.Module) -> None:
    """Compile the streaming block-residual readout for each ``(hidden_size, num_queries)`` in ``model``."""
    if not torch.cuda.is_available():
        return
    signatures = {
        (mod.query.shape[-1], 1 if mod.query.ndim == 1 else mod.query.shape[0])
        for mod in model.modules()
        if isinstance(mod, _BLOCK_ATTENTION_RESIDUALS)
    }
    signatures |= {
        (mod.query.shape[-1], mod.query.shape[-2])
        for mod in model.modules()
        if isinstance(mod, inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual)
    }
    if not signatures:
        return
    device = next(
        (p.device for p in model.parameters() if p.device.type == "cuda"),
        torch.device(f"cuda:{torch.cuda.current_device()}"),
    )
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    num_layers = getattr(text_cfg, "num_hidden_layers", None)
    block_size = getattr(text_cfg, "residual_block_size", None) or getattr(text_cfg, "block_size", None) or 1
    max_states = max(16, (2 * num_layers // block_size + 2) if num_layers else 16)
    warm_block_residual_kernels(
        signatures, dtypes=(torch.bfloat16, torch.float32), device=device, max_states=max_states
    )


def warm_inkling2_message_gate_kernels(model: nn.Module) -> None:
    """Compile the fused dual-RMSNorm-cat and message-gate mix(+RMSNorm) kernels at load."""
    if not torch.cuda.is_available():
        return
    gates = [mod for mod in model.modules() if isinstance(mod, inkling2_loop_modeling.Inkling2LoopMessageGate)]
    hidden_sizes = {mod.forget_gate_proj.out_features for mod in gates}
    if not hidden_sizes:
        return
    device = next(
        (p.device for p in model.parameters() if p.device.type == "cuda"),
        torch.device(f"cuda:{torch.cuda.current_device()}"),
    )
    # Gate outputs can be either the gate weight dtype or bf16 under autocast; norm weights follow the model's norms.
    gate_dtypes = tuple(dict.fromkeys((*(mod.forget_gate_proj.weight.dtype for mod in gates), torch.bfloat16)))
    norm_dtypes = tuple(
        dict.fromkeys(
            mod.weight.dtype
            for mod in model.modules()
            if type(mod).__name__ in _RMS_NORM_NAMES and getattr(mod, "weight", None) is not None
        )
    ) or (torch.bfloat16, torch.float32)
    out_dtypes = (
        (torch.bfloat16,) if torch.bfloat16 in gate_dtypes or torch.bfloat16 in norm_dtypes else (torch.float32,)
    )
    warm_message_gate_kernels(
        hidden_sizes,
        dtypes=(torch.bfloat16, torch.float32),
        device=device,
        gate_dtypes=gate_dtypes,
        norm_dtypes=norm_dtypes,
        out_dtypes=out_dtypes,
    )


def warm_inkling2_attention_norm_gate_kernels(model: nn.Module) -> None:
    """Compile the fused L2-clip, unweighted RMSNorm, and sigmoid gate kernels at model load."""
    if not torch.cuda.is_available():
        return
    clip_sigs: set[tuple[int, int, bool, bool, bool]] = set()
    rms_sigs: set[tuple[int, int]] = set()
    query_projs = (inkling2_modeling.Inkling2QueryProjection, inkling2_loop_modeling.Inkling2LoopQueryProjection)
    kv_projs = (inkling2_modeling.Inkling2KeyValueProjection, inkling2_loop_modeling.Inkling2LoopKeyValueProjection)
    rel_biases = (
        inkling2_modeling.Inkling2RelativePositionBias,
        inkling2_loop_modeling.Inkling2LoopRelativePositionBias,
    )
    for mod in model.modules():
        if isinstance(mod, query_projs):
            is_log = isinstance(mod.norm, _LOG_SCALED_L2_CLIPS)
            heads, dim = mod.norm.scale.shape
            clip_sigs.add((heads, dim, True, is_log, True))
        elif isinstance(mod, kv_projs):
            heads = (
                mod.sconv.conv1d.in_channels // mod.head_dim if hasattr(mod.sconv, "conv1d") else mod.sconv.num_heads
            )
            if isinstance(mod.norm, _L2_CLIPS):
                clip_sigs.add((heads, mod.head_dim, False, False, True))
            elif isinstance(mod.norm, _UNWEIGHTED_RMS_NORMS):
                rms_sigs.add((heads, mod.head_dim))
        elif isinstance(mod, rel_biases):
            is_log = isinstance(mod.norm, _LOG_SCALED_L2_CLIPS)
            heads, dim = mod.norm.scale.shape
            clip_sigs.add((heads, dim, True, is_log, False))
    if not (clip_sigs or rms_sigs):
        return
    device = next(
        (p.device for p in model.parameters() if p.device.type == "cuda"),
        torch.device(f"cuda:{torch.cuda.current_device()}"),
    )
    warm_attention_norm_gate_kernels(clip_sigs, rms_sigs, dtypes=(torch.bfloat16, torch.float32), device=device)


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    register_kernel_warmup(warm_inkling2_expert_activation)
    register_kernel_warmup(warm_inkling2_block_residual_kernels)
    register_kernel_warmup(warm_inkling2_message_gate_kernels)
    register_kernel_warmup(warm_inkling2_attention_norm_gate_kernels)
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        loop_cls = getattr(inkling2_loop_modeling, f"Inkling2Loop{name}")
        setattr(loop_cls, FP32_INTERLAYER_RESIDUAL_ATTR, True)
        if not getattr(loop_cls.__call__, "_halo_loop_call", False):
            loop_cls.__call__ = _loop_layer_call(loop_cls.__call__)
