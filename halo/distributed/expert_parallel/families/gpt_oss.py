"""EP layer for GptOss MoE (interleaved fused experts with bias)."""

from __future__ import annotations

from functools import wraps

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.gpt_oss import modeling_gpt_oss

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.env import env_flag
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.fused_router import (
    can_fuse_router_shape,
    fused_softmax_topk_router,
    warm_fused_router_kernels,
)
from halo.kernels.gptoss_glu import fused_interleaved_bias_gptoss_glu
from halo.kernels.moe_permute import MoEExpertBiasGather
from halo.log import report_backend
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.models.moe.expert_layout import split_interleaved_gate_up
from halo.models.moe.family_specs import GPT_OSS
from halo.models.upstream.upstream_guard import verify_upstream_parameters


def gptoss_packed_gate_up_enabled() -> bool:
    """Whether GPT-OSS grouped GEMM keeps interleaved ``gate_up_proj`` packed (default on)."""
    return env_flag("HALO_GPTOSS_PACKED_GATE_UP", True)


def _is_fused_router_eligible(router: nn.Module) -> bool:
    """True when ``router`` exposes ``weight`` directly without PEFT wrapping or an instance forward override."""
    return (
        not torch.compiler.is_compiling()
        and hasattr(router, "weight")
        and not hasattr(router, "base_layer")
        and not hasattr(router, "modules_to_save")
        and not hasattr(router, "lora_A")
        and "forward" not in router.__dict__
    )


def _fused_router_forward(original):
    @wraps(original)
    def forward(self, hidden_states: torch.Tensor):
        top_k = getattr(self, "_halo_ep_fused_router_top_k", None)
        if top_k is not None and _is_fused_router_eligible(self):
            flat_in = hidden_states.reshape(-1, hidden_states.shape[-1])
            if can_fuse_router_shape(flat_in.shape[0], self.weight.shape[0], top_k, flat_in.device, flat_in.dtype):
                rb = getattr(self, "bias", None)
                logits = F.linear(flat_in, self.weight, rb if rb is None else rb.to(flat_in.dtype))
                experts, weights = fused_softmax_topk_router(logits, top_k)
                report_backend("router", "fused_softmax", via="module_call")
                return logits, weights, experts
        return original(self, hidden_states)

    return forward


def patch_gpt_oss_router() -> None:
    """Install the fused softmax top-k path once on ``GptOssTopKRouter.forward`` through ``patch_layer_forward``."""
    cls = modeling_gpt_oss.GptOssTopKRouter
    if getattr(cls.forward, "_halo_fused_router", False):
        return
    verify_upstream_parameters(cls.forward, ("self", "hidden_states"), "patch_gpt_oss_router")
    wrapped = _fused_router_forward(cls.forward)
    wrapped._halo_fused_router = True
    patch_layer_forward(cls, wrapped)


class EPGptOssMoELayer(EPMoELayerBase):
    HF_MODULE_NAMES = ("GptOssMLP",)
    FAMILY = GPT_OSS

    SUPPORTS_BIAS_BALANCING = True

    _ROUTER_ATTR = "router"

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """GptOss latches its own interleaved clamped-SwiGLU combine instead of an activation. ``alpha`` and ``limit``
        are attributes, since a substituted default corrupts every expert's clamp."""
        self._gptoss_glu = GluCombine.gptoss(experts.alpha, experts.limit)
        if isinstance(self.router, modeling_gpt_oss.GptOssTopKRouter):
            patch_gpt_oss_router()
            self.router._halo_ep_fused_router_top_k = self.top_k

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False):
        """``gate_up_proj`` is interleaved ``[g0,u0,g1,u1,...]``. Packed grouped GEMM keeps it interleaved by default;
        ``HALO_GPTOSS_PACKED_GATE_UP=0``, expert LoRA, and ETP store it de-interleaved. Expert biases are optional."""
        self._require_fused_experts(experts)
        start, end = self._local_expert_range(weights_already_sharded)

        if self.expert_tp_size > 1:
            self._adopt_expert_params_tp(experts, start, end)
            return

        local_gate_up = experts.gate_up_proj.data[start:end]
        packed_grouped = gptoss_packed_gate_up_enabled() and self.ep_config.expert_lora is None
        if self._use_grouped_mm and not packed_grouped:
            gate, up = split_interleaved_gate_up(local_gate_up)
            self.gate_proj_gmm = nn.Parameter(gate.contiguous())
            self.up_proj_gmm = nn.Parameter(up.contiguous())
            if getattr(experts, "gate_up_proj_bias", None) is not None:
                gate_bias, up_bias = split_interleaved_gate_up(experts.gate_up_proj_bias.data[start:end])
                self.gate_proj_gmm_bias = nn.Parameter(gate_bias.contiguous())
                self.up_proj_gmm_bias = nn.Parameter(up_bias.contiguous())
        else:
            self.gate_up_proj = nn.Parameter(local_gate_up.clone())
            if getattr(experts, "gate_up_proj_bias", None) is not None:
                self.gate_up_proj_bias = nn.Parameter(experts.gate_up_proj_bias.data[start:end].clone())

        self.down_proj = nn.Parameter(experts.down_proj.data[start:end].clone())
        if getattr(experts, "down_proj_bias", None) is not None:
            self.down_proj_bias = nn.Parameter(experts.down_proj_bias.data[start:end].clone())

    def _adopt_expert_params_tp(self, experts: nn.Module, start: int, end: int):
        """ETP-sharded params: de-interleave gate_up, shard the intermediate dim; ``down_proj`` shards on dim 1."""
        tp_rank = self.expert_tp_rank

        # [E, H, 2M] → two [E, H, M]; the biases likewise [E, 2M] → two [E, M].
        gate, up = split_interleaved_gate_up(experts.gate_up_proj.data[start:end])
        self.gate_proj = nn.Parameter(self._etp_narrow(gate.contiguous(), 2).clone())
        self.up_proj = nn.Parameter(self._etp_narrow(up.contiguous(), 2).clone())

        if getattr(experts, "gate_up_proj_bias", None) is not None:
            gate_bias, up_bias = split_interleaved_gate_up(experts.gate_up_proj_bias.data[start:end])
            self.gate_proj_bias = nn.Parameter(self._etp_narrow(gate_bias.contiguous(), 1).clone())
            self.up_proj_bias = nn.Parameter(self._etp_narrow(up_bias.contiguous(), 1).clone())

        full_down = experts.down_proj.data[start:end]
        self.down_proj = nn.Parameter(self._etp_narrow(full_down, 1).clone())

        if getattr(experts, "down_proj_bias", None) is not None and tp_rank == 0:
            self.down_proj_bias = nn.Parameter(experts.down_proj_bias.data[start:end].clone())

    def _glu_combine_name(self) -> str:
        """Never reaches the base GLU seam; every path calls its latched combine, eager under ``HALO_FUSED_GLU=0``."""
        return self._gptoss_glu.name if fused_glu_enabled() else "eager"

    def _gate_weights_at(self, router_logits: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """``GptOssTopKRouter`` weights at ``indices``: the softmax over the selected logits."""
        return F.softmax(router_logits.float().gather(-1, indices), dim=-1)

    def _warm_expert_kernels(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
        super()._warm_expert_kernels(device, dtype, hidden, top_k)
        if device.type == "cuda" and not self._router_kernels_warmed:
            warm_fused_router_kernels(self.num_experts, self.top_k, device, kind="softmax", dtype=dtype)
            self._router_kernels_warmed = True

    def _route_with_bias(self, router_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Balanced routing through the adopted native ``router.bias``, entering via ``F.linear`` as at serving, so
        selection is the native top-k over bias-inclusive logits."""
        # The adopted bias integrates sign-steps in fp32 but F.linear rejects a mixed-dtype bias, and under
        # ep1+fsdp_shard_ep1_experts the router computes in bf16, so cast at the read. ``None``-safe for a
        # transient-fallback route on a bias-less router.
        bias = self.router.bias
        logits = F.linear(router_input, self.router.weight, bias if bias is None else bias.to(router_input.dtype))
        experts, weights = self._biased_route(logits)
        return logits, weights, experts.long()

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, H = hidden_states.shape
        input_dtype = hidden_states.dtype
        flat = hidden_states.view(-1, H)

        bias = getattr(self, BALANCING_BIASES_ATTR, None)
        with torch.amp.autocast("cuda", enabled=False):
            router_input = self._router_input(flat)
            if bias is not None:
                logits, weights, experts = self._route_with_bias(router_input)
            else:
                router_out = self.router(router_input)
                if not (isinstance(router_out, tuple) and len(router_out) == 3):
                    raise RuntimeError(
                        f"GptOss router returned {type(router_out)} (expected a 3-tuple of "
                        f"logits/scores/indices) — transformers changed the router contract; "
                        f"update EPGptOssMoELayer."
                    )
                logits, weights, experts = router_out
                experts, weights = self._replay_router_choice(logits, experts.long(), weights.float())

        result = self._dispatch_compute_combine(flat, experts, weights, input_dtype)
        return result.view(B, S, H), logits.to(input_dtype)

    def _scoped_graph_router(self) -> nn.Module | None:
        """Return ``self.router`` when this EP MoE layer's pre-dispatch routing can join the layer's CUDA graph."""
        if (
            getattr(self, BALANCING_BIASES_ATTR, None) is not None
            or self._forced_topk_indices is not None
            or self._capture_routing
            or self.expert_tp_size != 1
            or self._forward_pre_hooks
            or self._backward_pre_hooks
            or self._backward_hooks
            or any(
                getattr(h, "__module__", "") != "halo.models.moe.router_aux_gradient"
                for h in self._forward_hooks.values()
            )
        ):
            return None
        return self.router

    def _route_for_scoped_graph(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure sync-free routing + pre-dispatch prep captured inside the decoder layer's CUDA graph."""
        flat = hidden_states.view(-1, hidden_states.shape[-1])
        with torch.amp.autocast("cuda", enabled=False):
            logits, weights, experts = self.router.forward(self._router_input(flat))
        idx_dtype = getattr(self.dispatcher, "_topk_idx_dtype", torch.long)
        weights, experts = weights.float().contiguous(), experts.to(idx_dtype).contiguous()
        self._record_expert_load(experts)
        return self.dispatcher.pre_pad(flat), logits, weights, experts

    def _finish_from_scoped_graph(
        self,
        dispatch_x: torch.Tensor,
        logits: torch.Tensor,
        weights: torch.Tensor,
        experts: torch.Tensor,
        out_shape: torch.Size,
    ) -> torch.Tensor:
        """Fire router output-recording hooks outside the graph, then run eager DeepEP dispatch/experts/combine."""
        if self.router._forward_hooks:
            raw_flat = dispatch_x[:, : self.hidden_dim] if dispatch_x.shape[-1] != self.hidden_dim else dispatch_x
            router_in = self._router_input(raw_flat)
            for hook in self.router._forward_hooks.values():
                hook(self.router, (router_in,), (logits, weights, experts))
        return self._dispatch_compute_combine(dispatch_x, experts, weights, dispatch_x.dtype, load_recorded=True).view(
            out_shape
        )

    def _expert_forward(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        """One local expert from this rank's layout: ETP keeps gate/up de-interleaved, every other mode interleaved."""
        if self.expert_tp_size > 1:
            gated = self._gptoss_glu(
                self._proj_with_bias(idx, x, "gate_proj"), self._proj_with_bias(idx, x, "up_proj")
            )
        else:
            gated = self._gptoss_glu(*split_interleaved_gate_up(self._proj_with_bias(idx, x, "gate_up_proj")))
        return self._proj_with_bias(idx, gated, "down_proj")

    def _proj_with_bias(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        out = self._expert_proj_single(idx, x, weight_attr)
        bias = getattr(self, f"{weight_attr}_bias", None)
        return out if bias is None else out + bias[idx]

    def _deinterleaved_gate_up_attrs(self) -> tuple[str, str]:
        return ("gate_proj_gmm", "up_proj_gmm") if hasattr(self, "gate_proj_gmm") else ("gate_proj", "up_proj")

    def _unpermute_bias(self) -> torch.Tensor | None:
        return getattr(self, "down_proj_bias", None)

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Grouped GEMM expert FFN: packed interleaved fused bias+GLU by default, else eager bias gather;
        ``down_proj_bias`` fuses into unpermute."""
        if hasattr(self, "gate_up_proj"):
            raw_gate_up = self._expert_proj(sorted_tokens, "gate_up_proj", offs, output_dtype)
            gated = fused_interleaved_bias_gptoss_glu(
                raw_gate_up,
                getattr(self, "gate_up_proj_bias", None),
                sorted_expert_ids,
                offs,
                self._gptoss_glu.alpha,
                self._gptoss_glu.limit,
            )
            if raw_gate_up.is_cuda and fused_glu_enabled() and raw_gate_up.dtype != torch.float64:
                report_backend("glu", "gptoss_interleaved")
            return self._expert_proj(gated.to(output_dtype), "down_proj", offs, output_dtype)
        gate_attr, up_attr = self._deinterleaved_gate_up_attrs()
        gate = self._grouped_proj_with_bias(sorted_tokens, gate_attr, offs, output_dtype, sorted_expert_ids)
        up = self._grouped_proj_with_bias(sorted_tokens, up_attr, offs, output_dtype, sorted_expert_ids)
        gated = self._gptoss_glu(gate, up)
        return self._expert_proj(gated.to(output_dtype), "down_proj", offs, output_dtype)

    def _grouped_proj_with_bias(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype, eids: torch.Tensor
    ) -> torch.Tensor:
        out = self._expert_proj(x, weight_attr, offs, out_dtype)
        bias = getattr(self, f"{weight_attr}_bias", None)
        return out if bias is None else out + MoEExpertBiasGather.apply(bias, eids, offs)

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        """Skip the unused ``fused_glu`` warm on the packed grouped-GEMM path (``_warm_expert_gemm`` already warms
        ``fused_interleaved_bias_gptoss_glu``); keep warming ``self._gptoss_glu`` for de-interleaved and loop paths."""
        if self._use_grouped_mm and hasattr(self, "gate_up_proj"):
            return gate_up
        if self._use_grouped_mm or self.expert_tp_size > 1:
            gate, up = (half.contiguous() for half in gate_up.chunk(2, dim=-1))
        else:
            gate, up = split_interleaved_gate_up(gate_up)
        return self._gptoss_glu(gate, up)
