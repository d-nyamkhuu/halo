"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import env_pinned
from halo.kernels.fp32_matmul import linear_fp32
from halo.kernels.fused_glu import GluCombine, verify_glu_combine
from halo.kernels.moe_route_sort import attach_cu_seqlens
from halo.kernels.quack_gated_epilogue import (
    can_run_quack_softcapped_ffn,
    deinterleave_gate_up_inplace,
    interleave_gate_up_inplace,
    quack_frozen_softcapped_ffn,
)
from halo.kernels.quack_grouped_mm import needs_sm90_dynamic_warmup
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP


class EPInkling2MoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; retain bf16 inputs for backward via ``linear_fp32``."""
        return linear_fp32(flat, self.gate.weight)

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """``Inkling2SoftcappedSwiGLU(gate, up)`` is the whole combine, latched as the fused softcapped kernel at the
        module's two caps once its eager form matches the module bit for bit."""
        act_fn = experts.act_fn
        combine = GluCombine.softcapped_silu(act_fn.gate_softcap.softcap, act_fn.up_softcap.softcap)
        verify_glu_combine(act_fn, combine)
        self.act_fn = act_fn
        self._fused_glu_mul = combine
        self._gate_up_interleaved = False

    def _ensure_canonical_gate_up(self) -> None:
        if getattr(self, "_gate_up_interleaved", False):
            with torch.no_grad():
                deinterleave_gate_up_inplace(self.gate_up_proj.data)
            self._gate_up_interleaved = False

    def _ensure_interleaved_gate_up(self) -> None:
        if not getattr(self, "_gate_up_interleaved", False):
            with torch.no_grad():
                interleave_gate_up_inplace(self.gate_up_proj.data)
            self._gate_up_interleaved = True

    def _can_use_quack_gated_epilogue(
        self, sorted_tokens: torch.Tensor, offs: torch.Tensor, output_dtype: torch.dtype
    ) -> bool:
        if (
            self.has_frozen_banks
            or not self._stores_fused_glu
            or (self._expert_adapters_enabled and bool(self._expert_lora_attrs))
            or (self._lowp is not None and self._lowp.enabled)
            or (self.ep_config.experts_fsdp_managed and self.ep_config.stage_world_size > 1)
            or output_dtype != torch.bfloat16
        ):
            return False
        w_gu = self.gate_up_proj
        w_dn = self.down_proj
        if (
            w_gu.requires_grad
            or w_dn.requires_grad
            or type(w_gu.data) is not torch.Tensor
            or type(w_dn.data) is not torch.Tensor
        ):
            return False
        combine = self._fused_glu_mul
        if not isinstance(combine, GluCombine) or combine.name != "softcapped_silu":
            return False
        return can_run_quack_softcapped_ffn(sorted_tokens, w_gu, w_dn, offs, ep_size=self.ep_size)

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        if self._can_use_quack_gated_epilogue(sorted_tokens, offs, output_dtype):
            self._ensure_interleaved_gate_up()
            combine = self._fused_glu_mul
            x_bf16 = sorted_tokens if sorted_tokens.dtype == output_dtype else sorted_tokens.to(output_dtype)
            if x_bf16.stride(-1) != 1:
                x_bf16 = x_bf16.contiguous()
            return quack_frozen_softcapped_ffn(
                x_bf16,
                self.gate_up_proj,
                self.down_proj,
                offs,
                gate_cap=combine.alpha,
                up_cap=combine.limit,
                ep_size=self.ep_size,
                ensure_interleaved=self._ensure_interleaved_gate_up,
            )
        self._ensure_canonical_gate_up()
        return super()._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, output_dtype)

    def _expert_base_proj(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        if weight_attr == "gate_up_proj":
            self._ensure_canonical_gate_up()
        return super()._expert_base_proj(x, weight_attr, offs, out_dtype)

    def _expert_base_proj_single(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        if weight_attr == "gate_up_proj":
            self._ensure_canonical_gate_up()
        return super()._expert_base_proj_single(idx, x, weight_attr)

    def start_gather_expert_state_dict(self, **kwargs):
        self._ensure_canonical_gate_up()
        return super().start_gather_expert_state_dict(**kwargs)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        self._ensure_canonical_gate_up()
        return super()._save_to_state_dict(destination, prefix, keep_vars)

    def _warm_expert_gemm(self, device: torch.device, dtype: torch.dtype, hidden: int) -> None:
        super()._warm_expert_gemm(device, dtype, hidden)
        if device.type != "cuda":
            return
        # Also warm the no_grad (store_d=False) checkpoint-forward QuACK epilogue variant so step 1
        # never triggers an in-step CuTe-DSL compile under activation checkpointing.
        experts = self.experts_per_rank
        tokens = torch.zeros((experts, hidden), device=device, dtype=dtype)
        cu_seqlens = torch.arange(0, experts + 1, device=device, dtype=torch.int32)
        offs = attach_cu_seqlens(cu_seqlens[1:], cu_seqlens)
        expert_ids = torch.arange(experts, device=device)
        if not self._can_use_quack_gated_epilogue(tokens, offs, dtype):
            return
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
            self._grouped_expert_ffn(tokens, offs, expert_ids, dtype)
            dev_idx = torch.cuda.current_device() if device.index is None else device.index
            if needs_sm90_dynamic_warmup(dev_idx, ep_size=self.ep_size):
                with env_pinned("HALO_QUACK_SM90_DYNAMIC", "1"):
                    self._grouped_expert_ffn(tokens, offs, expert_ids, dtype)


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP
