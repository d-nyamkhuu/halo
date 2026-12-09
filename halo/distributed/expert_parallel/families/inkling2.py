"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import env_pinned
from halo.kernels.fp32_matmul import linear_fp32
from halo.kernels.fused_glu import GluCombine, verify_glu_combine
from halo.kernels.lowp.dequant_triton import frozen_bank_fast_enabled
from halo.kernels.lowp.mxfp8_grouped_mm import (
    can_run_quack_mxfp8_device,
    expected_rows_per_expert,
    quant_mxfp8_weight_fwd,
)
from halo.kernels.lowp.mxfp8_inkling import (
    can_run_inkling_mxfp8_launch,
    pack_frozen_fp8_weight,
    quack_frozen_softcapped_mxfp8_ffn,
)
from halo.kernels.moe_route_sort import attach_cu_seqlens
from halo.kernels.quack_gated_epilogue import (
    can_run_quack_softcapped_ffn,
    deinterleave_gate_up_inplace,
    interleave_gate_up_inplace,
    quack_frozen_softcapped_ffn,
)
from halo.kernels.quack_grouped_mm import needs_sm90_dynamic_warmup
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP


def _swizzle_mxfp8_bank_scales(scales: torch.Tensor) -> torch.Tensor:
    """Swizzle release MXFP8 scales ``[E, N, K//32]`` into QuACK's blocked ``[E, rn, rk, 32, 4, 4]`` e8m0 layout."""
    e_dim, n_dim, kb = scales.shape
    rn, rk = (n_dim + 127) // 128, (kb + 3) // 4
    s = scales.view(torch.uint8)
    if rn * 128 != n_dim or rk * 4 != kb:
        s = F.pad(s, (0, rk * 4 - kb, 0, rn * 128 - n_dim))
    return s.view(e_dim, rn, 4, 32, rk, 4).permute(0, 1, 4, 3, 2, 5).contiguous().view(torch.float8_e8m0fnu)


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
        self._fp8_frozen_banks = None
        self._mxfp8_launch_decision: bool | None = None

    def _require_unpacked_bf16_weights(self) -> None:
        if getattr(self, "_fp8_frozen_banks", None) is not None:
            raise RuntimeError(
                "BF16 expert weights were released after packing persistent MXFP8 frozen banks; "
                "launch with HALO_FP8_EXPERTS=0 to retain BF16 weights for save, gather, or BF16 fallback."
            )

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

    def _ensure_fp8_frozen_banks(self) -> None:
        if getattr(self, "_fp8_frozen_banks", None) is not None:
            return
        self._ensure_canonical_gate_up()
        with torch.no_grad():
            w_gu = self.gate_up_proj.data
            gu_shape, dev, dt = tuple(w_gu.shape), w_gu.device, w_gu.dtype
            wgu_f, wgu_d = pack_frozen_fp8_weight(w_gu)
            # Release BF16 storage one tensor at a time via zeroed 2-byte placeholders (VRAM-neutral, no C1/M14 leak).
            self.gate_up_proj.data = torch.zeros(1, device=dev, dtype=dt).expand(gu_shape)
            del w_gu
            w_dn = self.down_proj.data
            dn_shape = tuple(w_dn.shape)
            wdn_f, wdn_d = pack_frozen_fp8_weight(w_dn)
            self.down_proj.data = torch.zeros(1, device=dev, dtype=dt).expand(dn_shape)
            del w_dn
            self._fp8_frozen_banks = (wgu_f, wgu_d, wdn_f, wdn_d)

    def _eligible_for_frozen_softcapped_ffn(self, output_dtype: torch.dtype) -> bool:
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
        return isinstance(combine, GluCombine) and combine.name == "softcapped_silu"

    def _resolve_mxfp8_launch_decision(
        self, tokens_per_rank: int, top_k: int, output_dtype: torch.dtype, device: torch.device
    ) -> bool:
        if not self._eligible_for_frozen_softcapped_ffn(output_dtype):
            return False
        expected_m = expected_rows_per_expert(tokens_per_rank, top_k, self.experts_per_rank)
        if self.ep_config.stage_world_size > 1 and dist.is_initialized():
            group = self.ep_config.dp_scope_group
            buf_dev = torch.device("cpu") if dist.get_backend(group) == "gloo" else device
            t_buf = torch.tensor([tokens_per_rank], device=buf_dev, dtype=torch.int64)
            dist.all_reduce(t_buf, op=dist.ReduceOp.SUM, group=group)
            expected_m = (int(t_buf.item()) * top_k * self.ep_size) // (
                self.ep_config.stage_world_size * self.num_experts
            )
        return can_run_inkling_mxfp8_launch(self.gate_up_proj, self.down_proj, expected_m)

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        if getattr(self, "_mxfp8_launch_decision", None) is None and self._use_grouped_mm:
            self._mxfp8_launch_decision = self._resolve_mxfp8_launch_decision(
                flat.shape[0], experts.shape[1], input_dtype, flat.device
            )
        return super()._dispatch_compute_combine(flat, experts, weights, input_dtype)

    def _can_use_quack_gated_epilogue(
        self, sorted_tokens: torch.Tensor, offs: torch.Tensor, output_dtype: torch.dtype
    ) -> bool:
        if not self._eligible_for_frozen_softcapped_ffn(output_dtype):
            return False
        return can_run_quack_softcapped_ffn(
            sorted_tokens, self.gate_up_proj, self.down_proj, offs, ep_size=self.ep_size
        )

    def _ensure_native_mxfp8_frozen_banks(self) -> tuple | None:
        """Lazily pack Small's native MXFP8 frozen banks (layers 40-47) for direct QuACK MXFP8 FFN with zero fwd dequant."""
        cached = getattr(self, "_native_mxfp8_banks", None)
        if cached is not None:
            return None if cached is False else cached
        gu_bank = self.build_frozen_bank("gate_up_proj")
        dn_bank = self.build_frozen_bank("down_proj")
        if (
            not gu_bank.data.is_cuda
            or dn_bank.in_features % 128 != 0
            or dn_bank.out_features % 32 != 0
            or not can_run_quack_mxfp8_device(
                gu_bank.data.device, k_dim=gu_bank.in_features, n_dim=gu_bank.out_features, frozen_weight=True
            )
            or not can_run_quack_mxfp8_device(
                dn_bank.data.device, k_dim=dn_bank.in_features, n_dim=dn_bank.out_features, frozen_weight=True
            )
        ):
            self._native_mxfp8_banks = False
            return None
        # Check free VRAM before caching dgrad MXFP8 weights (dequant peak + 2 dgrad buffers).
        dg_bytes = gu_bank.data.numel() + dn_bank.data.numel()
        temp_bytes = max(gu_bank.data.numel(), dn_bank.data.numel()) * 2
        free_bytes, _ = torch.cuda.mem_get_info(gu_bank.data.device)
        if free_bytes < dg_bytes + temp_bytes + 2 * (1024**3):
            self._native_mxfp8_banks = False
            return None
        with torch.no_grad():
            wgu_f = (gu_bank.data.contiguous(), _swizzle_mxfp8_bank_scales(gu_bank.scales))
            w_gu_bf16 = gu_bank.dequantize_linear().transpose(1, 2)
            _, wgu_dg = quant_mxfp8_weight_fwd(w_gu_bf16, emit_dgrad=True)
            del w_gu_bf16
            wdn_f = (dn_bank.data.contiguous(), _swizzle_mxfp8_bank_scales(dn_bank.scales))
            w_dn_bf16 = dn_bank.dequantize_linear().transpose(1, 2)
            _, wdn_dg = quant_mxfp8_weight_fwd(w_dn_bf16, emit_dgrad=True)
            del w_dn_bf16
            self._native_mxfp8_banks = (wgu_f, wgu_dg, wdn_f, wdn_dg)
        return self._native_mxfp8_banks

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        if self.has_frozen_banks:
            if (
                frozen_bank_fast_enabled()
                and output_dtype == torch.bfloat16
                and not (self._expert_adapters_enabled and bool(self._expert_lora_attrs))
                and self._frozen_formats.get("gate_up_proj") == "mxfp8"
                and self._frozen_formats.get("down_proj") == "mxfp8"
                and isinstance(self._fused_glu_mul, GluCombine)
                and self._fused_glu_mul.name == "softcapped_silu"
            ):
                native_banks = self._ensure_native_mxfp8_frozen_banks()
                if native_banks is not None:
                    combine = self._fused_glu_mul
                    x_bf16 = sorted_tokens if sorted_tokens.dtype == output_dtype else sorted_tokens.to(output_dtype)
                    if x_bf16.stride(-1) != 1:
                        x_bf16 = x_bf16.contiguous()
                    return quack_frozen_softcapped_mxfp8_ffn(
                        x_bf16,
                        native_banks[0][0],
                        native_banks[2][0],
                        offs,
                        sorted_expert_ids,
                        gate_cap=combine.alpha,
                        up_cap=combine.limit,
                        frozen_banks=native_banks,
                    )
            return super()._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, output_dtype)
        decision = getattr(self, "_mxfp8_launch_decision", None)
        if decision is None:
            if getattr(self, "_in_mxfp8_warmup", False):
                use_mxfp8 = self._eligible_for_frozen_softcapped_ffn(output_dtype) and can_run_inkling_mxfp8_launch(
                    self.gate_up_proj, self.down_proj, 1
                )
            else:
                expected_m = sorted_tokens.shape[0] // max(self.experts_per_rank, 1)
                use_mxfp8 = self._eligible_for_frozen_softcapped_ffn(output_dtype) and can_run_inkling_mxfp8_launch(
                    self.gate_up_proj, self.down_proj, expected_m
                )
                self._mxfp8_launch_decision = use_mxfp8
        else:
            use_mxfp8 = decision
        if use_mxfp8:
            if getattr(self, "_mxfp8_launch_decision", None) is True:
                self._ensure_fp8_frozen_banks()
                banks = self._fp8_frozen_banks
            else:
                self._ensure_canonical_gate_up()
                banks = None
            combine = self._fused_glu_mul
            x_bf16 = sorted_tokens if sorted_tokens.dtype == output_dtype else sorted_tokens.to(output_dtype)
            if x_bf16.stride(-1) != 1:
                x_bf16 = x_bf16.contiguous()
            return quack_frozen_softcapped_mxfp8_ffn(
                x_bf16,
                self.gate_up_proj,
                self.down_proj,
                offs,
                sorted_expert_ids,
                gate_cap=combine.alpha,
                up_cap=combine.limit,
                frozen_banks=banks,
            )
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
        self._require_unpacked_bf16_weights()
        if weight_attr == "gate_up_proj":
            self._ensure_canonical_gate_up()
        return super()._expert_base_proj(x, weight_attr, offs, out_dtype)

    def _expert_base_proj_single(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        self._require_unpacked_bf16_weights()
        if weight_attr == "gate_up_proj":
            self._ensure_canonical_gate_up()
        return super()._expert_base_proj_single(idx, x, weight_attr)

    def start_gather_expert_state_dict(self, **kwargs):
        self._require_unpacked_bf16_weights()
        self._ensure_canonical_gate_up()
        return super().start_gather_expert_state_dict(**kwargs)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        self._require_unpacked_bf16_weights()
        self._ensure_canonical_gate_up()
        return super()._save_to_state_dict(destination, prefix, keep_vars)

    def _apply(self, fn, recurse=True):
        self._require_unpacked_bf16_weights()
        if self.has_frozen_banks:
            self._native_mxfp8_banks = None
        return super()._apply(fn, recurse=recurse)

    def _warm_expert_gemm(self, device: torch.device, dtype: torch.dtype, hidden: int) -> None:
        decision = getattr(self, "_mxfp8_launch_decision", None)
        if decision is True:
            self._ensure_fp8_frozen_banks()
        self._in_mxfp8_warmup = True
        try:
            super()._warm_expert_gemm(device, dtype, hidden)
            if device.type != "cuda":
                return
            # Also warm the no_grad (checkpoint-forward) variant so step 1 never compiles mid-step.
            experts = self.experts_per_rank
            tokens = torch.zeros((experts, hidden), device=device, dtype=dtype)
            cu_seqlens = torch.arange(0, experts + 1, device=device, dtype=torch.int32)
            offs = attach_cu_seqlens(cu_seqlens[1:], cu_seqlens)
            expert_ids = torch.arange(experts, device=device)
            if decision is True or (
                decision is None
                and self._eligible_for_frozen_softcapped_ffn(dtype)
                and can_run_inkling_mxfp8_launch(self.gate_up_proj, self.down_proj, 1)
            ):
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
                    self._grouped_expert_ffn(tokens, offs, expert_ids, dtype)
                return
            if not self._can_use_quack_gated_epilogue(tokens, offs, dtype):
                return
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
                self._grouped_expert_ffn(tokens, offs, expert_ids, dtype)
                dev_idx = torch.cuda.current_device() if device.index is None else device.index
                if needs_sm90_dynamic_warmup(dev_idx, ep_size=self.ep_size):
                    with env_pinned("HALO_QUACK_SM90_DYNAMIC", "1"):
                        self._grouped_expert_ffn(tokens, offs, expert_ids, dtype)
        finally:
            self._in_mxfp8_warmup = False


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP
