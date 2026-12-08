"""EP layer for Nemotron-H MoE: gateless experts on a latent, which is what travels between the ranks."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.nn as nn
from transformers.activations import ReLUSquaredActivation

from halo.distributed.expert_parallel.moe_layer.compute import ep_wgrad_overlap_enabled
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.fp32_matmul import linear_fp32
from halo.kernels.lowp.mxfp8_grouped_mm import expected_rows_per_expert
from halo.kernels.lowp.mxfp8_nemotron import can_run_nemotron_mxfp8_launch, quack_nemotron_mxfp8_ffn
from halo.kernels.moe_route_sort import attach_cu_seqlens
from halo.kernels.squared_relu import squared_relu
from halo.log import report_backend
from halo.models.moe.family_specs import NEMOTRON_H


class EPNemotronHMoELayer(EPGroupLimitedMoELayerBase):
    """EP layer for ``NemotronHMoE``. Routing reads the hidden state, while ``fc1_latent_proj`` and
    ``fc2_latent_proj`` stay replicated around the dispatch, so the wire and the experts run at the latent's width. The
    expert-TP sums sit inside that span: the FFN stays linear over its intermediate axis, whose relu2 is elementwise."""

    HF_MODULE_NAMES = ("NemotronHMoE",)
    FAMILY = NEMOTRON_H

    # The router's module never runs here, and the modeling has no aux loss to lose: the bias is the one balancing.
    SEVERS_AUX_LOSS = True

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The latent; the router's input width is the hidden state's, which never reaches the wire."""
        return experts.up_proj.shape[2]

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        super()._adopt_expert_compute(original_layer, experts)
        self.fc1_latent_proj = original_layer.fc1_latent_proj
        self.fc2_latent_proj = original_layer.fc2_latent_proj
        # Only these EP layouts warm the activation before expert compute.
        self._squared_relu = (self._use_grouped_mm or self.ep_size > 1) and type(self.act_fn) is ReLUSquaredActivation
        self._mxfp8_launch_decision: bool | None = None

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        start, end = self._local_expert_range(weights_already_sharded)
        up = experts.up_proj.data[start:end]  # [E, M, L]
        down = experts.down_proj.data[start:end]  # [E, L, M]
        if self.expert_tp_size > 1:
            up, down = self._etp_narrow(up, 1), self._etp_narrow(down, 2)
        self.up_proj = nn.Parameter(up.transpose(1, 2).contiguous())
        self.down_proj = nn.Parameter(down.transpose(1, 2).contiguous())

    def _expert_activation(self, tokens: torch.Tensor) -> torch.Tensor:
        """Autocast off: its relu2 squares, which autocast returns in fp32, and ``grouped_mm`` casts nothing back. On
        CUDA relu2 runs one kernel each way, bit for bit the eager form's."""
        if self._squared_relu and tokens.is_cuda and tokens.dtype in (torch.float32, torch.bfloat16, torch.float16):
            return squared_relu(tokens)
        with torch.amp.autocast("cuda", enabled=False):
            return self.act_fn(tokens)

    def _eligible_for_mxfp8(self, output_dtype: torch.dtype) -> bool:
        if (
            not self._squared_relu
            or (self._expert_adapters_enabled and bool(self._expert_lora_attrs))
            or (self._lowp is not None and self._lowp.enabled)
            or (self.ep_config.experts_fsdp_managed and self.ep_config.stage_world_size > 1)
            or output_dtype != torch.bfloat16
        ):
            return False
        return type(self.up_proj.data) is torch.Tensor and type(self.down_proj.data) is torch.Tensor

    def _mxfp8_weight_cacheable(self) -> bool:
        return self._lowp_weight_cacheable and not (
            self.ep_config.experts_fsdp_managed and self.ep_config.stage_world_size > 1
        )

    def _resolve_mxfp8_launch_decision(
        self, tokens_per_rank: int, top_k: int, output_dtype: torch.dtype, device: torch.device
    ) -> bool:
        if not self._eligible_for_mxfp8(output_dtype):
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
        return can_run_nemotron_mxfp8_launch(
            self.up_proj, self.down_proj, expected_m, weight_cacheable=self._mxfp8_weight_cacheable()
        )

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        decision = getattr(self, "_mxfp8_launch_decision", None)
        if decision is None and not getattr(self, "_in_mxfp8_warmup", False):
            expected_m = sorted_tokens.shape[0] // max(self.experts_per_rank, 1)
            decision = self._eligible_for_mxfp8(output_dtype) and can_run_nemotron_mxfp8_launch(
                self.up_proj, self.down_proj, expected_m, weight_cacheable=self._mxfp8_weight_cacheable()
            )
            self._mxfp8_launch_decision = decision
        if decision is True:
            x_bf16 = sorted_tokens if sorted_tokens.dtype == output_dtype else sorted_tokens.to(output_dtype)
            if x_bf16.stride(-1) != 1:
                x_bf16 = x_bf16.contiguous()
            overlap_wgrad = self.ep_size > 1 and self.expert_tp_size == 1 and ep_wgrad_overlap_enabled()
            if self.ep_size > 1 and self.expert_tp_size == 1:
                report_backend("wgrad_overlap", "on" if overlap_wgrad else "off")
            cacheable = False if getattr(self, "_in_mxfp8_warmup", False) else self._mxfp8_weight_cacheable()
            return quack_nemotron_mxfp8_ffn(
                x_bf16,
                self.up_proj,
                self.down_proj,
                offs,
                sorted_expert_ids,
                ep_size=self.ep_size,
                weight_cacheable=cacheable,
                overlap_weight_grad=overlap_wgrad and not getattr(self, "_in_mxfp8_warmup", False),
            )
        return super()._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, output_dtype)

    def _warm_expert_gemm(self, device: torch.device, dtype: torch.dtype, hidden: int) -> None:
        decision = getattr(self, "_mxfp8_launch_decision", None)
        self._in_mxfp8_warmup = True
        try:
            super()._warm_expert_gemm(device, dtype, hidden)
            if device.type != "cuda" or decision is False:
                return
            if decision is None and not (
                self._eligible_for_mxfp8(dtype)
                and can_run_nemotron_mxfp8_launch(
                    self.up_proj, self.down_proj, 1 << 20, weight_cacheable=self._mxfp8_weight_cacheable()
                )
            ):
                return
            experts = self.experts_per_rank
            tokens = torch.zeros((experts, hidden), device=device, dtype=dtype, requires_grad=True)
            cu_seqlens = torch.arange(0, experts + 1, device=device, dtype=torch.int32)
            offs = attach_cu_seqlens(cu_seqlens[1:], cu_seqlens)
            expert_ids = torch.arange(experts, device=device, dtype=torch.int32)
            if decision is None:
                trainable = [p for p in (self.up_proj, self.down_proj) if p.requires_grad]
                out = quack_nemotron_mxfp8_ffn(
                    tokens,
                    self.up_proj,
                    self.down_proj,
                    offs,
                    expert_ids,
                    ep_size=self.ep_size,
                    weight_cacheable=False,
                )
                torch.autograd.grad(out.sum(), [tokens, *trainable], allow_unused=True)
            # Warm the no_grad (emit_bf16=False) checkpoint-forward specialization too so step 1 never compiles mid-step.
            with torch.no_grad():
                quack_nemotron_mxfp8_ffn(
                    tokens.detach(),
                    self.up_proj,
                    self.down_proj,
                    offs,
                    expert_ids,
                    ep_size=self.ep_size,
                    weight_cacheable=False,
                )
        finally:
            self._in_mxfp8_warmup = False

    def _glu_ffn(self, x: torch.Tensor, proj: Callable[[torch.Tensor, str], torch.Tensor]) -> torch.Tensor:
        return proj(self._expert_activation(proj(x, "up_proj")), "down_proj")

    def _glu_combine_name(self) -> str:
        return "none (gateless)"

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        return self._expert_activation(gate_up)

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """Use the native fp32 router projection and save the original inputs for backward."""
        return linear_fp32(flat, self.gate.weight)

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        if getattr(self, "_mxfp8_launch_decision", None) is None and self._use_grouped_mm:
            self._mxfp8_launch_decision = self._resolve_mxfp8_launch_decision(
                flat.shape[0], experts.shape[1], input_dtype, flat.device
            )
        routed = super()._dispatch_compute_combine(self.fc1_latent_proj(flat), experts, weights, input_dtype)
        return self.fc2_latent_proj(routed)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )
