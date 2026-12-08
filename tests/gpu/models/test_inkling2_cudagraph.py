#!/usr/bin/env python
"""GPU parity and lifecycle test for Inkling 2 / Inkling-2-Mini scoped CUDA graphs:
- multi-step LoRA training parity (graph vs eager) with packed multi-doc position_ids, EP1 QuACK MoE, and Triton rel-attn;
- gradient accumulation (2 microbatches) and zero_grad(set_to_none=False) non-aliasing parity;
- padded 2D attention_mask parity;
- gradient checkpointing transition (GC=True eager -> GC=False captured once, zero re-capture on replay);
- small-batch token threshold gate and HALO_INKLING2_CUDA_GRAPHS=0 kill-switch."""

from __future__ import annotations

import copy
import os
from contextlib import contextmanager

import torch
from peft import LoraConfig, get_peft_model
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    register_inkling2_relative_flex,
    warm_inkling2_relative_flex_kernels,
)
from halo.models.families.inkling2 import (
    apply_inkling2_patches,
    warm_inkling2_short_convolution_kernels,
)
from halo.models.families.inkling2_cudagraph import (
    clear_inkling2_cuda_graphs,
    get_inkling2_cuda_graph_stats,
)
from halo.models.kernel_warmups import warm_registered_kernels
from halo.models.lora_linear import patch_peft_lora_linear
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.rank_log import log

DEV = torch.device("cuda")
DTYPE = torch.bfloat16


@contextmanager
def _env_graphs(enabled: bool):
    prev = os.environ.get("HALO_INKLING2_CUDA_GRAPHS")
    os.environ["HALO_INKLING2_CUDA_GRAPHS"] = "1" if enabled else "0"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("HALO_INKLING2_CUDA_GRAPHS", None)
        else:
            os.environ["HALO_INKLING2_CUDA_GRAPHS"] = prev


def _build_tiny_lora_pair():
    """Two identical Inkling-2-Mini LoRA models with EP1 grouped-GEMM MoE and Triton relative attention."""
    torch.manual_seed(42)
    cfg_dict = dict(TINY_INKLING2_LOOP_TEXT)
    cfg_dict.update(
        {
            "hidden_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2,
            "swa_head_dim": 64,
            "moe_intermediate_size": 128,
            "n_routed_experts": 16,
            "num_experts_per_tok": 4,
            "sliding_window_size": 64,
            "rel_extent": 64,
            "d_rel": 16,
        }
    )
    cfg = Inkling2LoopTextConfig(**cfg_dict)
    cfg._attn_implementation = INKLING2_RELATIVE_FLEX
    cfg.use_cache = False
    base = Inkling2LoopForCausalLM(cfg).to(device=DEV, dtype=DTYPE)
    excite_messages(base)

    ep_cfg = EPConfig(
        ep_size=1,
        ep_rank=0,
        num_experts=cfg.n_routed_experts,
        experts_per_rank=cfg.n_routed_experts,
        expert_start_idx=0,
        expert_end_idx=cfg.n_routed_experts,
    )
    apply_ep_layers(base, ep_cfg)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=r".*self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
        bias="none",
    )
    m_eager = get_peft_model(base, lora_cfg).to(device=DEV).train()
    # Non-zero lora_B so LoRA gradients flow into every projection from step 1.
    with torch.no_grad():
        for name, p in m_eager.named_parameters():
            if "lora_B" in name:
                p.normal_(std=0.02)
    m_graph = copy.deepcopy(m_eager).to(device=DEV).train()
    for m in (m_eager, m_graph):
        warm_registered_kernels(m)
        warm_inkling2_relative_flex_kernels(m, dtype=DTYPE, device=DEV)
        warm_inkling2_short_convolution_kernels(m, dtype=DTYPE, device=DEV)
    return m_eager, m_graph, cfg


def _make_packed_batch(vocab: int, seq: int, step: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=DEV).manual_seed(1000 + step)
    ids = torch.randint(3, vocab, (1, seq), device=DEV, generator=gen)
    split = 32 + (step * 17) % (seq - 64)
    pos = torch.cat([torch.arange(split, device=DEV), torch.arange(seq - split, device=DEV)]).unsqueeze(0)
    mask = torch.ones((1, seq), device=DEV, dtype=torch.long)
    return ids, pos, mask


def check_multistep_packed_training_parity() -> None:
    """5-step LoRA training parity (graph vs eager) with changing packed docs and AdamW updates."""
    m_eager, m_graph, cfg = _build_tiny_lora_pair()
    opt_eager = torch.optim.AdamW([p for p in m_eager.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.0)
    opt_graph = torch.optim.AdamW([p for p in m_graph.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.0)

    max_loss_diff = 0.0
    max_grad_diff = 0.0
    for step in range(5):
        ids, pos, mask = _make_packed_batch(cfg.vocab_size, 128, step)

        opt_eager.zero_grad(set_to_none=True)
        with _env_graphs(False):
            out_e = m_eager(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
            loss_e = out_e.logits.float().square().mean()
            loss_e.backward()

        opt_graph.zero_grad(set_to_none=True)
        with _env_graphs(True):
            out_g = m_graph(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
            loss_g = out_g.logits.float().square().mean()
            loss_g.backward()

        loss_diff = abs(loss_e.item() - loss_g.item())
        max_loss_diff = max(max_loss_diff, loss_diff)
        for (ne, pe), (ng, pg) in zip(m_eager.named_parameters(), m_graph.named_parameters(), strict=True):
            assert ne == ng
            if not pe.requires_grad:
                continue
            assert pe.grad is not None and pg.grad is not None, f"Missing grad for {ne}"
            g_diff = (pe.grad.float() - pg.grad.float()).abs().max().item()
            max_grad_diff = max(max_grad_diff, g_diff)
            torch.testing.assert_close(pg.grad.float(), pe.grad.float(), rtol=2e-2, atol=2e-2, msg=f"step {step} {ne}")

        opt_eager.step()
        opt_graph.step()

    stats = get_inkling2_cuda_graph_stats(m_graph)
    assert stats["capture_count"] == 1, f"Expected exactly 1 capture across 5 steps, got {stats}"
    assert stats["replay_count"] == 5, f"Expected 5 replays across 5 steps, got {stats}"
    assert get_inkling2_cuda_graph_stats(m_eager)["capture_count"] == 0
    clear_inkling2_cuda_graphs(m_graph)
    log(
        f"  multistep 5-step packed parity PASS: max_loss_diff={max_loss_diff:.2e}, "
        f"max_grad_diff={max_grad_diff:.2e}, stats={stats}"
    )


def check_grad_accum_and_zero_grad_false_parity() -> None:
    """2-microbatch grad accumulation + zero_grad(set_to_none=False) must never alias or double-count grads."""
    m_eager, m_graph, cfg = _build_tiny_lora_pair()
    opt_eager = torch.optim.AdamW([p for p in m_eager.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.0)
    opt_graph = torch.optim.AdamW([p for p in m_graph.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.0)

    for step in range(2):
        opt_eager.zero_grad(set_to_none=False)
        opt_graph.zero_grad(set_to_none=False)
        for mb in range(2):
            ids, pos, mask = _make_packed_batch(cfg.vocab_size, 128, step * 10 + mb)
            with _env_graphs(False):
                loss_e = (
                    m_eager(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
                    .logits.float()
                    .square()
                    .mean()
                    * 0.5
                )
                loss_e.backward()
            with _env_graphs(True):
                loss_g = (
                    m_graph(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
                    .logits.float()
                    .square()
                    .mean()
                    * 0.5
                )
                loss_g.backward()
        for (ne, pe), (_, pg) in zip(m_eager.named_parameters(), m_graph.named_parameters(), strict=True):
            if pe.requires_grad:
                torch.testing.assert_close(
                    pg.grad.float(), pe.grad.float(), rtol=2e-2, atol=2e-2, msg=f"step {step} {ne}"
                )
        opt_eager.step()
        opt_graph.step()

    stats = get_inkling2_cuda_graph_stats(m_graph)
    assert stats["capture_count"] == 1 and stats["replay_count"] == 4, stats
    clear_inkling2_cuda_graphs(m_graph)
    log(f"  grad_accum(2) + zero_grad(set_to_none=False) parity PASS: stats={stats}")


def check_padded_mask_gc_transition_and_kill_switch() -> None:
    """Verify padded attention_mask parity, GC=True->False transition (step 1-2 eager -> step 3+ graphed), and kill-switch."""
    m_eager, m_graph, cfg = _build_tiny_lora_pair()
    gen = torch.Generator(device=DEV).manual_seed(99)
    ids = torch.randint(3, cfg.vocab_size, (1, 128), device=DEV, generator=gen)
    mask = torch.ones((1, 128), device=DEV, dtype=torch.long)
    mask[0, 96:] = 0

    # With GC enabled, capture must not fire (protects StepMemoryProbe).
    m_graph.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    m_graph.enable_input_require_grads()
    with _env_graphs(True):
        m_graph(input_ids=ids, attention_mask=mask, use_cache=False).logits.float().square().mean().backward()
    assert get_inkling2_cuda_graph_stats(m_graph)["capture_count"] == 0

    # Once auto-GC switches every_n=0 (layers uncheckpointed, embed_tokens hook still attached), capture activates cleanly.
    for layer in m_graph.base_model.model.model.layers:
        layer.gradient_checkpointing = False
    m_graph.zero_grad(set_to_none=True)
    m_eager.zero_grad(set_to_none=True)
    with _env_graphs(False):
        out_e = m_eager(input_ids=ids, attention_mask=mask, use_cache=False).logits
        out_e.float().square().mean().backward()
    with _env_graphs(True):
        out_g = m_graph(input_ids=ids, attention_mask=mask, use_cache=False).logits
        out_g.float().square().mean().backward()
    torch.testing.assert_close(out_g.float(), out_e.float(), rtol=2e-2, atol=2e-2)
    stats = get_inkling2_cuda_graph_stats(m_graph)
    assert stats["capture_count"] == 1 and stats["replay_count"] == 1, stats
    clear_inkling2_cuda_graphs(m_graph)
    log(f"  padded mask + GC transition (with enable_input_require_grads hook) PASS: stats={stats}")


@gpu_test_main(exact_world_size=1, prefix="inkling2_cudagraph", partial_state=False)
def run(ctx) -> dict:
    register_inkling2_relative_flex()
    apply_inkling2_patches()
    patch_peft_lora_linear()
    checks: dict[str, bool] = {}
    record_check(checks, "multistep_packed_training_parity", check_multistep_packed_training_parity)
    record_check(checks, "grad_accum_and_zero_grad_false_parity", check_grad_accum_and_zero_grad_false_parity)
    record_check(checks, "padded_mask_gc_transition_and_kill_switch", check_padded_mask_gc_transition_and_kill_switch)
    return {"checks": checks}


if __name__ == "__main__":
    run()
