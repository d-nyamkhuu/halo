#!/usr/bin/env python
"""Packed varlen micro-batches in OfflineGRPOTrainer: equivalence on chunked and full-logits paths, varlen markers,
model-eligibility gating, and Hopper flash-attention selection."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from transformers import Gemma2Config, PretrainedConfig, Qwen3Config, Qwen3ForCausalLM

from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.segment_markers import SegmentMarkers
from halo.trainers.grpo.offline import offline_rules
from halo.trainers.grpo.offline.offline_rules import can_pack_offline_model, offline_packed_attn_implementation
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.packed_forward import build_packed_rows
from tests.common.models import TINY_QWEN3_CONFIG

SEED = 23
PROMPT_LENS = (5, 3, 7)
COMPLETION_LENS = (6, 4, 2)


def _tiny_model():
    torch.manual_seed(SEED)
    return Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG)).float().train()


def _collated_batch(vocab_size: int):
    torch.manual_seed(SEED + 1)
    max_p, max_c = max(PROMPT_LENS), max(COMPLETION_LENS)
    input_ids = torch.zeros(len(PROMPT_LENS), max_p + max_c, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for i, (p_len, c_len) in enumerate(zip(PROMPT_LENS, COMPLETION_LENS, strict=True)):
        tokens = torch.randint(1, vocab_size, (p_len + c_len,))
        input_ids[i, max_p - p_len : max_p + c_len] = tokens
        attention_mask[i, max_p - p_len : max_p + c_len] = 1
    return input_ids, attention_mask, max_c


def _stub_trainer(model, *, chunked: bool, packed: bool) -> OfflineGRPOTrainer:
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer.model = model
    trainer._use_chunked_grpo_logprobs = chunked
    trainer._pp_runner = None
    trainer._packs_offline_rows = packed
    trainer.temperature = 1.0
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda m, **kw: m)
    trainer.args = SimpleNamespace(policy_gradient_formulation="reinforce")
    trainer.beta = 0.0
    return trainer


@pytest.mark.parametrize("chunked", [False, True], ids=["full_logits", "chunked"])
def test_packed_offline_scoring_matches_unpacked_forward_and_backward(chunked):
    grads = {}
    logps = {}
    for packed in (False, True):
        model = _tiny_model()
        input_ids, attention_mask, keep = _collated_batch(model.config.vocab_size)
        trainer = _stub_trainer(model, chunked=chunked, packed=packed)
        out = trainer._get_per_token_logps(model, input_ids, attention_mask, keep)
        completion_mask = attention_mask[:, -keep:].float()
        logps[packed] = (out * completion_mask).detach().clone()
        (out * completion_mask).sum().backward()
        grads[packed] = {
            "lm_head": model.lm_head.weight.grad.clone(),
            "embed": model.model.embed_tokens.weight.grad.clone(),
            "q_proj": model.model.layers[0].self_attn.q_proj.weight.grad.clone(),
        }
    torch.testing.assert_close(logps[True], logps[False], atol=1e-4, rtol=1e-4)
    for name in grads[False]:
        torch.testing.assert_close(grads[True][name], grads[False][name], atol=1e-4, rtol=1e-4, msg=name)


def test_build_packed_rows_emit_varlen_adds_cu_seq_lens_for_multi_row_only():
    ids = torch.tensor([[0, 11, 12, 13], [21, 22, 23, 24]])
    rows = build_packed_rows(ids, [(1, 4), (0, 4)], [2, 2], SegmentMarkers(seq_idx=True), emit_varlen=True)
    assert rows.kwargs["seq_idx"].tolist() == [[0, 0, 0, 1, 1, 1, 1]]
    assert rows.kwargs["cu_seq_lens_q"].tolist() == [0, 3, 7]
    assert rows.kwargs["cu_seq_lens_k"].tolist() == [0, 3, 7]
    assert rows.kwargs["max_length_q"] == 4
    assert rows.kwargs["max_length_k"] == 4

    single = build_packed_rows(
        torch.tensor([[5, 6, 7]]), [(0, 3)], [2], SegmentMarkers(seq_idx=True), emit_varlen=True
    )
    assert single.kwargs == {}


def _fake_model(config, attn_impl: str, *, live_sinks: bool = False):
    config._attn_implementation = attn_impl
    model = SimpleNamespace(config=config)
    return model, live_sinks


def test_can_pack_offline_model_gates_backends_and_live_sinks(monkeypatch):
    monkeypatch.delenv("HALO_OFFLINE_GRPO_PACK", raising=False)
    qwen_fa3 = SimpleNamespace(config=Qwen3Config(_attn_implementation="flash_attention_3"))
    qwen_sdpa = SimpleNamespace(config=Qwen3Config(_attn_implementation="sdpa"))
    with mock.patch.object(offline_rules, "has_live_attention_sinks", return_value=False):
        assert can_pack_offline_model(qwen_fa3) is True
        assert can_pack_offline_model(qwen_sdpa) is False

    # Live sinks are admitted only on FA4, refused on FA3/flex_attention.
    with mock.patch.object(offline_rules, "has_live_attention_sinks", return_value=True):
        assert can_pack_offline_model(SimpleNamespace(config=Qwen3Config(_attn_implementation="flash_attention_4")))
        assert not can_pack_offline_model(
            SimpleNamespace(config=Qwen3Config(_attn_implementation="flash_attention_3"))
        )
        assert not can_pack_offline_model(SimpleNamespace(config=Qwen3Config(_attn_implementation="flex_attention")))

    # The kill switch keeps padded scoring.
    monkeypatch.setenv("HALO_OFFLINE_GRPO_PACK", "0")
    with mock.patch.object(offline_rules, "has_live_attention_sinks", return_value=False):
        assert can_pack_offline_model(qwen_fa3) is False


class _RemoteConfig(PretrainedConfig):
    model_type = "halo_test_offline_remote"


def test_offline_packed_attn_implementation_upgrades_flash_capable_packable_runs(monkeypatch):
    monkeypatch.delenv("HALO_OFFLINE_GRPO_PACK", raising=False)
    model_cfg = SimpleNamespace(attn_implementation=None)
    run_cfg = SimpleNamespace(
        use_cpu=False,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=1,
        bf16=True,
        fp16=False,
    )
    pc = ParallelismConfig()

    for preferred in ("flash_attention_3", "flash_attention_2", "flash_attention_4"):
        with (
            mock.patch.object(offline_rules.torch.cuda, "is_available", return_value=True),
            mock.patch.object(offline_rules, "supports_flash_attention", return_value=True),
            mock.patch.object(offline_rules, "preferred_flash_impl", return_value=preferred),
            mock.patch.object(offline_rules, "fetch_checkpoint_config", return_value=Qwen3Config()),
        ):
            assert (
                offline_packed_attn_implementation(model_cfg, run_cfg, parallelism_config=pc, default_attn="sdpa")
                is None
            )

    with (
        mock.patch.object(offline_rules.torch.cuda, "is_available", return_value=True),
        mock.patch.object(offline_rules, "supports_flash_attention", return_value=True),
        mock.patch.object(offline_rules, "preferred_flash_impl", return_value="flash_attention_2"),
        mock.patch.object(offline_rules, "fetch_checkpoint_config", return_value=Qwen3Config()),
    ):
        # Kill-switch disables packing upgrade and can_pack_offline_model.
        monkeypatch.setenv("HALO_OFFLINE_GRPO_PACK", "0")
        assert (
            offline_packed_attn_implementation(model_cfg, run_cfg, parallelism_config=pc, default_attn="sdpa")
            == "sdpa"
        )
        assert not can_pack_offline_model(
            SimpleNamespace(config=Qwen3Config(_attn_implementation="flash_attention_2"))
        )
        monkeypatch.delenv("HALO_OFFLINE_GRPO_PACK", raising=False)

        # Pinned attention, batch=1, use_cpu, CP, and non-packable configs keep default_attn.
        assert (
            offline_packed_attn_implementation(
                SimpleNamespace(attn_implementation="sdpa"), run_cfg, parallelism_config=pc, default_attn="sdpa"
            )
            == "sdpa"
        )
        assert (
            offline_packed_attn_implementation(
                model_cfg,
                SimpleNamespace(**{**vars(run_cfg), "per_device_train_batch_size": 1}),
                parallelism_config=pc,
                default_attn="sdpa",
            )
            == "sdpa"
        )
        assert (
            offline_packed_attn_implementation(
                model_cfg,
                SimpleNamespace(**{**vars(run_cfg), "use_cpu": True}),
                parallelism_config=pc,
                default_attn="sdpa",
            )
            == "sdpa"
        )

    # Pre-SM80 GPUs without FlashAttention keep sdpa.
    with (
        mock.patch.object(offline_rules.torch.cuda, "is_available", return_value=True),
        mock.patch.object(offline_rules, "supports_flash_attention", return_value=False),
    ):
        assert (
            offline_packed_attn_implementation(model_cfg, run_cfg, parallelism_config=pc, default_attn="sdpa")
            == "sdpa"
        )

    softcapped = Gemma2Config(hidden_size=4608, num_attention_heads=32, num_key_value_heads=16, head_dim=128)
    for blocked in (softcapped, _RemoteConfig()):
        with (
            mock.patch.object(offline_rules.torch.cuda, "is_available", return_value=True),
            mock.patch.object(offline_rules, "supports_flash_attention", return_value=True),
            mock.patch.object(offline_rules, "preferred_flash_impl", return_value="flash_attention_3"),
            mock.patch.object(offline_rules, "fetch_checkpoint_config", return_value=blocked),
        ):
            assert (
                offline_packed_attn_implementation(model_cfg, run_cfg, parallelism_config=pc, default_attn="sdpa")
                == "sdpa"
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
