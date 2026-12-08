"""CPU unit tests for QuACK gated-activation epilogue gating, kill-switch, and in-place interleaving."""

from __future__ import annotations

import pytest
import torch
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSparseMoeBlock

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.kernels import quack_gated_epilogue as qge
from tests.common.parallelism import single_process_ep_config


def test_interleave_deinterleave_roundtrip_bit_exact():
    torch.manual_seed(0)
    w = torch.randn(13, 32, 48, dtype=torch.bfloat16)
    orig = w.clone()
    qge.interleave_gate_up_inplace(w, chunk_experts=4)
    # Gate columns land at even indices, up columns at odd indices.
    assert torch.equal(w[:, :, 0::2], orig[:, :, :24])
    assert torch.equal(w[:, :, 1::2], orig[:, :, 24:])
    qge.deinterleave_gate_up_inplace(w, chunk_experts=3)
    assert torch.equal(w, orig)


@pytest.mark.parametrize(
    ("cap", "expected"),
    [
        ((8, 0), False),
        ((8, 9), False),
        ((9, 0), True),
        ((10, 0), True),
        ((10, 3), True),
        ((12, 0), False),
        ((12, 1), False),
    ],
)
def test_default_arch_gate_respects_exact_capability(monkeypatch, cap, expected):
    monkeypatch.delenv("HALO_QUACK_GATED_EPILOGUE", raising=False)
    monkeypatch.setattr(qge.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(qge, "device_capability", lambda _idx=None: cap)
    assert qge.quack_gated_epilogue_enabled(0) is expected


def test_kill_switch_overrides_arch_gate(monkeypatch):
    monkeypatch.setattr(qge.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(qge, "device_capability", lambda _idx=None: (9, 0))
    monkeypatch.setenv("HALO_QUACK_GATED_EPILOGUE", "0")
    assert qge.quack_gated_epilogue_enabled(0) is False
    monkeypatch.setattr(qge, "device_capability", lambda _idx=None: (10, 3))
    monkeypatch.setenv("HALO_QUACK_GATED_EPILOGUE", "0")
    assert qge.quack_gated_epilogue_enabled(0) is False
    monkeypatch.setenv("HALO_QUACK_GATED_EPILOGUE", "1")
    assert qge.quack_gated_epilogue_enabled(0) is True


def test_can_run_rejects_cpu_tensors():
    x = torch.randn(8, 32, dtype=torch.bfloat16)
    w_gu = torch.randn(4, 32, 64, dtype=torch.bfloat16)
    w_dn = torch.randn(4, 32, 32, dtype=torch.bfloat16)
    offs = torch.tensor([2, 4, 6, 8], dtype=torch.int32)
    assert qge.can_run_quack_softcapped_ffn(x, w_gu, w_dn, offs) is False


def test_inkling2_ep_layer_eligibility_and_state_dict_roundtrip(monkeypatch):
    """Exercise EPInkling2LoopMoELayer._can_use_quack_gated_epilogue (incl. _lowp & FSDP guards) and state_dict."""
    cfg = Inkling2LoopTextConfig(
        hidden_size=32,
        moe_intermediate_size=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=64,
    )
    block = Inkling2LoopSparseMoeBlock(cfg).to(dtype=torch.bfloat16)
    layer = EPInkling2LoopMoELayer(block, single_process_ep_config(4))
    for p in layer.parameters():
        p.requires_grad_(False)

    tokens = torch.zeros((4, 32), dtype=torch.bfloat16)
    offs = torch.tensor([1, 2, 3, 4], dtype=torch.int32)

    # Stub only the CUDA kernel availability check so every EPInkling2LoopMoELayer attribute guard runs on CPU.
    monkeypatch.setattr(
        "halo.distributed.expert_parallel.families.inkling2.can_run_quack_softcapped_ffn",
        lambda *_a, **_kw: True,
    )
    assert layer._can_use_quack_gated_epilogue(tokens, offs, torch.bfloat16) is True

    # Trainable expert weights must fall back.
    layer.gate_up_proj.requires_grad_(True)
    assert layer._can_use_quack_gated_epilogue(tokens, offs, torch.bfloat16) is False
    layer.gate_up_proj.requires_grad_(False)

    # In-place interleave + state_dict restores canonical layout bit-exactly.
    orig = layer.gate_up_proj.data.clone()
    layer._ensure_interleaved_gate_up()
    assert layer._gate_up_interleaved is True
    assert not torch.equal(layer.gate_up_proj.data, orig)
    sd_w = layer.state_dict()["gate_up_proj"]
    assert layer._gate_up_interleaved is False
    assert torch.equal(sd_w, orig)


def test_rank_uniform_env_tracks_quack_gated_epilogue(monkeypatch):
    monkeypatch.setenv("HALO_QUACK_GATED_EPILOGUE", "0")
    assert rank_uniform_settings()["HALO_QUACK_GATED_EPILOGUE"] is False
    monkeypatch.setenv("HALO_QUACK_GATED_EPILOGUE", "1")
    assert rank_uniform_settings()["HALO_QUACK_GATED_EPILOGUE"] is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
