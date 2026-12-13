#!/usr/bin/env python
"""Unit tests for Inkling 2 scoped CUDA graph eligibility, grad packing, cache cleanup, and kill-switch."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.families.inkling2 import _supports_cudagraph_attention
from halo.models.families.inkling2_cudagraph import (
    _ALLOWED_KWARGS,
    DEFAULT_CUDA_GRAPH_MAX_TOKENS,
    _clear_position_caches,
    _has_memory_headroom,
    _pack_grads_for_graph,
    _resolved_max_tokens,
    _trunk_submodules_eligible,
    clear_inkling2_cuda_graphs,
    get_inkling2_cuda_graph_stats,
    in_inkling2_graph_capture,
    inkling2_cuda_graphs_enabled,
    run_graphed_inkling2_text_model,
)


def test_env_flag_default_and_kill_switch(monkeypatch):
    monkeypatch.delenv("HALO_INKLING2_CUDA_GRAPHS", raising=False)
    assert inkling2_cuda_graphs_enabled() is True
    assert rank_uniform_settings()["HALO_INKLING2_CUDA_GRAPHS"] is True
    monkeypatch.setenv("HALO_INKLING2_CUDA_GRAPHS", "0")
    assert inkling2_cuda_graphs_enabled() is False
    assert rank_uniform_settings()["HALO_INKLING2_CUDA_GRAPHS"] is False


def test_pack_grads_for_graph_mixed_dtypes_and_none():
    g0 = torch.randn(4, 3, dtype=torch.float32)
    g1 = None
    g2 = torch.randn(5, 2, dtype=torch.bfloat16).t()  # non-contiguous
    g3 = torch.randn(2, 6, dtype=torch.float32)
    flat_buffers, specs = _pack_grads_for_graph([g0, g1, g2, g3])
    assert len(flat_buffers) == 2
    assert specs[1] is None

    clones = [buf.clone() for buf in flat_buffers]
    reconstructed = [
        None if spec is None else clones[spec[0]].narrow(0, spec[1], spec[2]).view(spec[3]) for spec in specs
    ]
    assert torch.equal(reconstructed[0], g0)
    assert reconstructed[1] is None
    assert torch.equal(reconstructed[2], g2)
    assert torch.equal(reconstructed[3], g3)
    # Mutating cloned outputs must not affect the source flat_buffers.
    reconstructed[0].zero_()
    assert flat_buffers[0].abs().sum() > 0


def test_clear_position_caches():
    pos = torch.arange(8).unsqueeze(0)
    pos._halo_inkling2_document_limits = torch.arange(8, dtype=torch.int32)
    pos._halo_inkling2_triton_bounds = {"k": "v"}
    pos._inkling2_crossing_taps = ()
    _clear_position_caches(pos)
    assert not hasattr(pos, "_halo_inkling2_document_limits")
    assert not hasattr(pos, "_halo_inkling2_triton_bounds")
    assert not hasattr(pos, "_inkling2_crossing_taps")
    _clear_position_caches(None)


def test_supports_cudagraph_attention(monkeypatch):
    def _model(impl: str, head_dim: int = 128, swa_head_dim: int = 128):
        return SimpleNamespace(
            config=SimpleNamespace(_attn_implementation=impl, head_dim=head_dim, swa_head_dim=swa_head_dim)
        )

    x_bf16 = torch.empty(1, 4, 64, dtype=torch.bfloat16)
    monkeypatch.delenv("HALO_INKLING2_TRITON_ATTN", raising=False)
    assert _supports_cudagraph_attention(_model(INKLING2_RELATIVE_FLEX), x_bf16) is True
    assert _supports_cudagraph_attention(_model("eager"), x_bf16) is True
    assert _supports_cudagraph_attention(_model("sdpa"), x_bf16) is False
    assert _supports_cudagraph_attention(_model(INKLING2_RELATIVE_FLEX, head_dim=96), x_bf16) is False
    assert _supports_cudagraph_attention(_model(INKLING2_RELATIVE_FLEX, swa_head_dim=96), x_bf16) is False

    monkeypatch.setenv("HALO_INKLING2_TRITON_ATTN", "0")
    assert _supports_cudagraph_attention(_model(INKLING2_RELATIVE_FLEX), x_bf16) is False


class _DummyLayer(nn.Module):
    def __init__(self, *, gc: bool = False, ep_size: int = 1, dropout_p: float = 0.0):
        super().__init__()
        self.gradient_checkpointing = gc
        self.proj = nn.Linear(8, 8)
        self.drop = nn.Dropout(dropout_p)
        self.mlp = SimpleNamespace(ep_size=ep_size, has_frozen_banks=False)


class _DummyTrunk(nn.Module):
    def __init__(self, **layer_kwargs):
        super().__init__()
        self.config = SimpleNamespace(
            _attn_implementation=INKLING2_RELATIVE_FLEX,
            output_attentions=False,
            output_hidden_states=False,
            output_router_logits=False,
        )
        self.embed_tokens = nn.Embedding(16, 8)
        self.layers = nn.ModuleList([_DummyLayer(**layer_kwargs)])


def test_trunk_submodules_eligibility_gates():
    base = _DummyTrunk().train()
    assert _trunk_submodules_eligible(base) is True

    # Hooks on embed_tokens (e.g. enable_input_require_grads) stay allowed since embed_tokens runs outside the graph.
    h = base.embed_tokens.register_forward_hook(lambda *_: None)
    assert _trunk_submodules_eligible(base) is True
    h.remove()

    # Hooks inside a decoder layer disable capture.
    h_layer = base.layers[0].register_forward_hook(lambda *_: None)
    assert _trunk_submodules_eligible(base) is False
    h_layer.remove()

    assert _trunk_submodules_eligible(_DummyTrunk(gc=True).train()) is False
    assert _trunk_submodules_eligible(_DummyTrunk(ep_size=2).train()) is False
    assert _trunk_submodules_eligible(_DummyTrunk(dropout_p=0.1).train()) is False

    bal = _DummyTrunk().train()
    bal.layers[0].mlp.balancing_biases = torch.zeros(4)
    assert _trunk_submodules_eligible(bal) is False

    replay = _DummyTrunk().train()
    replay.layers[0].mlp._forced_topk_indices = torch.zeros(1, 2, dtype=torch.long)
    assert _trunk_submodules_eligible(replay) is False


def test_cpu_forward_falls_back_cleanly_and_stats_reset():
    model = _DummyTrunk().train()
    x = torch.randn(1, 4, 8)
    out = run_graphed_inkling2_text_model(
        model,
        lambda *a, **kw: None,
        (),
        {"inputs_embeds": x},
        supports_attention=lambda *_: True,
        max_tokens=DEFAULT_CUDA_GRAPH_MAX_TOKENS,
    )
    assert out is None
    assert not in_inkling2_graph_capture()
    assert get_inkling2_cuda_graph_stats(model) == {"capture_count": 0, "replay_count": 0, "shape_changes": 0}
    clear_inkling2_cuda_graphs(model)


def test_allowed_kwargs_accepts_sft_loss_kwargs_and_rejects_attention_overrides():
    for key in ("num_items_in_batch", "return_token_accuracy", "use_token_scaling", "label_smoothing"):
        assert key in _ALLOWED_KWARGS
    for key in ("seq_idx", "cu_seq_lens_q", "cu_seq_lens_k", "tree_attention"):
        assert key not in _ALLOWED_KWARGS


def test_memory_scaled_max_tokens_and_headroom(monkeypatch):
    dev = torch.device("cuda", 0)
    for total_gib, expected in ((80, 4096), (96, 4096), (178, 8192), (288, 8192)):
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda _d, g=total_gib: SimpleNamespace(total_memory=g * 2**30)
        )
        assert _resolved_max_tokens(dev, None) == expected
        assert _resolved_max_tokens(dev, 2048) == 2048

    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _d=None: 57 * 2**30)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _d=None: 51 * 2**30)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (121 * 2**30, 178 * 2**30))
    assert _has_memory_headroom(dev, 8192) is True
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (80 * 2**30, 141 * 2**30))
    assert _has_memory_headroom(dev, 8192) is False
    assert _has_memory_headroom(dev, 4096) is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
