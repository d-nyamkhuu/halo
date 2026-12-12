"""CPU tests for Inkling 2's streaming block attention residual readout."""

from __future__ import annotations

import pytest
import torch

import halo.kernels.block_residual_readout as block_residual_mod
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.kernels.block_residual_readout import (
    _split_h_dims,
    block_residual_readout,
    block_residual_split_h_enabled,
)


def _eager_readout(
    blocks: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    stacked = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2).float()
    normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    hidden = normed.shape[-1]
    q = queries.float().view(-1, hidden)
    weights = (normed @ q.T * hidden**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ normed


@pytest.mark.parametrize("num_queries", [1, 3])
@pytest.mark.parametrize("num_blocks", [0, 3])
@pytest.mark.parametrize("train_q", [False, True])
def test_cpu_fallback_matches_eager_forward_and_backward(num_queries, num_blocks, train_q):
    torch.manual_seed(7)
    hidden = 48
    blocks = torch.randn(2, 5, num_blocks, hidden, dtype=torch.bfloat16, requires_grad=True)
    partial = torch.randn(2, 5, hidden, dtype=torch.float32, requires_grad=True)
    q_shape = (hidden,) if num_queries == 1 else (num_queries, hidden)
    queries = torch.randn(q_shape, dtype=torch.float32, requires_grad=train_q)

    ref_b = blocks.detach().clone().requires_grad_(True)
    ref_p = partial.detach().clone().requires_grad_(True)
    ref_q = queries.detach().clone().requires_grad_(train_q)

    out = block_residual_readout(blocks, partial, queries, eps=1e-6)
    ref = _eager_readout(ref_b, ref_p, ref_q, eps=1e-6)
    assert torch.allclose(out, ref, atol=1e-6, rtol=1e-5)

    go = torch.randn_like(out)
    out.backward(go)
    ref.backward(go)
    if num_blocks > 0:
        assert torch.allclose(blocks.grad.float(), ref_b.grad.float(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(partial.grad, ref_p.grad, atol=1e-5, rtol=1e-5)
    if train_q:
        assert torch.allclose(queries.grad, ref_q.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("hidden", "expected"),
    [
        (64, None),
        (1024, None),
        (2048, None),
        (4096, None),
        (2304, (2048, 256)),
        (2240, (2048, 256)),
        (2560, (2048, 512)),
        (3072, (2048, 1024)),
        (3584, None),
        (1280, (1024, 256)),
        (4608, None),
    ],
)
def test_split_h_dims_selection(hidden, expected):
    assert _split_h_dims(hidden) == expected


def test_split_h_kill_switch_and_rank_uniform(monkeypatch):
    monkeypatch.delenv("HALO_BLOCK_RESIDUAL_SPLIT_H", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert block_residual_split_h_enabled() is True
    assert rank_uniform_settings()["HALO_BLOCK_RESIDUAL_SPLIT_H"] is True

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    try:
        for cap, expected in [((9, 0), True), ((10, 0), True), ((10, 3), True), ((12, 0), False), ((12, 1), False)]:
            block_residual_mod.device_capability.cache_clear()
            monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=0, c=cap: c)
            assert block_residual_split_h_enabled() is expected
            assert rank_uniform_settings()["HALO_BLOCK_RESIDUAL_SPLIT_H"] is expected

        block_residual_mod.device_capability.cache_clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=0: (12, 0))
        monkeypatch.setenv("HALO_BLOCK_RESIDUAL_SPLIT_H", "1")
        assert block_residual_split_h_enabled() is True
        assert rank_uniform_settings()["HALO_BLOCK_RESIDUAL_SPLIT_H"] is True

        monkeypatch.setenv("HALO_BLOCK_RESIDUAL_SPLIT_H", "0")
        assert block_residual_split_h_enabled() is False
        assert rank_uniform_settings()["HALO_BLOCK_RESIDUAL_SPLIT_H"] is False
    finally:
        block_residual_mod.device_capability.cache_clear()


def test_block_residual_strides_stay_specializable() -> None:
    assert block_residual_mod._FWD_NO_SPECIALIZE == ["num_tokens", "num_blocks", "num_states"]
    assert block_residual_mod._BWD_NO_SPECIALIZE == ["num_tokens", "num_blocks", "num_states"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
