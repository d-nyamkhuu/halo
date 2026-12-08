#!/usr/bin/env python
"""CPU fallback and contract tests for fused GPT-OSS bias + clamped SwiGLU and biased weighted unpermute."""

from __future__ import annotations

import pytest
import torch

import halo.hardware as hw
from halo.kernels.fused_glu import gptoss_glu_eager
from halo.kernels.gptoss_glu import (
    _GLU_BALANCED_FALLBACK,
    _glu_balanced_config,
    fused_interleaved_bias_gptoss_glu,
    gptoss_glu_balanced_enabled,
)
from halo.kernels.moe_permute import (
    _UNPERMUTE_BWD_BALANCED_FALLBACK,
    MoEWeightedUnpermute,
    _unpermute_bwd_balanced_config,
    balanced_row_tiling,
    build_inv_map,
    padded_gather_reduce,
    unpermute_bwd_balanced_enabled,
)


def _sorted_ids_and_offs(counts: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    eids = (
        torch.cat([torch.full((c,), i, dtype=torch.long) for i, c in enumerate(counts)])
        if sum(counts)
        else torch.empty(0, dtype=torch.long)
    )
    offs = torch.tensor(counts, dtype=torch.int32).cumsum(0)
    return eids, offs


@pytest.mark.parametrize("counts", [[5, 0, 3, 2], [0, 0, 0, 0], [1, 7, 0, 4]])
@pytest.mark.parametrize("has_bias", [True, False])
def test_interleaved_bias_gptoss_glu_matches_eager(counts, has_bias):
    torch.manual_seed(0)
    n_rows, width = sum(counts), 24
    eids, offs = _sorted_ids_and_offs(counts)
    x = torch.randn(n_rows, 2 * width, dtype=torch.float32, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    b = torch.randn(len(counts), 2 * width, dtype=torch.float32, requires_grad=True) if has_bias else None
    b_ref = b.detach().clone().requires_grad_(True) if has_bias else None

    out = fused_interleaved_bias_gptoss_glu(x, b, eids, offs, alpha=1.702, limit=7.0)
    proj_ref = x_ref if b_ref is None else x_ref + b_ref.index_select(0, eids)
    out_ref = gptoss_glu_eager(proj_ref[..., ::2], proj_ref[..., 1::2], 1.702, 7.0)
    torch.testing.assert_close(out, out_ref, atol=1e-6, rtol=1e-6)

    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    out_ref.backward(grad_out)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-6, rtol=1e-6)
    if has_bias:
        torch.testing.assert_close(b.grad, b_ref.grad, atol=1e-6, rtol=1e-6)


def test_weighted_unpermute_with_bias_matches_eager():
    torch.manual_seed(2)
    n_tokens, top_k, num_experts, hidden = 7, 2, 4, 32
    counts = [4, 0, 6, 4]
    eids, offs = _sorted_ids_and_offs(counts)
    n_sorted = sum(counts)
    sorted_token_idx = torch.arange(n_tokens).repeat_interleave(top_k)[torch.randperm(n_sorted)]
    inv_map = build_inv_map(sorted_token_idx, n_tokens, top_k)

    expert_out = torch.randn(n_sorted, hidden, dtype=torch.float32, requires_grad=True)
    weights = torch.randn(n_sorted, dtype=torch.float32, requires_grad=True)
    bias = torch.randn(num_experts, hidden, dtype=torch.float32, requires_grad=True)

    eo_ref = expert_out.detach().clone().requires_grad_(True)
    w_ref = weights.detach().clone().requires_grad_(True)
    b_ref = bias.detach().clone().requires_grad_(True)

    out = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map, bias, eids, offs)
    out_ref = padded_gather_reduce(eo_ref + b_ref.index_select(0, eids), inv_map, w_ref)
    torch.testing.assert_close(out, out_ref, atol=1e-6, rtol=1e-6)

    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    out_ref.backward(grad_out)
    torch.testing.assert_close(expert_out.grad, eo_ref.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(weights.grad, w_ref.grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(bias.grad, b_ref.grad, atol=1e-6, rtol=1e-6)


def test_balanced_kill_switches_and_arch_gates(monkeypatch):
    monkeypatch.delenv("HALO_UNPERMUTE_BWD_BALANCED", raising=False)
    monkeypatch.delenv("HALO_GPTOSS_GLU_BALANCED", raising=False)
    assert unpermute_bwd_balanced_enabled() is True
    assert gptoss_glu_balanced_enabled() is True

    monkeypatch.setenv("HALO_UNPERMUTE_BWD_BALANCED", "0")
    monkeypatch.setenv("HALO_GPTOSS_GLU_BALANCED", "0")
    assert unpermute_bwd_balanced_enabled() is False
    assert gptoss_glu_balanced_enabled() is False

    # Exact (major, minor) dispatch + portable fallback for unknown architectures.
    cuda_dev = torch.device("cuda", 0)
    monkeypatch.setattr(hw, "device_capability", lambda _d=None: (9, 0))
    assert _unpermute_bwd_balanced_config(cuda_dev) == (1024, 4, 8, False)
    assert _glu_balanced_config(cuda_dev) == (1024, 8, 512, 4)

    monkeypatch.setattr(hw, "device_capability", lambda _d=None: (10, 0))
    assert _unpermute_bwd_balanced_config(cuda_dev) == (1024, 4, 8, False)
    assert _glu_balanced_config(cuda_dev) == (1024, 8, 512, 4)

    monkeypatch.setattr(hw, "device_capability", lambda _d=None: (12, 0))
    assert _unpermute_bwd_balanced_config(cuda_dev) == (512, 4, 8, True)
    assert _glu_balanced_config(cuda_dev) == (1024, 4, 512, 4)

    monkeypatch.setattr(hw, "device_capability", lambda _d=None: (8, 0))
    assert _unpermute_bwd_balanced_config(cuda_dev) == _UNPERMUTE_BWD_BALANCED_FALLBACK
    assert _glu_balanced_config(cuda_dev) == _GLU_BALANCED_FALLBACK

    assert _unpermute_bwd_balanced_config(torch.device("cpu")) == _UNPERMUTE_BWD_BALANCED_FALLBACK
    assert _glu_balanced_config(torch.device("cpu")) == _GLU_BALANCED_FALLBACK


def test_balanced_row_tiling_scales_with_sm_count(monkeypatch):
    cuda_dev = torch.device("cuda", 0)
    for sms in (68, 132, 148, 188):
        monkeypatch.setattr(hw, "device_sm_count", lambda _d=None, _s=sms: _s)
        for n_rows in (1, 16, 4096, 16384, 196608):
            for per_col in (False, True):
                n_tiles, chunk = balanced_row_tiling(n_rows, 3, cuda_dev, sm_mult=8, min_rows=16, per_col_tile=per_col)
                assert n_tiles >= 1 and chunk >= 16
                assert n_tiles * chunk >= n_rows
                assert (n_tiles - 1) * chunk < n_rows
    assert balanced_row_tiling(0, 3, cuda_dev) == (0, 1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
