"""CPU tests for fused multi-tensor L2 gradient norm dispatch and fallback."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from halo.kernels import gradient_norm
from halo.kernels.gradient_norm import fused_grad_norm_enabled, fused_grad_norm_sq, fused_normalize_expert_grads_
from halo.trainers.parallelism.grad_clipping import BATCHED_NORM_SQ_KEY, local_grad_norm_sq


def test_fused_grad_norm_sq_matches_foreach_norm_on_cpu_and_empty() -> None:
    cpu = torch.device("cpu")
    assert fused_grad_norm_sq([], cpu).item() == 0.0

    torch.manual_seed(7)
    shards = [
        torch.randn(1024, dtype=torch.bfloat16),
        torch.randn(513, dtype=torch.float32),
        torch.randn(64, 64, dtype=torch.bfloat16).t(),  # non-contiguous
    ]
    got = fused_grad_norm_sq(shards, cpu)
    ref = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(shards, dtype=torch.float32))).pow(2)
    torch.testing.assert_close(got, ref)


def test_fused_normalize_expert_grads_cpu_fallback_and_batched_cache() -> None:
    cpu = torch.device("cpu")
    assert fused_normalize_expert_grads_([], 2).item() == 0.0

    torch.manual_seed(11)
    grads = [
        torch.randn(512, dtype=torch.bfloat16),
        torch.randn(257, dtype=torch.float32),
        torch.empty(0, dtype=torch.bfloat16),
    ]
    expected = [g.clone().div_(4) for g in grads]
    norm_sq = fused_normalize_expert_grads_(grads, 4)
    for g, exp in zip(grads, expected, strict=True):
        assert torch.equal(g, exp)
    ref_sq = fused_grad_norm_sq(expected, cpu)
    torch.testing.assert_close(norm_sq, ref_sq)

    cached = {BATCHED_NORM_SQ_KEY: (frozenset(id(g) for g in grads), norm_sq)}
    extra = torch.randn(128, dtype=torch.bfloat16)
    torch.testing.assert_close(
        local_grad_norm_sq([*grads, extra], device=cpu, cached=cached),
        fused_grad_norm_sq([*grads, extra], cpu),
    )
    # Strict subset of the batched set must recompute instead of overcounting.
    torch.testing.assert_close(
        local_grad_norm_sq(grads[:1], device=cpu, cached=cached),
        fused_grad_norm_sq(grads[:1], cpu),
    )


def test_fused_grad_norm_kill_switch_uses_eager_fallback(monkeypatch) -> None:
    monkeypatch.delenv("HALO_FUSED_GRAD_NORM", raising=False)
    assert fused_grad_norm_enabled() is True
    monkeypatch.setenv("HALO_FUSED_GRAD_NORM", "0")
    assert fused_grad_norm_enabled() is False

    g1 = torch.full((16,), 3.0, dtype=torch.float32)
    g2 = torch.full((16,), 4.0, dtype=torch.float32)
    with patch.object(
        gradient_norm, "_launch_l2_norm_sq_group", side_effect=AssertionError("triton path should not run")
    ):
        sq = fused_grad_norm_sq([g1, g2], torch.device("cpu"))
    assert sq.item() == pytest.approx(16 * (9.0 + 16.0))

    e1 = torch.full((8,), 6.0, dtype=torch.float32)
    with patch.object(
        gradient_norm, "_launch_normalize_and_sum_group", side_effect=AssertionError("triton path should not run")
    ):
        norm_sq = fused_normalize_expert_grads_([e1], 2.0)
    assert torch.allclose(e1, torch.full((8,), 3.0))
    assert norm_sq.item() == pytest.approx(8 * 9.0)

    # Empty list respects explicit device argument.
    empty_sq = fused_normalize_expert_grads_([], 2.0, device=torch.device("cpu"))
    assert empty_sq.device == torch.device("cpu") and empty_sq.item() == 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
