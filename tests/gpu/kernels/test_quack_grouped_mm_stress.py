#!/usr/bin/env python
"""Randomised stress test for QuACK grouped GEMM (fwd, dgrad, wgrad) across shapes and sparse/imbalanced counts.

Exercises targeted adversarial counts (all-zero, all-1, alternating 0/1, tile-boundary 63/64/65, single-expert skew up
to 4096) and 60 randomised configurations with periodic ``torch.cuda.empty_cache()`` calls so small operands land near
CUDA virtual-memory mapping boundaries (the physical trigger for Dao-AILab/quack#243 on SM100/103)."""

from __future__ import annotations

import os
import random

import torch
import torch.nn.functional as F

from halo.kernels import quack_grouped_mm as qg
from halo.kernels.grouped_mm import grouped_mm
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

DEV = "cuda"


def _reference_2d3d(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    ends = offs.tolist()
    starts = [0, *ends[:-1]]
    parts = [x[s:e] @ w[i] for i, (s, e) in enumerate(zip(starts, ends, strict=True))]
    if not parts:
        return x.new_empty((0, w.shape[2]))
    return torch.cat(parts, dim=0)


def _reference_2d2d(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    ends = offs.tolist()
    starts = [0, *ends[:-1]]
    return torch.stack([a[:, s:e] @ b[s:e] for s, e in zip(starts, ends, strict=True)], dim=0)


def _check_case(
    *,
    K: int,
    N: int,
    counts: list[int],
    ep_size: int = 1,
    check_numerics: bool = True,
    tol: float = 1e-2,
) -> None:
    E = len(counts)
    T = sum(counts)
    offs = torch.cumsum(torch.tensor(counts, device=DEV, dtype=torch.int32), 0, dtype=torch.int32)
    cu = F.pad(offs, (1, 0), value=0)
    x = (torch.randn(T, K, device=DEV, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    w = (torch.randn(E, K, N, device=DEV, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    dy = torch.randn(T, N, device=DEV, dtype=torch.bfloat16) * 0.25

    # 1. Direct QuACK calls (forward 2d3d, dgrad 2d3d, wgrad 2d2d).
    out_q = qg.quack_grouped_mm_2d3d(x.detach(), w.detach(), offs, cu_seqlens=cu, ep_size=ep_size)
    dx_q = qg.quack_grouped_mm_2d3d(dy, w.detach().transpose(1, 2), offs, cu_seqlens=cu, ep_size=ep_size)
    dw_q = qg.quack_grouped_mm_2d2d(x.detach().t(), dy, offs, cu_seqlens=cu, ep_size=ep_size)
    torch.cuda.synchronize()

    assert out_q.shape == (T, N) and torch.isfinite(out_q).all(), f"non-finite fwd for K={K} N={N} counts={counts}"
    assert dx_q.shape == (T, K) and torch.isfinite(dx_q).all(), f"non-finite dgrad for K={K} N={N} counts={counts}"
    assert dw_q.shape == (E, K, N) and torch.isfinite(dw_q).all(), f"non-finite wgrad for K={K} N={N} counts={counts}"

    # Empty experts must produce exact zeros in wgrad.
    for idx, c in enumerate(counts):
        if c == 0:
            assert (dw_q[idx] == 0).all(), f"non-zero wgrad for empty expert {idx} (K={K}, N={N}, counts={counts})"

    if check_numerics and T > 0:
        ref_out = _reference_2d3d(x.detach(), w.detach(), offs)
        ref_dx = _reference_2d3d(dy, w.detach().transpose(1, 2), offs)
        ref_dw = _reference_2d2d(x.detach().t(), dy, offs)
        err_out = fro_rel_err(out_q, ref_out)
        err_dx = fro_rel_err(dx_q, ref_dx)
        err_dw = fro_rel_err(dw_q, ref_dw)
        assert err_out < tol, f"fwd rel err {err_out:.4e} >= {tol} (K={K}, N={N}, counts={counts[:8]})"
        assert err_dx < tol, f"dgrad rel err {err_dx:.4e} >= {tol} (K={K}, N={N}, counts={counts[:8]})"
        assert err_dw < tol, f"wgrad rel err {err_dw:.4e} >= {tol} (K={K}, N={N}, counts={counts[:8]})"

    # 2. Full autograd path via halo.kernels.grouped_mm.grouped_mm (single-EP).
    if ep_size == 1:
        out_ag = grouped_mm(x, w, offs=offs)
        out_ag.backward(dy)
        torch.cuda.synchronize()
        assert torch.isfinite(out_ag).all() and torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all()
        if check_numerics and T > 0:
            assert fro_rel_err(out_ag.detach(), out_q) < 1e-3
            assert fro_rel_err(x.grad, dx_q) < 1e-3
            assert fro_rel_err(w.grad, dw_q) < 1e-3


def test_quack_adversarial_edge_cases():
    prev = os.environ.get("HALO_QUACK_GROUPED_MM")
    os.environ["HALO_QUACK_GROUPED_MM"] = "1"
    qg.clear_quack_fast_cache()
    try:
        if not qg.use_quack_grouped_mm(0, ep_size=1):
            log("QuACK unavailable on this GPU; skipping")
            return
        torch.manual_seed(42)
        adversarial = [
            (128, 256, [1, 1, 1, 1]),
            (256, 256, [1, 1, 1, 1]),
            (128, 128, [0, 0, 0, 0]),
            (256, 128, [0, 1, 0, 1, 0, 1, 0, 1]),
            (256, 256, [1, 63, 1, 63, 1, 63, 1, 63]),
            (128, 256, [64, 64, 64, 64]),
            (256, 384, [65, 127, 129, 255]),
            (128, 256, [3, 17, 0, 19]),
            (256, 256, [0, 0, 0, 4096]),
            (384, 512, [1, 0, 63, 0, 2048, 1, 0, 17]),
            # Real competition MoE widths with extreme sparsity and tiny counts.
            (2880, 2880, [0, 1, 0, 63, 0, 1, 0, 512]),
            (2688, 1856, [1, 0, 1, 0, 63, 0, 1, 1024]),
            (3840, 1408, [0, 0, 1, 63, 129, 0, 2048, 1]),
        ]
        # Repeat 3x with empty_cache() between rounds to force fresh VMA allocations near mapping boundaries.
        for rep in range(3):
            for K, N, counts in adversarial:
                _check_case(K=K, N=N, counts=counts, ep_size=1, check_numerics=(rep == 0))
            torch.cuda.empty_cache()

        # Also exercise ep_size=2 (1-CTA capped persistent schedule) on key edge shapes.
        for K, N, counts in adversarial[:8]:
            _check_case(K=K, N=N, counts=counts, ep_size=2, check_numerics=True)
    finally:
        if prev is None:
            os.environ.pop("HALO_QUACK_GROUPED_MM", None)
        else:
            os.environ["HALO_QUACK_GROUPED_MM"] = prev


def test_quack_randomised_stress():
    prev = os.environ.get("HALO_QUACK_GROUPED_MM")
    os.environ["HALO_QUACK_GROUPED_MM"] = "1"
    qg.clear_quack_fast_cache()
    try:
        if not qg.use_quack_grouped_mm(0, ep_size=1):
            log("QuACK unavailable on this GPU; skipping")
            return
        rng = random.Random(20261206)
        torch.manual_seed(20261206)

        widths = (128, 192, 256, 384, 512, 768, 1024, 1536, 2048)
        edge_pool = (0, 1, 2, 3, 7, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129, 255)
        expert_counts = (1, 2, 4, 8, 16, 32, 64)

        for step in range(60):
            E = rng.choice(expert_counts)
            K = rng.choice(widths)
            N = rng.choice(widths)
            regime = step % 5
            if regime == 0:
                # Tiny counts (0..5) — most likely to hit unmapped-tail TMA issues.
                counts = [rng.randint(0, 5) for _ in range(E)]
            elif regime == 1:
                # Tile-boundary edges (0, 1, 63, 64, 65, 127, 128, 129, 255).
                counts = [rng.choice(edge_pool) for _ in range(E)]
            elif regime == 2:
                # Highly sparse with 1-2 very large hot experts.
                counts = [0 if rng.random() < 0.75 else rng.choice((1, 17, 63)) for _ in range(E)]
                hot = rng.randrange(E)
                counts[hot] = rng.choice((1024, 2048, 4096))
            elif regime == 3:
                # Realistic imbalanced MoE routing.
                total = rng.choice((128, 512, 1024, 2048, 4096))
                weights = [rng.paretovariate(1.5) for _ in range(E)]
                s = sum(weights)
                counts = [int(total * w / s) for w in weights]
                counts[rng.randrange(E)] += total - sum(counts)
            else:
                # All-zero or single active token.
                counts = [0] * E
                if step % 10 == 4:
                    counts[rng.randrange(E)] = 1

            # Cap total tokens for very wide matrices so the stress sweep stays fast and within memory on every GPU.
            if sum(counts) * max(K, N) > 4096 * 2048:
                scale = (4096 * 2048) / max(1, sum(counts) * max(K, N))
                counts = [int(c * scale) for c in counts]

            ep = 2 if step % 6 == 0 else 1
            check_num = step < 30 or step % 3 == 0
            _check_case(K=K, N=N, counts=counts, ep_size=ep, check_numerics=check_num)
            if step % 5 == 4:
                torch.cuda.empty_cache()

        log("Completed 60 randomised QuACK grouped-GEMM stress cases (fwd/dgrad/wgrad)")
    finally:
        if prev is None:
            os.environ.pop("HALO_QUACK_GROUPED_MM", None)
        else:
            os.environ["HALO_QUACK_GROUPED_MM"] = prev


@gpu_test_main(exact_world_size=1, prefix="quack_grouped_mm_stress", partial_state=False)
def run(ctx) -> dict:
    log(f"QuACK grouped GEMM randomised stress test on {torch.cuda.get_device_name()}")
    checks: dict[str, bool] = {}
    record_check(checks, "quack_adversarial_edge_cases", test_quack_adversarial_edge_cases)
    record_check(checks, "quack_randomised_stress", test_quack_randomised_stress)
    return {"checks": checks}


if __name__ == "__main__":
    run()
