#!/usr/bin/env python
"""QuACK grouped GEMM (precomputed cu_seqlens, shape-invariant fast cache, multi-rank schedule) and fused-router GPU parity."""

from __future__ import annotations

import os
import subprocess
import sys

import torch
import torch.nn.functional as F

from halo.kernels import quack_grouped_mm as qg
from halo.kernels.fused_router import fused_sigmoid_topk_router, fused_softmax_topk_router
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.grouped_mm_split import grouped_mm_split_backward
from halo.kernels.moe_route_sort import get_cu_seqlens, sort_routing_by_expert
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

DEV = "cuda"


def _reference_2d3d(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    ends = offs.tolist()
    starts = [0, *ends[:-1]]
    return torch.cat([x[s:e] @ w[i] for i, (s, e) in enumerate(zip(starts, ends, strict=True))], dim=0)


def _reference_2d2d(a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    ends = offs.tolist()
    starts = [0, *ends[:-1]]
    return torch.stack([a[:, s:e] @ b[s:e] for s, e in zip(starts, ends, strict=True)], dim=0)


def test_quack_064_patch_state_active():
    import quack  # noqa: PLC0415

    state = qg.quack_ragged_tma_patch_state(0)
    if getattr(quack, "__version__", None) == "0.6.4":
        assert state == qg.PATCH_STATE_PATCHED, f"expected PATCHED on quack 0.6.4, got {state}"
    else:
        assert state in (qg.PATCH_STATE_PATCHED, qg.PATCH_STATE_FIXED_UPSTREAM), f"unexpected patch state: {state}"


def test_quack_fwd_bwd_and_precomputed_cu_seqlens():
    prev = os.environ.get("HALO_QUACK_GROUPED_MM")
    os.environ["HALO_QUACK_GROUPED_MM"] = "1"
    qg.clear_quack_fast_cache()
    try:
        if not qg.use_quack_grouped_mm(0, ep_size=1):
            log("QuACK unavailable on this GPU; skipping")
            return
        torch.manual_seed(0)
        E, T, top_k, K, N = 8, 512, 4, 256, 384
        experts = torch.randint(0, E, (T, top_k), device=DEV, dtype=torch.long)
        weights = torch.rand((T, top_k), device=DEV, dtype=torch.float32, requires_grad=True)
        _, _, _, offs, _ = sort_routing_by_expert(experts, weights, E, None)
        cu = get_cu_seqlens(offs)
        assert cu is not None and cu.shape == (E + 1,) and int(cu[0]) == 0

        # Ensure _offs_to_cu_seqlens is never called when offs carries precomputed cu_seqlens.
        orig_pad = qg._offs_to_cu_seqlens

        def _forbid(_o):
            raise AssertionError("_offs_to_cu_seqlens called despite precomputed cu_seqlens")

        qg._offs_to_cu_seqlens = _forbid
        try:
            M = int(offs[-1].item())
            x = (torch.randn(M, K, device=DEV, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
            w = (torch.randn(E, K, N, device=DEV, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
            dy = torch.randn(M, N, device=DEV, dtype=torch.bfloat16) * 0.2

            out = grouped_mm(x, w, offs=offs)
            out.backward(dy)

            ref_out = _reference_2d3d(x.detach(), w.detach(), offs)
            ref_dx = _reference_2d3d(dy, w.detach().transpose(1, 2), offs)
            ref_dw = _reference_2d2d(x.detach().t(), dy, offs)
            assert fro_rel_err(out.detach(), ref_out) < 5e-3
            assert fro_rel_err(x.grad, ref_dx) < 5e-3
            assert fro_rel_err(w.grad, ref_dw) < 5e-3

            # Multi-rank (ep_size=2) split-backward schedule parity.
            x2 = x.detach().clone().requires_grad_(True)
            w2 = w.detach().clone().requires_grad_(True)
            out2 = grouped_mm_split_backward(x2, w2, offs=offs, ep_size=2)
            out2.backward(dy)
            assert fro_rel_err(out2.detach(), ref_out) < 5e-3
            assert fro_rel_err(x2.grad, ref_dx) < 5e-3
            assert fro_rel_err(w2.grad, ref_dw) < 5e-3
        finally:
            qg._offs_to_cu_seqlens = orig_pad
    finally:
        if prev is None:
            os.environ.pop("HALO_QUACK_GROUPED_MM", None)
        else:
            os.environ["HALO_QUACK_GROUPED_MM"] = prev


def test_quack_shape_invariant_cache_unseen_m():
    prev = os.environ.get("HALO_QUACK_GROUPED_MM")
    os.environ["HALO_QUACK_GROUPED_MM"] = "1"
    qg.clear_quack_fast_cache()
    try:
        if not qg.use_quack_grouped_mm(0, ep_size=1):
            return
        torch.manual_seed(1)
        E, K, N = 8, 256, 256
        w = torch.randn(E, K, N, device=DEV, dtype=torch.bfloat16) * 0.05
        # First M warms the single shape-invariant plan; subsequent distinct M values must not add cache entries.
        sizes = (512, 640, 784, 912)
        cache_len_after_first = None
        for m in sizes:
            x = torch.randn(m, K, device=DEV, dtype=torch.bfloat16) * 0.2
            cnt = torch.full((E,), m // E, dtype=torch.int64)
            cnt[0] += m - int(cnt.sum().item())
            cu = F.pad(cnt.cumsum(0).to(device=DEV, dtype=torch.int32), (1, 0), value=0)
            offs = cu[1:]
            out = qg.quack_grouped_mm_2d3d(x, w, offs, cu_seqlens=cu, ep_size=1)
            ref = _reference_2d3d(x, w, offs)
            assert fro_rel_err(out, ref) < 5e-3
            if cache_len_after_first is None:
                cache_len_after_first = len(qg._fast_plan_cache)
            else:
                assert len(qg._fast_plan_cache) == cache_len_after_first, "cache grew on unseen M"
    finally:
        if prev is None:
            os.environ.pop("HALO_QUACK_GROUPED_MM", None)
        else:
            os.environ["HALO_QUACK_GROUPED_MM"] = prev


def _run_varlen_k_sparse_and_odd_counts_body() -> None:
    qg.clear_quack_fast_cache()
    if not qg.use_quack_grouped_mm(0, ep_size=1):
        log("QuACK unavailable on this GPU; skipping sparse/odd varlen_k regression check")
        return
    torch.manual_seed(123)
    shapes = (
        (128, 256, [1, 1, 1, 1]),
        (128, 256, [64, 64, 64, 64]),
        (256, 256, [1, 1, 1, 1]),
        (256, 256, [1, 63, 1, 63, 1, 63, 1, 63]),
        (128, 256, [3, 17, 0, 19]),
        (256, 256, [3, 17, 0, 19]),
    )
    for _rep in range(3):
        for K, N, counts in shapes:
            T = sum(counts)
            # Place small operands at the tail of fresh 2 MiB segments (under PYTORCH_NO_CUDA_MEMORY_CACHING=1)
            # so data_ptr() sits within <128 KiB of an unmapped page boundary, triggering Dao-AILab/quack#243
            # deterministically on unpatched quack 0.6.4 Blackwell GPUs.
            seg_elems = 1024 * 1024  # 2 MiB in bf16
            buf_x = torch.empty(max(seg_elems, T * K), device=DEV, dtype=torch.bfloat16)
            buf_g = torch.empty(max(seg_elems, T * N), device=DEV, dtype=torch.bfloat16)
            x = buf_x[buf_x.numel() - T * K :].view(T, K)
            g = buf_g[buf_g.numel() - T * N :].view(T, N)
            x.normal_(0.0, 0.25)
            g.normal_(0.0, 0.25)
            offs = torch.cumsum(torch.tensor(counts, device=DEV, dtype=torch.int32), 0, dtype=torch.int32)
            out = qg.quack_grouped_mm_2d2d(x.t(), g, offs, ep_size=1)
            torch.cuda.synchronize()
            assert out.shape == (len(counts), K, N) and torch.isfinite(out).all()
            ref = _reference_2d2d(x.t(), g, offs)
            for idx, c in enumerate(counts):
                if c == 0:
                    assert (out[idx] == 0).all(), f"empty expert {idx} non-zero for counts={counts}"
                else:
                    assert fro_rel_err(out[idx], ref[idx]) < 1e-2
            del buf_x, buf_g, x, g, out, ref
        torch.cuda.empty_cache()


def test_quack_varlen_k_sparse_and_odd_counts_parity():
    """Deterministic regression check for Dao-AILab/quack#243 varlen_k ragged-TMA shapes.

    Runs in a fresh subprocess with ``PYTORCH_NO_CUDA_MEMORY_CACHING=1`` and ``CUDA_LAUNCH_BLOCKING=1`` so
    tiny tensors sit against the end of freshly-mapped CUDA segments (reproducing issue #243 deterministically
    on unpatched quack 0.6.4 Blackwell GPUs instead of depending on prior allocator pool warmup)."""
    prev = os.environ.get("HALO_QUACK_GROUPED_MM")
    os.environ["HALO_QUACK_GROUPED_MM"] = "1"
    try:
        if not qg.use_quack_grouped_mm(0, ep_size=1):
            log("QuACK unavailable on this GPU; skipping sparse/odd varlen_k regression check")
            return
    finally:
        if prev is None:
            os.environ.pop("HALO_QUACK_GROUPED_MM", None)
        else:
            os.environ["HALO_QUACK_GROUPED_MM"] = prev

    sub_env = os.environ.copy()
    sub_env["HALO_QUACK_GROUPED_MM"] = "1"
    sub_env["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"
    sub_env["CUDA_LAUNCH_BLOCKING"] = "1"
    proc = subprocess.run(
        [sys.executable, __file__, "--varlen-k-subproc"],
        env=sub_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=240,
        check=False,
    )
    assert proc.returncode == 0, (
        f"varlen_k sparse/odd regression subprocess failed (rc={proc.returncode}):\n{proc.stdout[-2000:]}"
    )


def test_fused_router_gpu_parity():
    torch.manual_seed(2)
    # Softmax top-k router (E=32, k=4) in fp32 and bf16.
    for dtype in (torch.float32, torch.bfloat16):
        logits = (torch.randn(512, 32, device=DEV, dtype=dtype) * 0.5).requires_grad_(True)
        logits_ref = logits.detach().clone().requires_grad_(True)
        idx_f, w_f = fused_softmax_topk_router(logits, 4)
        top_v, idx_r = torch.topk(logits_ref, 4, dim=-1)
        w_r = F.softmax(top_v.float(), dim=-1)
        torch.testing.assert_close(logits.detach().gather(-1, idx_f).float(), top_v.detach().float(), rtol=0, atol=0)
        if dtype == torch.float32:
            assert torch.equal(idx_f, idx_r)
        torch.testing.assert_close(w_f, w_r, rtol=1e-5, atol=1e-5)
        grad_w = torch.randn_like(w_f)
        w_f.backward(grad_w)
        w_r.backward(grad_w)
        if dtype == torch.float32:
            torch.testing.assert_close(logits.grad.float(), logits_ref.grad.float(), rtol=2e-3, atol=2e-3)
        else:
            no_tie = (idx_f == idx_r).all(dim=-1)
            torch.testing.assert_close(
                logits.grad[no_tie].float(), logits_ref.grad[no_tie].float(), rtol=2e-3, atol=2e-3
            )

    # Nemotron / Inkling sigmoid top-k router (E=128, k=6, n_group=1 and E=64, k=8, n_group=8).
    for E, top_k, n_group, topk_group in ((128, 6, 1, 1), (64, 8, 8, 4)):
        logits = (torch.randn(256, E, device=DEV, dtype=torch.float32) * 0.5).requires_grad_(True)
        bias = torch.randn(E, device=DEV, dtype=torch.float32) * 0.1
        idx_f, w_f = fused_sigmoid_topk_router(
            logits, bias=bias, top_k=top_k, n_group=n_group, topk_group=topk_group, norm_topk_prob=True
        )
        assert idx_f.shape == (256, top_k) and w_f.shape == (256, top_k)
        assert torch.isfinite(w_f).all()
        w_f.sum().backward()
        assert torch.isfinite(logits.grad).all()


@gpu_test_main(exact_world_size=1, prefix="quack_grouped_mm", partial_state=False)
def run(ctx) -> dict:
    log(f"QuACK grouped GEMM & fused router GPU parity on {torch.cuda.get_device_name()}")
    checks: dict[str, bool] = {}
    record_check(checks, "quack_064_patch_state_active", test_quack_064_patch_state_active)
    record_check(checks, "quack_fwd_bwd_and_precomputed_cu_seqlens", test_quack_fwd_bwd_and_precomputed_cu_seqlens)
    record_check(checks, "quack_shape_invariant_cache_unseen_m", test_quack_shape_invariant_cache_unseen_m)
    record_check(
        checks, "quack_varlen_k_sparse_and_odd_counts_parity", test_quack_varlen_k_sparse_and_odd_counts_parity
    )
    record_check(checks, "fused_router_gpu_parity", test_fused_router_gpu_parity)
    return {"checks": checks}


if __name__ == "__main__":
    if "--varlen-k-subproc" in sys.argv:
        _run_varlen_k_sparse_and_odd_counts_body()
    else:
        run()
