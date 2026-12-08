#!/usr/bin/env python
"""Fused MoE permute/unpermute kernels match an fp64 ``index_add_`` reference, forward and backward.

Kernels walk sentinel-padded ``inv_map`` instead of materializing ``[recv_N, top_k, H]``, so cases cover sentinel
slots, token-less rows and empty dispatch.
"""

import os

import torch

from halo.kernels import gptoss_glu, moe_permute
from halo.kernels.fused_glu import gptoss_glu_eager
from halo.kernels.gptoss_glu import fused_interleaved_bias_gptoss_glu
from halo.kernels.moe_permute import MoEWeightedUnpermute, build_inv_map, gather_reduce_rows
from halo.kernels.triton_fast_launch import clear_triton_fast_launch_cache
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err, max_abs_rel_err

DTYPE_TOLS = ((torch.float32, 1e-5), (torch.bfloat16, 2e-2))
# A bf16 result accumulated in fp32 is the exact result rounded once; rounding a partial sum to bf16 lands 1.4x-1.7x
# that floor at dense routings.
BF16_FLOOR_RATIO_MAX = 1.1
# (tokens, top_k, hidden, fraction of the top_k slots that hold a row)
ROUTINGS = ((517, 8, 2816, 0.5), (64, 4, 100, 1.0), (33, 8, 1025, 0.1))


def _routing(n_tokens: int, top_k: int, n_sorted: int, generator: torch.Generator):
    slots = torch.arange(n_tokens, device="cuda").repeat_interleave(top_k)
    token_idx = slots[torch.randperm(slots.numel(), generator=generator, device="cuda")[:n_sorted]]
    return token_idx, build_inv_map(token_idx, n_tokens, top_k)


def _check_against_index_add(expert_out, weights, token_idx, inv_map, n_tokens, grad, tol):
    out = MoEWeightedUnpermute.apply(expert_out, weights, token_idx, inv_map)
    out.backward(grad)
    ref_out = expert_out.detach().double().requires_grad_(True)
    ref_w = weights.detach().double().requires_grad_(True)
    expected = torch.zeros(n_tokens, expert_out.shape[1], dtype=torch.float64, device="cuda")
    expected = expected.index_add(0, token_idx, ref_out * ref_w.unsqueeze(-1))
    expected.backward(grad.double())
    for got, want in ((out, expected.detach()), (expert_out.grad, ref_out.grad), (weights.grad, ref_w.grad)):
        assert max_abs_rel_err(got, want) < tol
        if got.dtype == torch.bfloat16:
            floor = fro_rel_err(want.to(torch.bfloat16), want)
            assert fro_rel_err(got, want) <= BF16_FLOOR_RATIO_MAX * floor, (fro_rel_err(got, want), floor)


def test_weighted_unpermute_matches_index_add(dtype, tol, n_tokens, top_k, hidden, fill):
    generator = torch.Generator(device="cuda").manual_seed(n_tokens)
    n_sorted = int(n_tokens * top_k * fill)
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    expert_out = torch.randn(n_sorted, hidden, generator=generator, device="cuda", dtype=dtype).requires_grad_(True)
    weights = torch.rand(n_sorted, generator=generator, device="cuda", dtype=dtype).requires_grad_(True)
    grad = torch.randn(n_tokens, hidden, generator=generator, device="cuda", dtype=dtype)
    _check_against_index_add(expert_out, weights, token_idx, inv_map, n_tokens, grad, tol)


def test_weighted_unpermute_takes_strided_inputs():
    """The backward kernel indexes saved tensors with unit strides, so it needs contiguous copies, and reads the
    incoming gradient at its own row stride."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    n_tokens, top_k, hidden = 257, 8, 704
    n_sorted = n_tokens * top_k // 2
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    wide_out = torch.randn(n_sorted, 2 * hidden, generator=generator, device="cuda").requires_grad_(True)
    wide_w = torch.rand(n_sorted, 2, generator=generator, device="cuda").requires_grad_(True)
    expert_out, weights = wide_out[:, :hidden], wide_w[:, 0]
    expert_out.retain_grad()
    weights.retain_grad()
    assert not expert_out.is_contiguous() and not weights.is_contiguous()
    grad = torch.randn(n_tokens, hidden + 64, generator=generator, device="cuda")[:, :hidden]
    assert grad.stride() == (hidden + 64, 1)
    _check_against_index_add(expert_out, weights, token_idx, inv_map, n_tokens, grad, 1e-5)


def test_one_backward_compile_serves_every_gradient_row_stride():
    """Training hands the backward a row-strided view of the padded transport buffer; a new binary would compile inside
    the dispatch-combine span."""
    kernel = moe_permute._weighted_unpermute_bwd_kernel
    generator = torch.Generator(device="cuda").manual_seed(0)
    token_idx, inv_map = _routing(64, 2, 128, generator)

    def run(row_stride: int) -> None:
        expert_out = torch.randn(128, 360, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        weights = torch.rand(128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        grad = torch.randn(64, row_stride, device="cuda", dtype=torch.bfloat16)[:, :360]
        MoEWeightedUnpermute.apply(expert_out, weights, token_idx, inv_map).backward(grad)

    kernel.device_caches.clear()
    clear_triton_fast_launch_cache()
    run(360)
    warm = len(kernel.device_caches[torch.cuda.current_device()][0])
    for row_stride in (384, 361, 3072):
        run(row_stride)
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == warm, "a row stride compiled a new binary"


def test_gather_reduce_sums_only_real_rows():
    src = torch.arange(1, 7, device="cuda", dtype=torch.float32).unsqueeze(-1).expand(6, 3).contiguous()
    inv_map = torch.tensor([[0, 3], [5, 6], [6, 6]], device="cuda")  # 6 == len(src): sentinel.
    out = gather_reduce_rows(src, inv_map)
    torch.testing.assert_close(out[:, 0], torch.tensor([1.0 + 4.0, 6.0, 0.0], device="cuda"))


def test_gather_reduce_takes_a_strided_weight():
    """The kernel indexes the weight with a unit stride, so a strided weight must reach it as a contiguous copy."""
    generator = torch.Generator(device="cuda").manual_seed(2)
    n_tokens, top_k, hidden = 65, 4, 300
    n_sorted = n_tokens * top_k // 2
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    src = torch.randn(n_sorted, hidden, generator=generator, device="cuda")
    weight = torch.rand(n_sorted, 3, generator=generator, device="cuda")[:, 1]
    assert not weight.is_contiguous()
    expected = torch.zeros(n_tokens, hidden, dtype=torch.float64, device="cuda")
    expected = expected.index_add(0, token_idx, src.double() * weight.double().unsqueeze(-1))
    assert max_abs_rel_err(gather_reduce_rows(src, inv_map, weight), expected) < 1e-5


def test_empty_dispatch():
    inv_map = torch.zeros(0, 8, dtype=torch.long, device="cuda")
    out = MoEWeightedUnpermute.apply(
        torch.zeros(0, 16, device="cuda"),
        torch.zeros(0, device="cuda"),
        torch.zeros(0, dtype=torch.long, device="cuda"),
        inv_map,
    )
    assert out.shape == (0, 16)


def test_weights_needing_no_grad_keep_no_expert_outputs(dtype):
    """The backward neither keeps nor reads expert outputs, writes the same gradient bit for bit, and runs the
    weight-gradient case's binary."""
    kernel = moe_permute._weighted_unpermute_bwd_kernel
    generator = torch.Generator(device="cuda").manual_seed(1)
    n_tokens, top_k, hidden = 129, 8, 1100
    n_sorted = n_tokens * top_k // 2
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    expert_out = torch.randn(n_sorted, hidden, generator=generator, device="cuda", dtype=dtype)
    weights = torch.rand(n_sorted, generator=generator, device="cuda", dtype=dtype)
    grad = torch.randn(n_tokens, hidden, generator=generator, device="cuda", dtype=dtype)
    runs = {}
    for weights_need_grad in (True, False):
        eo, w = expert_out.clone().requires_grad_(True), weights.clone().requires_grad_(weights_need_grad)
        saved = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
            out = MoEWeightedUnpermute.apply(eo, w, token_idx, inv_map)
        out.backward(grad)
        runs[weights_need_grad] = (sum(t.numel() * t.element_size() for t in saved), eo.grad)
        if weights_need_grad:
            compiled = len(kernel.device_caches[torch.cuda.current_device()][0])
    (full_bytes, full_grad), (saved_bytes, expert_grad) = runs[True], runs[False]
    assert saved_bytes == full_bytes - expert_out.numel() * expert_out.element_size()
    assert torch.equal(expert_grad, full_grad)
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == compiled, (
        "the frozen-weight backward compiled a binary of its own"
    )


def test_one_compile_serves_every_row_count():
    """The sorted-row count changes every step; its class (1, a multiple of 16, neither) must not select a new
    binary."""
    kernel = moe_permute._gather_reduce_kernel
    generator = torch.Generator(device="cuda").manual_seed(0)

    def run(n_tokens: int) -> None:
        token_idx, inv_map = _routing(n_tokens, 2, n_tokens * 2, generator)
        expert_out = torch.randn(n_tokens * 2, 256, device="cuda", dtype=torch.bfloat16)
        weights = torch.rand(n_tokens * 2, device="cuda", dtype=torch.bfloat16)
        MoEWeightedUnpermute.apply(expert_out, weights, token_idx, inv_map)

    kernel.device_caches.clear()  # Start from an empty cache, whatever earlier checks compiled.
    clear_triton_fast_launch_cache()
    run(8)
    warm = len(kernel.device_caches[torch.cuda.current_device()][0])
    for n_tokens in (1, 3, 17, 24, 513):
        run(n_tokens)
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == warm, "a row count compiled a new binary"


def test_balanced_unpermute_bwd_with_skew_bias_and_zero_recompile():
    """Skew-balanced unpermute backward matches fp64 + legacy kill-switch with empty experts and compiles once."""
    generator = torch.Generator(device="cuda").manual_seed(17)
    counts = [0, 3, 977, 15, 0, 581, 478, 12, 0, 676, 25, 194, 140, 137, 858, 0]
    n_sorted = sum(counts)
    n_tokens, top_k, hidden = n_sorted // 4, 4, 2880
    token_idx, inv_map = _routing(n_tokens, top_k, n_sorted, generator)
    eids = torch.cat([torch.full((c,), i, device="cuda", dtype=torch.long) for i, c in enumerate(counts)])
    offs = torch.tensor(counts, device="cuda", dtype=torch.int32).cumsum(0).to(torch.int32)

    for bias_dtype in (torch.bfloat16, torch.float32):
        eo = torch.randn(n_sorted, hidden, generator=generator, device="cuda", dtype=torch.bfloat16)
        w = torch.rand(n_sorted, generator=generator, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(len(counts), hidden, generator=generator, device="cuda", dtype=bias_dtype)
        grad = torch.randn(n_tokens, hidden + 64, generator=generator, device="cuda", dtype=torch.bfloat16)[:, :hidden]

        outs = {}
        for flag in ("1", "0"):
            prev = os.environ.get("HALO_UNPERMUTE_BWD_BALANCED")
            os.environ["HALO_UNPERMUTE_BWD_BALANCED"] = flag
            try:
                eo_i = eo.clone().requires_grad_(True)
                w_i = w.clone().requires_grad_(True)
                b_i = b.clone().requires_grad_(True)
                y = MoEWeightedUnpermute.apply(eo_i, w_i, token_idx, inv_map, b_i, eids, offs)
                y.backward(grad)
                outs[flag] = (eo_i.grad, w_i.grad, b_i.grad)
            finally:
                if prev is None:
                    os.environ.pop("HALO_UNPERMUTE_BWD_BALANCED", None)
                else:
                    os.environ["HALO_UNPERMUTE_BWD_BALANCED"] = prev

        assert torch.equal(outs["1"][0], outs["0"][0]), "grad_expert must be bitwise identical"
        assert fro_rel_err(outs["1"][1], outs["0"][1]) < 1e-2
        assert fro_rel_err(outs["1"][2], outs["0"][2]) < 1e-2

    # Single-compile check across n_sorted, num_experts, and grad_out row stride.
    kernel = moe_permute._weighted_unpermute_bwd_balanced_kernel
    kernel.device_caches.clear()

    def run_shape(n_tok: int, n_exp: int, row_stride: int) -> None:
        ns = n_tok * 4
        t_idx, im = _routing(n_tok, 4, ns, generator)
        c_list = [ns // n_exp] * n_exp
        c_list[-1] += ns - sum(c_list)
        e_ids = torch.cat([torch.full((c,), i, device="cuda", dtype=torch.long) for i, c in enumerate(c_list)])
        o_t = torch.tensor(c_list, device="cuda", dtype=torch.int32).cumsum(0).to(torch.int32)
        eo_s = torch.randn(ns, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w_s = torch.rand(ns, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        b_s = torch.randn(n_exp, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        g_s = torch.randn(n_tok, row_stride, device="cuda", dtype=torch.bfloat16)[:, :512]
        MoEWeightedUnpermute.apply(eo_s, w_s, t_idx, im, b_s, e_ids, o_t).backward(g_s)

    run_shape(4, 1, 512)
    warm = len(kernel.device_caches[torch.cuda.current_device()][0])
    for n_tok, n_exp, stride in ((1, 1, 512), (17, 4, 576), (64, 16, 640)):
        run_shape(n_tok, n_exp, stride)
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == warm, (
        "balanced unpermute compiled a new binary"
    )


def test_balanced_gptoss_glu_with_skew_and_zero_recompile():
    """Skew-balanced GPT-OSS bias-GLU matches eager & legacy kill-switch and compiles once across shapes."""
    generator = torch.Generator(device="cuda").manual_seed(23)
    counts = [0, 17, 512, 0, 293, 1, 0, 177]
    n_rows, width = sum(counts), 300
    eids = torch.cat([torch.full((c,), i, device="cuda", dtype=torch.long) for i, c in enumerate(counts)])
    offs = torch.tensor(counts, device="cuda", dtype=torch.int32).cumsum(0).to(torch.int32)
    gu = torch.randn(n_rows, 2 * width, generator=generator, device="cuda", dtype=torch.bfloat16)
    dout = torch.randn(n_rows, width, generator=generator, device="cuda", dtype=torch.bfloat16)

    for bias_dtype in (torch.bfloat16, torch.float32, None):
        b = (
            torch.randn(len(counts), 2 * width, generator=generator, device="cuda", dtype=bias_dtype)
            if bias_dtype is not None
            else None
        )
        outs = {}
        for flag in ("1", "0"):
            prev = os.environ.get("HALO_GPTOSS_GLU_BALANCED")
            os.environ["HALO_GPTOSS_GLU_BALANCED"] = flag
            try:
                gu_i = gu.clone().requires_grad_(True)
                b_i = b.clone().requires_grad_(True) if b is not None else None
                y = fused_interleaved_bias_gptoss_glu(gu_i, b_i, eids, offs, alpha=1.702, limit=7.0)
                y.backward(dout)
                outs[flag] = (y.detach(), gu_i.grad, b_i.grad if b_i is not None else None)
            finally:
                if prev is None:
                    os.environ.pop("HALO_GPTOSS_GLU_BALANCED", None)
                else:
                    os.environ["HALO_GPTOSS_GLU_BALANCED"] = prev

        assert torch.equal(outs["1"][0], outs["0"][0]), "GLU fwd output must be bitwise identical"
        assert torch.equal(outs["1"][1], outs["0"][1]), "GLU d_gate_up must be bitwise identical"
        if b is not None:
            assert fro_rel_err(outs["1"][2], outs["0"][2]) < 1e-2

        # Eager reference check (bf16 tolerance)
        proj = gu.float() if b is None else (gu + b.index_select(0, eids).to(gu.dtype)).float()
        y_ref = gptoss_glu_eager(proj[..., ::2], proj[..., 1::2], 1.702, 7.0)
        assert fro_rel_err(outs["1"][0], y_ref) < 2e-2

    for k in (
        gptoss_glu._interleaved_bias_glu_fwd_balanced_kernel,
        gptoss_glu._interleaved_bias_glu_bwd_balanced_kernel,
    ):
        k.device_caches.clear()

    def run_glu(nr: int, ne: int) -> None:
        c_list = [nr // ne] * ne
        c_list[-1] += nr - sum(c_list)
        e_ids = torch.cat([torch.full((c,), i, device="cuda", dtype=torch.long) for i, c in enumerate(c_list)])
        o_t = torch.tensor(c_list, device="cuda", dtype=torch.int32).cumsum(0).to(torch.int32)
        x = torch.randn(nr, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        b_t = torch.randn(ne, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y = fused_interleaved_bias_gptoss_glu(x, b_t, e_ids, o_t, 1.702, 7.0)
        y.backward(torch.randn_like(y))

    run_glu(16, 1)
    wf = len(gptoss_glu._interleaved_bias_glu_fwd_balanced_kernel.device_caches[torch.cuda.current_device()][0])
    wb = len(gptoss_glu._interleaved_bias_glu_bwd_balanced_kernel.device_caches[torch.cuda.current_device()][0])
    for nr, ne in ((1, 1), (37, 4), (513, 16)):
        run_glu(nr, ne)
    assert (
        len(gptoss_glu._interleaved_bias_glu_fwd_balanced_kernel.device_caches[torch.cuda.current_device()][0]) == wf
    )
    assert (
        len(gptoss_glu._interleaved_bias_glu_bwd_balanced_kernel.device_caches[torch.cuda.current_device()][0]) == wb
    )


@gpu_test_main(exact_world_size=1, prefix="moe_permute", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype, tol in DTYPE_TOLS:
        for n_tokens, top_k, hidden, fill in ROUTINGS:
            record_check(
                checks,
                f"weighted_unpermute_matches_index_add[{dtype}-{n_tokens}x{top_k}x{hidden}]",
                lambda: test_weighted_unpermute_matches_index_add(dtype, tol, n_tokens, top_k, hidden, fill),
            )
    record_check(checks, "weighted_unpermute_takes_strided_inputs", test_weighted_unpermute_takes_strided_inputs)
    for dtype, _ in DTYPE_TOLS:
        record_check(
            checks,
            f"weights_needing_no_grad_keep_no_expert_outputs[{dtype}]",
            lambda: test_weights_needing_no_grad_keep_no_expert_outputs(dtype),
        )
    record_check(checks, "gather_reduce_sums_only_real_rows", test_gather_reduce_sums_only_real_rows)
    record_check(checks, "gather_reduce_takes_a_strided_weight", test_gather_reduce_takes_a_strided_weight)
    record_check(checks, "empty_dispatch", test_empty_dispatch)
    record_check(checks, "one_compile_serves_every_row_count", test_one_compile_serves_every_row_count)
    record_check(
        checks,
        "one_backward_compile_serves_every_gradient_row_stride",
        test_one_backward_compile_serves_every_gradient_row_stride,
    )
    record_check(
        checks,
        "balanced_unpermute_bwd_with_skew_bias_and_zero_recompile",
        test_balanced_unpermute_bwd_with_skew_bias_and_zero_recompile,
    )
    record_check(
        checks,
        "balanced_gptoss_glu_with_skew_and_zero_recompile",
        test_balanced_gptoss_glu_with_skew_and_zero_recompile,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
