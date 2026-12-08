#!/usr/bin/env python
"""GPU parity and lifecycle tests for QuACK frozen softcapped-SwiGLU epilogue fusion."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.fused_glu import softcapped_silu_mul_eager
from halo.kernels.quack_gated_epilogue import (
    can_run_quack_softcapped_ffn,
    clear_quack_gated_epilogue_cache,
    deinterleave_gate_up_inplace,
    interleave_gate_up_inplace,
    quack_frozen_softcapped_ffn,
)
from halo.kernels.quack_grouped_mm import quack_grouped_mm_2d3d
from tests.common.harness import gpu_test_main, record_check

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

CASES = (
    (4.0, 25.0, 0),
    (4.0, 25.0, 2),
    (2.5, 10.0, 1),
)


def _rel_l2(ref: torch.Tensor, cand: torch.Tensor) -> float:
    return float((ref.float() - cand.float()).norm().item() / max(ref.float().norm().item(), 1e-8))


@pytest.mark.parametrize(("gate_cap", "up_cap", "empty_tail"), CASES)
def test_quack_frozen_softcapped_ffn_fwd_bwd_and_nograd_parity(gate_cap: float, up_cap: float, empty_tail: int):
    device = torch.device("cuda")
    E, M, H, I = 16, 256, 256, 128
    torch.manual_seed(7)
    active = E - empty_tail
    counts = torch.full((active,), M // active, dtype=torch.long, device=device)
    counts[0] += M - counts.sum()
    if empty_tail:
        counts = torch.cat([counts, torch.zeros(empty_tail, dtype=torch.long, device=device)])
    offs = counts.cumsum(0).to(torch.int32)

    x_base = torch.randn(M, H, device=device, dtype=torch.bfloat16) * 0.2
    w_gu = torch.randn(E, H, 2 * I, device=device, dtype=torch.bfloat16) * 0.05
    w_dn = torch.randn(E, I, H, device=device, dtype=torch.bfloat16) * 0.05
    dout = torch.randn(M, H, device=device, dtype=torch.bfloat16) * 0.2

    if not can_run_quack_softcapped_ffn(x_base, w_gu, w_dn, offs):
        pytest.skip("QuACK gated epilogue unsupported on this device")

    # Eager FP32-GLU reference
    x_ref = x_base.clone().requires_grad_(True)
    pre_ref = quack_grouped_mm_2d3d(x_ref, w_gu, offs)
    g_ref, u_ref = pre_ref.chunk(2, dim=-1)
    post_ref = softcapped_silu_mul_eager(g_ref, u_ref, gate_cap, up_cap)
    out_ref = quack_grouped_mm_2d3d(post_ref, w_dn, offs)
    (dx_ref,) = torch.autograd.grad(out_ref, x_ref, dout)

    # Fused QuACK epilogue (grad enabled + no_grad checkpoint forward)
    w_gu_inter = w_gu.clone()
    interleave_gate_up_inplace(w_gu_inter)

    x_cand = x_base.clone().requires_grad_(True)
    out_cand = quack_frozen_softcapped_ffn(x_cand, w_gu_inter, w_dn, offs, gate_cap=gate_cap, up_cap=up_cap)
    (dx_cand,) = torch.autograd.grad(out_cand, x_cand, dout)

    with torch.no_grad():
        out_nograd = quack_frozen_softcapped_ffn(x_base, w_gu_inter, w_dn, offs, gate_cap=gate_cap, up_cap=up_cap)

    assert _rel_l2(out_ref, out_cand) < 1e-2
    assert _rel_l2(out_ref, out_nograd) < 1e-2
    assert torch.equal(out_cand.detach(), out_nograd)
    assert _rel_l2(dx_ref, dx_cand) < 1e-2

    # Roundtrip de-interleave restores bit-exact canonical weights.
    deinterleave_gate_up_inplace(w_gu_inter)
    assert torch.equal(w_gu_inter, w_gu)
    clear_quack_gated_epilogue_cache()


@gpu_test_main(exact_world_size=1, prefix="quack_gated_epilogue", partial_state=False)
def run(_ctx) -> dict:
    checks: dict[str, bool] = {}
    for gate_cap, up_cap, empty_tail in CASES:
        record_check(
            checks,
            f"quack_frozen_softcapped_ffn[{gate_cap}-{up_cap}-tail{empty_tail}]",
            lambda gc=gate_cap, uc=up_cap, et=empty_tail: test_quack_frozen_softcapped_ffn_fwd_bwd_and_nograd_parity(
                gc, uc, et
            ),
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
