#!/usr/bin/env python
"""Inkling 2's block attention residual at Inkling-2-Small's width (4608), over the eight finished blocks of the final
residual, 8,192 tokens, one and three queries: the toolkit's matmul forward matches upstream's residual, which
transformers 5.24 runs as the eager attention, and peaks no higher in its forward and backward."""

import os
import time
from types import SimpleNamespace

import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from halo.kernels.block_residual_readout import _split_h_dims, block_residual_readout
from halo.models.families.inkling2 import UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD, _block_attention_residual_forward
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
HIDDEN, BLOCKS, TOKENS = 4608, 8, 8192
SPLIT_H_CASES = (2304, 2240)


def _scored(forward, module, block_states, partial, probe):
    """``(outputs, input gradients, seconds, peak GiB above the inputs)`` of one forward and backward."""
    block_states.grad = partial.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    outputs = torch.stack(forward(module, block_states, partial))
    (outputs * probe).sum().backward()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    return outputs.detach(), (block_states.grad.float(), partial.grad.clone()), seconds, peak


def check_matches_upstream_in_no_more_memory(num_queries: int) -> None:
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(num_queries)
    torch.nn.init.normal_(module.query, std=1.0, generator=generator)
    # The decoder hands the finished blocks in the run dtype and the partial block in fp32.
    block_states = torch.randn(
        1, TOKENS, BLOCKS, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator
    ).requires_grad_()
    partial = torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator).requires_grad_()
    probe = torch.randn(num_queries, 1, TOKENS, HIDDEN, device=DEV, generator=generator)
    runs = {}
    for name, forward in (
        ("upstream", UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD),
        ("toolkit", _block_attention_residual_forward),
    ):
        _scored(forward, module, block_states, partial, probe)
        runs[name] = _scored(forward, module, block_states, partial, probe)
    upstream, toolkit = runs["upstream"], runs["toolkit"]
    log(
        f"  {num_queries} queries, {TOKENS:,} tokens fwd+bwd: upstream {upstream[2] * 1e3:.1f} ms / {upstream[3]:.2f} "
        f"GiB peak, toolkit {toolkit[2] * 1e3:.1f} ms / {toolkit[3]:.2f} GiB peak"
    )
    torch.testing.assert_close(toolkit[0], upstream[0], rtol=1e-4, atol=1e-4)
    # The block states' gradient is bf16: the two fp32 sums round to neighbouring values.
    torch.testing.assert_close(toolkit[1][0], upstream[1][0], rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(toolkit[1][1], upstream[1][1], rtol=1e-4, atol=1e-4)
    assert toolkit[3] <= upstream[3], f"the toolkit residual peaks at {toolkit[3]:.2f} GiB, upstream {upstream[3]:.2f}"


def _run_readout(block_states, partial, query, grad_out, split_flag: str | None = None):
    prev = os.environ.get("HALO_BLOCK_RESIDUAL_SPLIT_H")
    try:
        if split_flag is not None:
            os.environ["HALO_BLOCK_RESIDUAL_SPLIT_H"] = split_flag
        b = block_states.detach().clone().requires_grad_(True)
        p = partial.detach().clone().requires_grad_(True)
        q = query.detach().clone().requires_grad_(True)
        out = block_residual_readout(b, p, q, eps=1e-6)
        out.backward(grad_out)
        return out.detach(), b.grad.detach(), p.grad.detach(), q.grad.detach()
    finally:
        if split_flag is not None:
            if prev is None:
                os.environ.pop("HALO_BLOCK_RESIDUAL_SPLIT_H", None)
            else:
                os.environ["HALO_BLOCK_RESIDUAL_SPLIT_H"] = prev


def _eager_readout(block_states, partial, query, grad_out):
    b = block_states.detach().clone().requires_grad_(True)
    p = partial.detach().clone().requires_grad_(True)
    q = query.detach().clone().requires_grad_(True)
    stacked = torch.cat([b, p.unsqueeze(-2)], dim=-2).float()
    normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + 1e-6)
    hidden = normed.shape[-1]
    weights = (normed @ q.float().view(-1, hidden).T * hidden**-0.5).softmax(dim=-2)
    out = weights.transpose(-1, -2) @ normed
    out.backward(grad_out)
    return out.detach(), b.grad.detach(), p.grad.detach(), q.grad.detach()


def check_split_h_q1_matches_padded(
    hidden: int, num_blocks: int, block_dtype: torch.dtype, partial_dtype: torch.dtype
) -> None:
    assert _split_h_dims(hidden) is not None, f"expected split-H path for hidden={hidden}"
    tokens = 256
    generator = torch.Generator(device=DEV).manual_seed(
        hidden + num_blocks * 17 + (1 if block_dtype == torch.bfloat16 else 0)
    )
    block_states = torch.randn(1, tokens, num_blocks, hidden, device=DEV, dtype=block_dtype, generator=generator)
    partial = torch.randn(1, tokens, hidden, device=DEV, dtype=partial_dtype, generator=generator)
    query = torch.randn(hidden, device=DEV, dtype=torch.float32, generator=generator)
    grad_out = torch.randn(1, tokens, 1, hidden, device=DEV, dtype=torch.float32, generator=generator)

    split_out, split_db, split_dp, split_dq = _run_readout(block_states, partial, query, grad_out, split_flag="1")
    pad_out, pad_db, pad_dp, pad_dq = _run_readout(block_states, partial, query, grad_out, split_flag="0")

    torch.testing.assert_close(split_out, pad_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(split_dq, pad_dq, rtol=1e-5, atol=1e-5)
    dp_tol = (1e-5, 1e-5) if partial_dtype == torch.float32 else (1e-2, 2e-2)
    torch.testing.assert_close(split_dp.float(), pad_dp.float(), rtol=dp_tol[0], atol=dp_tol[1])
    assert split_db.shape == block_states.shape
    if num_blocks > 0:
        db_tol = (1e-5, 1e-5) if block_dtype == torch.float32 else (1e-2, 2e-2)
        torch.testing.assert_close(split_db.float(), pad_db.float(), rtol=db_tol[0], atol=db_tol[1])


def check_pow2_q1_matches_eager(hidden: int, num_blocks: int, dtype: torch.dtype) -> None:
    assert _split_h_dims(hidden) is None, f"expected non-split path for hidden={hidden}"
    tokens = 256
    generator = torch.Generator(device=DEV).manual_seed(hidden + num_blocks * 31)
    block_states = torch.randn(1, tokens, num_blocks, hidden, device=DEV, dtype=dtype, generator=generator)
    partial = torch.randn(1, tokens, hidden, device=DEV, dtype=dtype, generator=generator)
    query = torch.randn(hidden, device=DEV, dtype=torch.float32, generator=generator)
    grad_out = torch.randn(1, tokens, 1, hidden, device=DEV, dtype=torch.float32, generator=generator)

    got_out, got_db, got_dp, got_dq = _run_readout(block_states, partial, query, grad_out, split_flag="1")
    ref_out, ref_db, ref_dp, ref_dq = _eager_readout(block_states, partial, query, grad_out)

    torch.testing.assert_close(got_out, ref_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(got_dq, ref_dq, rtol=1e-4, atol=1e-4)
    g_tol = (1e-5, 1e-5) if dtype == torch.float32 else (1e-2, 2e-2)
    torch.testing.assert_close(got_dp.float(), ref_dp.float(), rtol=g_tol[0], atol=g_tol[1])
    if num_blocks > 0:
        torch.testing.assert_close(got_db.float(), ref_db.float(), rtol=g_tol[0], atol=g_tol[1])


@gpu_test_main(exact_world_size=1, prefix="inkling2_block_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "one_query", lambda: check_matches_upstream_in_no_more_memory(1))
    record_check(checks, "three_queries", lambda: check_matches_upstream_in_no_more_memory(3))
    for hidden in SPLIT_H_CASES:
        for num_blocks in (0, 7):
            record_check(
                checks,
                f"split_h{hidden}_nb{num_blocks}_fp32",
                lambda h=hidden, nb=num_blocks: check_split_h_q1_matches_padded(h, nb, torch.float32, torch.float32),
            )
            record_check(
                checks,
                f"split_h{hidden}_nb{num_blocks}_bf16_partial_fp32",
                lambda h=hidden, nb=num_blocks: check_split_h_q1_matches_padded(h, nb, torch.bfloat16, torch.float32),
            )
            record_check(
                checks,
                f"split_h{hidden}_nb{num_blocks}_bf16",
                lambda h=hidden, nb=num_blocks: check_split_h_q1_matches_padded(h, nb, torch.bfloat16, torch.bfloat16),
            )
    for num_blocks in (0, 7):
        for label, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
            record_check(
                checks,
                f"pow2_h4096_nb{num_blocks}_{label}",
                lambda nb=num_blocks, dt=dtype: check_pow2_q1_matches_eager(4096, nb, dt),
            )
    return {"checks": checks}


if __name__ == "__main__":
    run()
