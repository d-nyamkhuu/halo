#!/usr/bin/env python
"""Direct GPU numeric parity for Inkling 2's fused Triton relative-bias + sink FlashAttention at ``head_dim=128``.

Compares ``inkling2_relative_attention_factored`` (and the ``inkling2_relative_flex_attention`` dispatch with
``HALO_INKLING2_TRITON_ATTN`` on/off) against eager SDPA with additive factored relative bias and virtual sink column
in fp32, covering outputs and all input/projection/LoRA gradients across sliding-window, full-causal, packed-document,
padded, and split vs grouped dKV modes."""

from __future__ import annotations

import os
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from halo.kernels.inkling2_relative_attention import (
    _launch_build_bias_ring,
    _ring_extent,
    inkling2_relative_attention_factored,
    warm_inkling2_relative_triton_kernels,
)
from halo.models.attention.inkling2_relative_flex import (
    FactoredRelativeLogits,
    _triton_bounds,
    inkling2_relative_flex_attention,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"


@contextmanager
def _env_var(name: str, value: str | None):
    prev = os.environ.get(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = prev


def _eager_sdpa_with_sink(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj: torch.Tensor,
    sinks: torch.Tensor,
    first: torch.Tensor,
    valid: torch.Tensor | None,
    *,
    scaling: float,
) -> torch.Tensor:
    """Reference attention in fp32 using additive factored relative bias and a virtual sink column."""
    B, H, L, _ = query.shape
    KV_H = key.shape[1]
    gqa = H // KV_H
    extent = rel_proj.shape[-1]

    q = query.float()
    k = key.float().repeat_interleave(gqa, dim=1) if gqa > 1 else key.float()
    v = value.float().repeat_interleave(gqa, dim=1) if gqa > 1 else value.float()
    # [B, L, H, extent] -> [B, H, L, extent]
    bias = torch.matmul(rel_states.float(), rel_proj.float()).transpose(1, 2)
    sinks_f = sinks.float()

    idx = torch.arange(L, device=query.device, dtype=torch.int32)
    distance = idx[:, None] - idx[None, :]
    keep = (idx[None, :] <= idx[:, None]).unsqueeze(0) & (idx[None, :] >= first[:, :, None])
    if valid is not None:
        keep = keep & (valid[:, None, :] > 0)

    offsets = distance.clamp(0, extent - 1).to(torch.long).expand(B, H, -1, -1)
    rel_term = bias.gather(-1, offsets) * (distance < extent).to(bias.dtype)
    scores = torch.matmul(q, k.transpose(-1, -2)) * scaling + rel_term
    scores = scores.masked_fill(~keep[:, None], float("-inf"))
    # Virtual sink column with value zero.
    probs = torch.cat((scores, sinks_f), dim=-1).softmax(dim=-1)[..., :-1]
    return torch.matmul(probs, v).transpose(1, 2)


def _rel_err(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return (actual.float() - expected.float()).norm().item() / expected.float().norm().clamp(min=1e-6).item()


def _max_abs(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return (actual.float() - expected.float()).abs().max().item()


def check_fp32_head_dim_128_parity(
    *,
    sliding_window: int | None,
    split_dkv_heads: bool,
    documents: tuple[int, ...] = (256,),
    pad_left: int = 0,
    all_masked_row: bool = False,
) -> None:
    """Exact fp32 parity against eager SDPA at ``head_dim=128`` with sinks on."""
    torch.manual_seed(17 if sliding_window else 19)
    B = 2 if (pad_left > 0 or all_masked_row) else 1
    H, KV_H, D, rank, extent = 12, 2, 128, 16, 128
    L = sum(documents)
    scaling = D**-0.5

    position_ids = torch.cat([torch.arange(n, device=DEV) for n in documents]).unsqueeze(0)
    if B > 1:
        position_ids = position_ids.expand(B, -1).contiguous()
    padding_mask = None
    if pad_left > 0 or all_masked_row:
        padding_mask = torch.ones((B, L), dtype=torch.long, device=DEV)
        if pad_left > 0:
            padding_mask[0, :pad_left] = 0
        if all_masked_row:
            padding_mask[1, :] = 0
    first, valid = _triton_bounds(position_ids, padding_mask, sliding_window, B, L)

    q_src = torch.randn((B, H, L, D), device=DEV, dtype=torch.float32) * 0.25
    k_src = torch.randn((B, KV_H, L, D), device=DEV, dtype=torch.float32) * 0.25
    v_src = torch.randn((B, KV_H, L, D), device=DEV, dtype=torch.float32) * 0.25
    rs_src = torch.randn((B, L, H, rank), device=DEV, dtype=torch.float32) * 0.25
    rp_src = torch.randn((rank, extent), device=DEV, dtype=torch.float32) * 0.25
    sink_src = torch.randn((B, H, L, 1), device=DEV, dtype=torch.float32) * 0.5
    cotangent = torch.randn((B, L, H, D), device=DEV, dtype=torch.float32)

    q_t, k_t, v_t, rs_t, rp_t, s_t = (
        t.detach().clone().requires_grad_(True) for t in (q_src, k_src, v_src, rs_src, rp_src, sink_src)
    )
    out_t = inkling2_relative_attention_factored(
        q_t,
        k_t,
        v_t,
        rs_t,
        rp_t,
        s_t,
        first,
        valid,
        scaling=scaling,
        sliding_window=sliding_window,
        split_dkv_heads=split_dkv_heads,
    )
    out_t.backward(cotangent)

    q_r, k_r, v_r, rs_r, rp_r, s_r = (
        t.detach().clone().requires_grad_(True) for t in (q_src, k_src, v_src, rs_src, rp_src, sink_src)
    )
    out_r = _eager_sdpa_with_sink(q_r, k_r, v_r, rs_r, rp_r, s_r, first, valid, scaling=scaling)
    out_r.backward(cotangent)

    assert torch.isfinite(out_t).all(), "non-finite Triton output"
    out_err = _max_abs(out_t, out_r)
    grad_errs = {
        name: _max_abs(got.grad, want.grad)
        for name, got, want in (
            ("dq", q_t, q_r),
            ("dk", k_t, k_r),
            ("dv", v_t, v_r),
            ("d_rel_states", rs_t, rs_r),
            ("d_rel_proj", rp_t, rp_r),
            ("dsink", s_t, s_r),
        )
    }
    worst_name = max(grad_errs, key=grad_errs.get)
    log(f"  fp32 out max_abs={out_err:.2e}, worst grad {worst_name}={grad_errs[worst_name]:.2e}")
    assert out_err < 2e-4, f"fp32 output max_abs {out_err:.2e}"
    assert grad_errs[worst_name] < 5e-4, f"fp32 grad {worst_name} max_abs {grad_errs[worst_name]:.2e}"


def check_bf16_head_dim_128_factored_and_lora_grads() -> None:
    """Inkling-2-Small geometry (H=48, KV=8, D=128, extent=1024, rank=16) in bf16 with sinks and LoRA projection grads."""
    torch.manual_seed(23)
    B, H, KV_H, D, rank, extent = 1, 48, 8, 128, 16, 1024
    documents = (384, 512, 256)
    L = sum(documents)
    hidden_in = 128
    lora_r = 8
    scaling = D**-0.5

    position_ids = torch.cat([torch.arange(n, device=DEV) for n in documents]).unsqueeze(0)
    first, valid = _triton_bounds(position_ids, None, extent, B, L)

    q_src = torch.randn((B, H, L, D), device=DEV, dtype=torch.bfloat16) * 0.25
    k_src = torch.randn((B, KV_H, L, D), device=DEV, dtype=torch.bfloat16) * 0.25
    v_src = torch.randn((B, KV_H, L, D), device=DEV, dtype=torch.bfloat16) * 0.25
    x_src = torch.randn((B, L, hidden_in), device=DEV, dtype=torch.bfloat16) * 0.25
    base_w = torch.randn((H * rank, hidden_in), device=DEV, dtype=torch.bfloat16) * (hidden_in**-0.5)
    lora_a_src = torch.randn((lora_r, hidden_in), device=DEV, dtype=torch.bfloat16) * 0.1
    lora_b_src = torch.randn((H * rank, lora_r), device=DEV, dtype=torch.bfloat16) * 0.1
    rp_src = torch.randn((rank, extent), device=DEV, dtype=torch.bfloat16) * 0.25
    sink_src = torch.randn((B, H, L, 1), device=DEV, dtype=torch.bfloat16) * 0.5
    cotangent = torch.randn((B, L, H, D), device=DEV, dtype=torch.bfloat16)

    def run_triton(dtype: torch.dtype):
        q = q_src.to(dtype).detach().requires_grad_(True)
        k = k_src.to(dtype).detach().requires_grad_(True)
        v = v_src.to(dtype).detach().requires_grad_(True)
        la = lora_a_src.to(dtype).detach().requires_grad_(True)
        lb = lora_b_src.to(dtype).detach().requires_grad_(True)
        rp = rp_src.to(dtype).detach().requires_grad_(True)
        s = sink_src.to(dtype).detach().requires_grad_(True)
        rel_states = (F.linear(x_src.to(dtype), base_w.to(dtype)) + F.linear(F.linear(x_src.to(dtype), la), lb)).view(
            B, L, H, rank
        )
        out = inkling2_relative_attention_factored(
            q, k, v, rel_states, rp, s, first, valid, scaling=scaling, sliding_window=extent
        )
        out.backward(cotangent.to(dtype))
        return out.detach(), {
            "q": q.grad,
            "k": k.grad,
            "v": v.grad,
            "lora_A": la.grad,
            "lora_B": lb.grad,
            "proj": rp.grad,
            "sink": s.grad,
        }

    def run_eager_fp32():
        q = q_src.float().detach().requires_grad_(True)
        k = k_src.float().detach().requires_grad_(True)
        v = v_src.float().detach().requires_grad_(True)
        la = lora_a_src.float().detach().requires_grad_(True)
        lb = lora_b_src.float().detach().requires_grad_(True)
        rp = rp_src.float().detach().requires_grad_(True)
        s = sink_src.float().detach().requires_grad_(True)
        rel_states = (F.linear(x_src.float(), base_w.float()) + F.linear(F.linear(x_src.float(), la), lb)).view(
            B, L, H, rank
        )
        out = _eager_sdpa_with_sink(q, k, v, rel_states, rp, s, first, valid, scaling=scaling)
        out.backward(cotangent.float())
        return out.detach(), {
            "q": q.grad,
            "k": k.grad,
            "v": v.grad,
            "lora_A": la.grad,
            "lora_B": lb.grad,
            "proj": rp.grad,
            "sink": s.grad,
        }

    out_bf16, grads_bf16 = run_triton(torch.bfloat16)
    out_ref, grads_ref = run_eager_fp32()

    out_rel = _rel_err(out_bf16, out_ref)
    grad_rels = {k: _rel_err(grads_bf16[k], grads_ref[k]) for k in grads_ref}
    worst = max(grad_rels, key=grad_rels.get)
    log(f"  bf16 H=48 D=128 out rel_err={out_rel:.3e}, worst grad {worst}={grad_rels[worst]:.3e}")
    assert out_rel < 2e-2, f"bf16 output rel_err {out_rel:.3e}"
    assert grad_rels[worst] < 3e-2, f"bf16 grad {worst} rel_err {grad_rels[worst]:.3e}"
    assert grads_bf16["lora_A"].abs().max().item() > 0 and grads_bf16["lora_B"].abs().max().item() > 0


def check_dispatch_kill_switch_and_warmup() -> None:
    """``HALO_INKLING2_TRITON_ATTN=1`` vs ``0`` match through ``inkling2_relative_flex_attention``, and warm-up compiles."""
    torch.manual_seed(31)
    B, H, KV_H, D, rank, extent, L = 1, 8, 2, 128, 16, 128, 192
    scaling = D**-0.5
    position_ids = torch.cat([torch.arange(100, device=DEV), torch.arange(L - 100, device=DEV)]).unsqueeze(0)

    warm_inkling2_relative_triton_kernels(H, KV_H, D, extent, scaling, dtype=torch.bfloat16, device=torch.device(DEV))

    q_src = torch.randn((B, H, L, D), device=DEV, dtype=torch.bfloat16) * 0.25
    k_src = torch.randn((B, KV_H, L, D), device=DEV, dtype=torch.bfloat16) * 0.25
    v_src = torch.randn((B, KV_H, L, D), device=DEV, dtype=torch.bfloat16) * 0.25
    rs_src = torch.randn((B, L, H, rank), device=DEV, dtype=torch.bfloat16) * 0.25
    rp_src = torch.randn((rank, extent), device=DEV, dtype=torch.bfloat16) * 0.25
    sink_src = torch.randn((B, H, L, 1), device=DEV, dtype=torch.bfloat16) * 0.5
    cotangent = torch.randn((B, L, H, D), device=DEV, dtype=torch.bfloat16)

    def run_dispatch(flag: str):
        q, k, v, rs, rp, s = (
            t.detach().clone().requires_grad_(True) for t in (q_src, k_src, v_src, rs_src, rp_src, sink_src)
        )
        with _env_var("HALO_INKLING2_TRITON_ATTN", flag):
            out, _ = inkling2_relative_flex_attention(
                None,
                q,
                k,
                v,
                None,
                scaling,
                sliding_window=extent,
                position_bias=FactoredRelativeLogits(rs, rp),
                sinks=s,
                position_ids=position_ids,
            )
            out.backward(cotangent)
        return out.detach(), (q.grad, k.grad, v.grad, rs.grad, rp.grad, s.grad)

    out_triton, grads_triton = run_dispatch("1")
    out_flex, grads_flex = run_dispatch("0")
    out_rel = _rel_err(out_triton, out_flex)
    worst_grad = max(_rel_err(a, b) for a, b in zip(grads_triton, grads_flex, strict=True))
    log(
        f"  triton vs flex fallback (HALO_INKLING2_TRITON_ATTN=0) out rel_err={out_rel:.3e}, max grad rel_err={worst_grad:.3e}"
    )
    assert out_rel < 2e-2, f"triton vs flex output rel_err {out_rel:.3e}"
    assert worst_grad < 3e-2, f"triton vs flex grad rel_err {worst_grad:.3e}"


def check_bias_ring_direct_parity() -> None:
    """Direct gather-free bias-ring helpers (``HALO_INKLING2_BIAS_RING_DIRECT=1``) match legacy ``tl.gather`` (=0)
    on both aligned (``extent=1024``) and unaligned (``extent=100``) packed/padded sequences, fwd and bwd."""
    for case_idx, (B, H, KV_H, D, rank, extent, docs, pad_left) in enumerate(
        (
            (2, 24, 8, 128, 16, 1024, (640, 640), 17),
            (2, 12, 4, 128, 16, 100, (73, 119), 11),
        )
    ):
        torch.manual_seed(41 + case_idx)
        L = sum(docs)
        e_ring = _ring_extent(extent)
        position_ids = torch.cat([torch.arange(n, device=DEV) for n in docs]).unsqueeze(0).expand(B, -1).contiguous()
        padding_mask = torch.ones((B, L), dtype=torch.long, device=DEV)
        padding_mask[0, :pad_left] = 0
        padding_mask[1, :] = 0
        first, valid = _triton_bounds(position_ids, padding_mask, extent, B, L)

        rs_src = torch.randn((B, L, H, rank), device=DEV, dtype=torch.bfloat16) * 0.25
        rp_src = torch.randn((rank, extent), device=DEV, dtype=torch.bfloat16) * 0.25
        ring_direct = torch.full((B * H, L, e_ring), float("nan"), device=DEV, dtype=torch.bfloat16)
        ring_gather = torch.full((B * H, L, e_ring), float("nan"), device=DEV, dtype=torch.bfloat16)
        with _env_var("HALO_INKLING2_BIAS_RING_DIRECT", "1"):
            _launch_build_bias_ring(rs_src, rp_src, ring_direct, B, H, L, extent, e_ring)
        with _env_var("HALO_INKLING2_BIAS_RING_DIRECT", "0"):
            _launch_build_bias_ring(rs_src, rp_src, ring_gather, B, H, L, extent, e_ring)

        m_idx = torch.arange(L, device=DEV)[:, None]
        d_idx = torch.arange(extent, device=DEV)[None, :]
        valid_md = (m_idx - d_idx) >= 0
        c_idx = ((m_idx - d_idx) % e_ring).clamp(min=0)
        got_vals = ring_direct[:, m_idx.expand(L, extent), c_idx]
        ref_vals = ring_gather[:, m_idx.expand(L, extent), c_idx]
        ring_diff = (got_vals[:, valid_md].float() - ref_vals[:, valid_md].float()).abs().max().item()
        assert ring_diff == 0.0, f"case {case_idx} bias_ring max_abs_diff={ring_diff:.3e}"

        q_src = torch.randn((B, H, L, D), device=DEV, dtype=torch.bfloat16) * 0.25
        k_src = torch.randn((B, KV_H, L, D), device=DEV, dtype=torch.bfloat16) * 0.25
        v_src = torch.randn((B, KV_H, L, D), device=DEV, dtype=torch.bfloat16) * 0.25
        sink_src = torch.randn((B, H, L, 1), device=DEV, dtype=torch.bfloat16) * 0.5
        cotangent = torch.randn((B, L, H, D), device=DEV, dtype=torch.bfloat16)

        outs, grads = {}, {}
        for flag in ("1", "0"):
            q, k, v, rs, rp, s = (
                t.detach().clone().requires_grad_(True) for t in (q_src, k_src, v_src, rs_src, rp_src, sink_src)
            )
            with _env_var("HALO_INKLING2_TRITON_ATTN_TMA", "1"), _env_var("HALO_INKLING2_BIAS_RING_DIRECT", flag):
                out = inkling2_relative_attention_factored(
                    q, k, v, rs, rp, s, first, valid, scaling=D**-0.5, sliding_window=extent
                )
                out.backward(cotangent)
            outs[flag] = out.detach()
            grads[flag] = {"q": q.grad, "k": k.grad, "v": v.grad, "rs": rs.grad, "rp": rp.grad, "s": s.grad}

        out_diff = _max_abs(outs["1"], outs["0"])
        grad_rels = {k: _rel_err(grads["1"][k], grads["0"][k]) for k in grads["0"]}
        worst = max(grad_rels, key=grad_rels.get)
        log(
            f"  bias_ring_direct case={case_idx} (L={L}, extent={extent}): "
            f"ring_diff={ring_diff:.1e}, out_diff={out_diff:.1e}, worst grad {worst}={grad_rels[worst]:.3e}"
        )
        assert out_diff == 0.0, f"case {case_idx} attn out max_abs={out_diff:.3e}"
        for key in ("q", "k", "v", "s"):
            assert _max_abs(grads["1"][key], grads["0"][key]) == 0.0, f"case {case_idx} grad {key} mismatch"
        assert grad_rels["rs"] < 1e-2, f"case {case_idx} d_rel_states rel_err={grad_rels['rs']:.3e}"
        assert grad_rels["rp"] < 1e-2, f"case {case_idx} d_rel_proj rel_err={grad_rels['rp']:.3e}"


@gpu_test_main(exact_world_size=1, prefix="inkling2_relative_triton", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "fp32_head_dim_128_sliding_split",
        lambda: check_fp32_head_dim_128_parity(sliding_window=128, split_dkv_heads=True),
    )
    record_check(
        checks,
        "fp32_head_dim_128_full_grouped",
        lambda: check_fp32_head_dim_128_parity(sliding_window=None, split_dkv_heads=False),
    )
    record_check(
        checks,
        "fp32_head_dim_128_packed_and_padded",
        lambda: check_fp32_head_dim_128_parity(
            sliding_window=96, split_dkv_heads=True, documents=(80, 113, 63), pad_left=19, all_masked_row=True
        ),
    )
    record_check(
        checks,
        "bf16_head_dim_128_factored_and_lora_grads",
        check_bf16_head_dim_128_factored_and_lora_grads,
    )
    record_check(
        checks,
        "dispatch_kill_switch_and_warmup",
        check_dispatch_kill_switch_and_warmup,
    )
    record_check(
        checks,
        "bias_ring_direct_parity",
        check_bias_ring_direct_parity,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
