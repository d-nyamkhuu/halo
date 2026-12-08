#!/usr/bin/env python
"""Unit and Triton-interpret parity tests for ``halo/kernels/nemotron_rms_norm.py`` and
``halo/kernels/moe_permute.py`` scatter permute."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.moe_permute import (
    _scatter_permute_config,
    moe_scatter_permute_enabled,
)
from halo.kernels.nemotron_rms_norm import (
    _arch_tuning,
    nemotron_norm_fusion_enabled,
)
from tests.common.repo import probe_findings

_MARKER = "NEMOTRON_NORM_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import torch.nn.functional as F
from halo.kernels.nemotron_rms_norm import (
    nemotron_rms_norm,
    residual_add_bridge,
    warm_nemotron_rms_norm_kernels,
)
from halo.kernels.gated_rms_norm import gated_rms_norm
from halo.kernels.moe_permute import _scatter_permute, build_inv_map

findings = []

def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-12)).item()

# 1. nemotron_rms_norm standalone + with residual_add_bridge across shapes/dtypes/need_w
torch.manual_seed(7)
for rows, width, dtype, need_w, use_bridge in [
    (5, 48, torch.float32, True, False),
    (17, 64, torch.bfloat16, True, True),
    (13, 80, torch.bfloat16, False, True),
    (0, 64, torch.bfloat16, True, True),
]:
    x0 = (torch.randn(1, rows, width) * 2.0).to(dtype)
    w0 = (1.0 + 0.3 * torch.randn(width)).to(dtype)
    g0 = torch.randn(1, rows, width).to(dtype)
    # Reference: eager F.rms_norm + linear mixer + residual add
    xr = x0.clone().requires_grad_(True)
    wr = w0.clone().requires_grad_(need_w)
    yr = F.rms_norm(xr, (width,), wr, 1e-5)
    outr = (xr + yr * 0.5) if use_bridge else yr
    wrt_r = (xr, wr) if need_w else (xr,)
    grad_r = torch.autograd.grad(outr, wrt_r, g0)

    xk = x0.clone().requires_grad_(True)
    wk = w0.clone().requires_grad_(need_w)
    box = [None] if use_bridge else None
    yk = nemotron_rms_norm(xk, wk, 1e-5, grad_box=box)
    outk = residual_add_bridge(yk * 0.5, xk, box) if use_bridge else yk
    wrt_k = (xk, wk) if need_w else (xk,)
    grad_k = torch.autograd.grad(outk, wrt_k, g0)

    tol = 1e-5 if dtype == torch.float32 else 2e-2
    if rows > 0:
        if rel(outk, outr) > tol:
            findings.append(f"rms out err {rel(outk, outr):.2e} ({rows},{width},{dtype},{use_bridge})")
        if rel(grad_k[0], grad_r[0]) > tol:
            findings.append(f"rms dx err {rel(grad_k[0], grad_r[0]):.2e} ({rows},{width},{dtype},{use_bridge})")
        if need_w and rel(grad_k[1], grad_r[1]) > tol:
            findings.append(f"rms dw err {rel(grad_k[1], grad_r[1]):.2e} ({rows},{width},{dtype},{use_bridge})")
    elif outk.shape != outr.shape:
        findings.append(f"rms empty shape mismatch {outk.shape} vs {outr.shape}")
    if use_bridge and box[0] is not None:
        findings.append("grad_box was not cleared after backward")

# 2. warm_nemotron_rms_norm_kernels succeeds on CPU interpret
warm_nemotron_rms_norm_kernels(48, 1e-5, torch.bfloat16, torch.bfloat16, torch.device("cpu"))

# 3. gated_rms_norm with out_dtype=bfloat16 matches .to(bfloat16) forward & backward
x_g = (torch.randn(1, 9, 64) * 2.0).float()
gate_g = torch.randn(1, 9, 96).bfloat16()
w_g = (1.0 + 0.3 * torch.randn(64)).bfloat16()
go_g = torch.randn(1, 9, 64).bfloat16()

x1, g1, w1 = x_g.clone().requires_grad_(True), gate_g.clone().requires_grad_(True), w_g.clone().requires_grad_(True)
o1 = gated_rms_norm(x1, g1[..., :64], w1, 1e-5, 16).to(torch.bfloat16)
gr1 = torch.autograd.grad(o1, (x1, g1, w1), go_g)

x2, g2, w2 = x_g.clone().requires_grad_(True), gate_g.clone().requires_grad_(True), w_g.clone().requires_grad_(True)
o2 = gated_rms_norm(x2, g2[..., :64], w2, 1e-5, 16, out_dtype=torch.bfloat16)
gr2 = torch.autograd.grad(o2, (x2, g2, w2), go_g)

if o2.dtype != torch.bfloat16 or rel(o1, o2) > 1e-2:
    findings.append(f"gated out_dtype mismatch: rel={rel(o1, o2):.2e}")
for name, a, b in zip(("dx", "dgate", "dw"), gr1, gr2, strict=True):
    if a.dtype != b.dtype or rel(a, b) > 1e-5:
        findings.append(f"gated out_dtype {name} err {rel(a, b):.2e}")

# 4. _scatter_permute matches index_select bitwise
for n_tok, top_k, hidden, fill in [(11, 6, 48, 1.0), (13, 6, 64, 0.6)]:
    slots = torch.arange(n_tok).repeat_interleave(top_k)
    n_sorted = int(slots.numel() * fill)
    tok_idx = slots[torch.randperm(slots.numel())[:n_sorted]]
    inv_map = build_inv_map(tok_idx, n_tok, top_k)
    tokens = torch.randn(n_tok, hidden, dtype=torch.bfloat16)
    got = _scatter_permute(tokens, inv_map, n_sorted)
    want = tokens.index_select(0, tok_idx)
    if not torch.equal(got, want):
        findings.append(f"scatter_permute mismatch ({n_tok},{top_k},{hidden},{fill})")

print(__MARKER__ + "|".join(findings))
"""


def test_triton_interpret_parity():
    assert probe_findings(_PROBE.replace("__MARKER__", repr(_MARKER)), _MARKER) == []


def test_kill_switches_and_portable_fallbacks(monkeypatch):
    monkeypatch.delenv("HALO_NEMOTRON_NORM_FUSION", raising=False)
    monkeypatch.delenv("HALO_MOE_SCATTER_PERMUTE", raising=False)
    assert nemotron_norm_fusion_enabled() is True
    assert moe_scatter_permute_enabled() is True

    monkeypatch.setenv("HALO_NEMOTRON_NORM_FUSION", "0")
    monkeypatch.setenv("HALO_MOE_SCATTER_PERMUTE", "0")
    assert nemotron_norm_fusion_enabled() is False
    assert moe_scatter_permute_enabled() is False

    # Portable fallback for CPU and unknown CUDA capabilities.
    assert _arch_tuning(torch.device("cpu")).bwd_ctas_per_sm == 2
    assert _scatter_permute_config(torch.device("cpu")) == (1024, 4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
