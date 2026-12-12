"""CPU tests for fused Inkling 2 attention norm, L2 clip, and sigmoid gate fallbacks."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.attention_norm_gate import (
    _gate_config,
    fused_l2_clip,
    fused_sigmoid_gate_mul,
    fused_unweighted_rms_norm_transpose,
)


@pytest.mark.parametrize("transpose_12", [False, True])
def test_fused_l2_clip_cpu_matches_eager(transpose_12: bool) -> None:
    torch.manual_seed(0)
    x = (torch.randn(2, 6, 4, 16) * 5.0).requires_grad_(True)
    scale = torch.randn(4, 16, requires_grad=True)
    pos = torch.arange(6).unsqueeze(0).expand(2, -1) * 3000

    x_ref = x.detach().clone().requires_grad_(True)
    sc_ref = scale.detach().clone().requires_grad_(True)

    out = fused_l2_clip(
        x, 8.0, scale=scale, position_ids=pos, log_alpha=0.1, log_n_floor=8192.0, transpose_12=transpose_12
    )
    v = x_ref * sc_ref
    norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    tau = 1.0 + 0.1 * torch.log(((pos + 1).float() / 8192.0).clamp(min=1.0))
    ref = v * (8.0 / (norm + 1e-6)).clamp(max=1.0) * tau[..., None, None]
    if transpose_12:
        ref = ref.transpose(1, 2).contiguous()
    torch.testing.assert_close(out, ref)

    grad = torch.randn_like(out)
    out.backward(grad)
    ref.backward(grad)
    torch.testing.assert_close(x.grad, x_ref.grad)
    torch.testing.assert_close(scale.grad, sc_ref.grad)


def test_fused_rms_norm_and_gate_cpu_match_eager() -> None:
    torch.manual_seed(1)
    x = torch.randn(2, 5, 4, 16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    out = fused_unweighted_rms_norm_transpose(x, eps=1e-6, transpose_12=True)
    ref = (x_ref * torch.rsqrt(x_ref.square().mean(-1, keepdim=True) + 1e-6)).transpose(1, 2).contiguous()
    torch.testing.assert_close(out, ref)

    a = torch.randn(2, 5, 32, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(2, 5, 32, dtype=torch.bfloat16, requires_grad=True)
    torch.testing.assert_close(fused_sigmoid_gate_mul(a, g), (a.float() * torch.sigmoid(g.float())).to(torch.bfloat16))


def test_gate_mul_config_by_arch_and_kill_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_cuda = torch.device("cuda", 0)
    monkeypatch.delenv("HALO_INKLING2_GATE_MUL_OPT", raising=False)
    for cap in [(9, 0), (10, 0), (10, 3), (12, 0), (8, 0)]:
        monkeypatch.setattr("halo.kernels.attention_norm_gate.device_capability", lambda _i, c=cap: c)
        assert _gate_config(fake_cuda) == (4096, 8)
    monkeypatch.setenv("HALO_INKLING2_GATE_MUL_OPT", "0")
    assert _gate_config(fake_cuda) == (1024, 4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
