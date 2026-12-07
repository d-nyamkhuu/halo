"""CPU tests for fused Inkling-2-Mini message gate kernels and fallbacks."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.message_gate import fused_dual_rms_norm_cat, fused_message_gate_mix


def test_dual_rms_norm_cat_cpu_matches_eager() -> None:
    torch.manual_seed(0)
    h = torch.randn(2, 5, 32, dtype=torch.bfloat16, requires_grad=True)
    m = torch.randn(2, 5, 32, dtype=torch.float32, requires_grad=True)
    h_ref = h.detach().clone().requires_grad_(True)
    m_ref = m.detach().clone().requires_grad_(True)

    out = fused_dual_rms_norm_cat(h, m, eps=1e-6, out_dtype=torch.bfloat16)
    hf, mf = h_ref.float(), m_ref.float()
    ref = torch.cat(
        [
            hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + 1e-6),
            mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + 1e-6),
        ],
        dim=-1,
    ).to(torch.bfloat16)
    torch.testing.assert_close(out, ref)

    grad = torch.randn_like(out)
    out.backward(grad)
    ref.backward(grad)
    torch.testing.assert_close(h.grad, h_ref.grad)
    torch.testing.assert_close(m.grad, m_ref.grad)


@pytest.mark.parametrize("packed", [True, False])
def test_message_gate_mix_cpu_matches_eager(packed: bool) -> None:
    torch.manual_seed(1)
    h = torch.randn(2, 5, 32, dtype=torch.bfloat16, requires_grad=True)
    m = torch.randn(2, 5, 32, dtype=torch.float32, requires_grad=True)
    fp = torch.randn(2, 5, 32, dtype=torch.bfloat16, requires_grad=True)
    mp = torch.randn(2, 5, 32, dtype=torch.bfloat16, requires_grad=True)

    h_ref = h.detach().clone().requires_grad_(True)
    m_ref = m.detach().clone().requires_grad_(True)
    fp_ref = fp.detach().clone().requires_grad_(True)
    mp_ref = mp.detach().clone().requires_grad_(True)

    if packed:
        p = torch.cat([fp.detach(), mp.detach()], dim=-1).requires_grad_(True)
        out = fused_message_gate_mix(h, m, packed_gates=p)
        p_ref = torch.cat([fp_ref, mp_ref], dim=-1)
        a, b = p_ref.float().chunk(2, dim=-1)
        ref = (1.0 - torch.tanh(a)) * h_ref.float() + torch.tanh(b) * m_ref.float()
    else:
        out = fused_message_gate_mix(h, m, forget_pre=fp, message_pre=mp)
        ref = (1.0 - torch.tanh(fp_ref.float())) * h_ref.float() + torch.tanh(mp_ref.float()) * m_ref.float()

    torch.testing.assert_close(out, ref)
    grad = torch.randn_like(out)
    out.backward(grad)
    ref.backward(grad)
    torch.testing.assert_close(h.grad, h_ref.grad)
    torch.testing.assert_close(m.grad, m_ref.grad)
    if packed:
        torch.testing.assert_close(p.grad, torch.cat([fp_ref.grad, mp_ref.grad], dim=-1))
    else:
        torch.testing.assert_close(fp.grad, fp_ref.grad)
        torch.testing.assert_close(mp.grad, mp_ref.grad)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
