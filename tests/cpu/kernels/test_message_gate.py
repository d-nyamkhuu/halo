"""CPU tests for fused Inkling-2-Mini message gate kernels and fallbacks."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.message_gate import (
    _flatten_rows,
    fused_dual_rms_norm_cat,
    fused_message_gate_mix,
    fused_message_gate_mix_rms_norm,
    fused_rms_norm_cast,
)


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


def test_flatten_rows_zero_copy_on_strided_unbind_view() -> None:
    stacked = torch.randn(3, 5, 4, 16, dtype=torch.float32)
    slice_view = stacked.unbind(dim=-2)[1]
    assert not slice_view.is_contiguous()
    flat = _flatten_rows(slice_view, 16)
    assert flat.shape == (15, 16)
    assert flat.stride(-1) == 1
    assert flat.data_ptr() == slice_view.data_ptr()
    torch.testing.assert_close(flat, slice_view.reshape(15, 16))


def test_fused_rms_norm_cast_cpu_matches_eager() -> None:
    torch.manual_seed(2)
    x = torch.randn(2, 5, 32, dtype=torch.float32, requires_grad=True)
    w = torch.randn(32, dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)

    out = fused_rms_norm_cast(x, w, eps=1e-6, out_dtype=torch.bfloat16)
    xf = x_ref.float()
    ref = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6) * w_ref.float()).to(torch.bfloat16)
    torch.testing.assert_close(out, ref)

    grad = torch.randn_like(out)
    out.backward(grad)
    ref.backward(grad)
    torch.testing.assert_close(x.grad, x_ref.grad)
    torch.testing.assert_close(w.grad, w_ref.grad)


def test_fused_message_gate_mix_rms_norm_cpu_matches_eager() -> None:
    torch.manual_seed(3)
    h = torch.randn(2, 5, 32, dtype=torch.bfloat16, requires_grad=True)
    m = torch.randn(2, 5, 32, dtype=torch.float32, requires_grad=True)
    w = torch.randn(32, dtype=torch.bfloat16, requires_grad=True)
    fp = torch.randn(2, 5, 32, dtype=torch.bfloat16)
    mp = torch.randn(2, 5, 32, dtype=torch.bfloat16)
    p = torch.cat([fp, mp], dim=-1).requires_grad_(True)

    h_ref = h.detach().clone().requires_grad_(True)
    m_ref = m.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    p_ref = p.detach().clone().requires_grad_(True)

    out = fused_message_gate_mix_rms_norm(h, m, p, w, eps=1e-6, out_dtype=torch.bfloat16)
    a, b = p_ref.float().chunk(2, dim=-1)
    mixed = (1.0 - torch.tanh(a)) * h_ref.float() + torch.tanh(b) * m_ref.float()
    ref = (mixed * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + 1e-6) * w_ref.float()).to(torch.bfloat16)
    torch.testing.assert_close(out, ref)

    grad = torch.randn_like(out)
    out.backward(grad)
    ref.backward(grad)
    torch.testing.assert_close(h.grad, h_ref.grad)
    torch.testing.assert_close(m.grad, m_ref.grad)
    torch.testing.assert_close(w.grad, w_ref.grad)
    torch.testing.assert_close(p.grad, p_ref.grad)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
