"""Grouped GEMM backward saves only the operands whose partner requires a gradient."""

import gc
import weakref

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.grouped_mm import grouped_mm


def _reference_grouped_mm(
    mat_a: torch.Tensor, mat_b: torch.Tensor, *, offs: torch.Tensor | None = None
) -> torch.Tensor:
    assert offs is not None
    ends = offs.tolist()
    starts = [0, *ends[:-1]]
    if mat_a.ndim == 2 and mat_b.ndim == 3:
        chunks = [mat_a[s:e] @ mat_b[i] for i, (s, e) in enumerate(zip(starts, ends, strict=True))]
        return torch.cat(chunks, dim=0)
    if mat_a.ndim == 2 and mat_b.ndim == 2:
        # wgrad layout: mat_a is [K, T] and mat_b is [T, N]
        mats = [mat_a[:, s:e] @ mat_b[s:e, :] for s, e in zip(starts, ends, strict=True)]
        return torch.stack(mats, dim=0)
    raise AssertionError(f"Unexpected shapes: {mat_a.shape}, {mat_b.shape}")


@pytest.mark.parametrize(
    ("needs_a", "needs_b"),
    [(True, False), (False, True), (True, True)],
    ids=["frozen_weight", "frozen_input", "both_trainable"],
)
def test_grouped_mm_saves_only_needed_operands_and_matches_gradients(monkeypatch, needs_a, needs_b):
    monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)
    torch.manual_seed(0)
    a_data = torch.randn(6, 4)
    b_data = torch.randn(2, 4, 3)
    offs = torch.tensor([2, 6], dtype=torch.int32)
    grad_out = torch.randn(6, 3)

    a = a_data.clone().requires_grad_(needs_a)
    b = b_data.clone().requires_grad_(needs_b)
    saved_ids: list[int] = []

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        saved_ids.append(id(tensor))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = grouped_mm(a, b, offs=offs)

    assert (id(a) in saved_ids) is needs_b
    assert (id(b) in saved_ids) is needs_a

    out.backward(grad_out)

    a_ref = a_data.clone().requires_grad_(needs_a)
    b_ref = b_data.clone().requires_grad_(needs_b)
    out_ref = _reference_grouped_mm(a_ref, b_ref, offs=offs)
    out_ref.backward(grad_out)

    assert torch.equal(out.detach(), out_ref.detach())
    if needs_a:
        assert a.grad is not None and torch.allclose(a.grad, a_ref.grad, atol=1e-6, rtol=1e-6)
    else:
        assert a.grad is None
    if needs_b:
        assert b.grad is not None and torch.allclose(b.grad, b_ref.grad, atol=1e-6, rtol=1e-6)
    else:
        assert b.grad is None


def test_grouped_mm_releases_activation_storage_when_weight_is_frozen(monkeypatch):
    monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)
    torch.manual_seed(1)
    root = torch.randn(6, 4, requires_grad=True)
    frozen_w = torch.randn(2, 4, 3, requires_grad=False)
    offs = torch.tensor([3, 6], dtype=torch.int32)

    act = root * 2.0
    act_ref = weakref.ref(act)
    out = grouped_mm(act, frozen_w, offs=offs)
    del act
    gc.collect()

    assert act_ref() is None, "frozen-weight grouped_mm must not pin the input activation until backward"
    out.sum().backward()
    expected = _reference_grouped_mm(torch.ones_like(out), frozen_w.transpose(-2, -1), offs=offs) * 2.0
    assert root.grad is not None and torch.allclose(root.grad, expected, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
