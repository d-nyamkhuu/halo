"""Correctness checks for the split grouped-GEMM autograd edge used by EP wgrad overlap."""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from halo.distributed.expert_parallel.moe_layer.compute import ep_wgrad_overlap_enabled
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.kernels.expert_gemm import expert_gemm
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.grouped_mm_split import grouped_mm_split_backward


def _cpu_grouped_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, *, offs: torch.Tensor | None = None) -> torch.Tensor:
    """Reference for the 2-D matmul and grouped [T,K] x [E,K,N] layouts."""
    if offs is None:
        return mat_a @ mat_b
    ends = offs.tolist()
    starts = [0, *ends[:-1]]
    if mat_b.ndim == 3:
        return torch.cat(
            [mat_a[start:end] @ mat_b[group] for group, (start, end) in enumerate(zip(starts, ends, strict=True))],
            dim=0,
        )
    return torch.stack(
        [mat_a[:, start:end] @ mat_b[start:end] for start, end in zip(starts, ends, strict=True)], dim=0
    )


@pytest.fixture(autouse=True)
def _patch_grouped_mm(monkeypatch):
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _cpu_grouped_mm)


def test_split_edge_feeds_parameter_hooks_and_accumulates(monkeypatch):
    x = torch.randn(5, 4, requires_grad=True)
    weight = torch.nn.Parameter(torch.randn(4, 6))
    upstream = torch.randn(5, 6)
    seen = []
    weight.register_hook(lambda grad: seen.append(grad.clone()))

    for _ in range(2):
        grouped_mm_split_backward(x, weight).backward(upstream)

    expected_weight = x.detach().T @ upstream
    assert len(seen) == 2
    torch.testing.assert_close(seen[0], expected_weight)
    torch.testing.assert_close(x.grad, 2 * (upstream @ weight.detach().T))
    torch.testing.assert_close(weight.grad, 2 * expected_weight)


def test_split_edge_supports_autograd_grad_without_populating_leaf_grads():
    x = torch.randn(5, 4, requires_grad=True)
    weight = torch.randn(4, 6, requires_grad=True)
    upstream = torch.randn(5, 6)

    grad_x, grad_weight = torch.autograd.grad(grouped_mm_split_backward(x, weight), (x, weight), upstream)

    torch.testing.assert_close(grad_x, upstream @ weight.T)
    torch.testing.assert_close(grad_weight, x.T @ upstream)
    assert x.grad is None
    assert weight.grad is None


def test_split_edge_preserves_post_accumulate_hooks():
    x = torch.randn(5, 4, requires_grad=True)
    weight = torch.nn.Parameter(torch.randn(4, 6))
    upstream = torch.randn(5, 6)
    seen = []
    weight.register_post_accumulate_grad_hook(lambda parameter: seen.append(parameter.grad.clone()))

    grouped_mm_split_backward(x, weight).backward(upstream)

    assert len(seen) == 1
    torch.testing.assert_close(seen[0], x.detach().T @ upstream)


def test_split_edge_preserves_higher_order_derivatives():
    x = torch.randn(5, 4, requires_grad=True)
    weight = torch.randn(4, 6, requires_grad=True)
    value = grouped_mm_split_backward(x, weight)
    grad_weight = torch.autograd.grad(value.square().sum(), weight, create_graph=True)[0]
    second_x, second_weight = torch.autograd.grad(grad_weight.sum(), (x, weight))

    ref_x = x.detach().clone().requires_grad_()
    ref_weight = weight.detach().clone().requires_grad_()
    ref_value = ref_x @ ref_weight
    ref_grad_weight = torch.autograd.grad(ref_value.square().sum(), ref_weight, create_graph=True)[0]
    ref_second_x, ref_second_weight = torch.autograd.grad(ref_grad_weight.sum(), (ref_x, ref_weight))
    torch.testing.assert_close(grad_weight, ref_grad_weight)
    torch.testing.assert_close(second_x, ref_second_x)
    torch.testing.assert_close(second_weight, ref_second_weight)


def test_split_edge_restricted_backward_does_not_write_unrequested_weight_grad():
    x = torch.randn(5, 4, requires_grad=True)
    weight = torch.nn.Parameter(torch.randn(4, 6))
    upstream = torch.randn(5, 6)

    torch.autograd.backward(grouped_mm_split_backward(x, weight), upstream, inputs=(x,))

    torch.testing.assert_close(x.grad, upstream @ weight.detach().T)
    assert weight.grad is None


def test_expert_gemm_restricts_overlap_to_trainable_inputs():
    x = torch.randn(5, 4, requires_grad=True)
    frozen_weight = torch.randn(4, 6)

    with torch.no_grad():
        output = expert_gemm(x, frozen_weight, overlap_weight_grad=True)
    assert not output.requires_grad

    output = expert_gemm(x, frozen_weight, overlap_weight_grad=True)
    output.sum().backward()
    assert x.grad is not None


def test_split_edge_reentrant_checkpoint_falls_back_during_recompute():
    x = torch.randn(5, 4, requires_grad=True)
    weight = torch.nn.Parameter(torch.randn(4, 6))
    reference_x = x.detach().clone().requires_grad_()
    reference_weight = torch.nn.Parameter(weight.detach().clone())

    checkpoint(lambda value: grouped_mm_split_backward(value, weight), x, use_reentrant=True).sum().backward()
    grouped_mm(reference_x, reference_weight).sum().backward()

    torch.testing.assert_close(x.grad, reference_x.grad)
    torch.testing.assert_close(weight.grad, reference_weight.grad)


def test_split_edge_grouped_layout_matches_synchronous_path():
    torch.manual_seed(0)
    x = torch.randn(6, 4, requires_grad=True)
    weight = torch.nn.Parameter(torch.randn(2, 4, 3))
    upstream = torch.randn(6, 3)
    offs = torch.tensor([2, 6], dtype=torch.int64)
    reference_x = x.detach().clone().requires_grad_()
    reference_weight = torch.nn.Parameter(weight.detach().clone())

    grouped_mm_split_backward(x, weight, offs=offs).backward(upstream)
    grouped_mm(reference_x, reference_weight, offs=offs).backward(upstream)

    torch.testing.assert_close(x.grad, reference_x.grad)
    torch.testing.assert_close(weight.grad, reference_weight.grad)


def test_ep_wgrad_overlap_kill_switch_and_rank_uniform(monkeypatch):
    monkeypatch.delenv("HALO_EP_WGRAD_OVERLAP", raising=False)
    assert ep_wgrad_overlap_enabled() is True
    assert rank_uniform_settings()["HALO_EP_WGRAD_OVERLAP"] is True

    monkeypatch.setenv("HALO_EP_WGRAD_OVERLAP", "0")
    assert ep_wgrad_overlap_enabled() is False
    assert rank_uniform_settings()["HALO_EP_WGRAD_OVERLAP"] is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
