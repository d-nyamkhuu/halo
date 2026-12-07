"""CPU unit tests for fused MoE router gating and dispatch helpers."""

from __future__ import annotations

import pytest
import torch

from halo.distributed.expert_parallel.moe_layer import shared_experts_layer as sel_mod
from halo.kernels import ep_wire_pad
from halo.kernels import fused_router as fr
from halo.kernels.fused_router import can_fuse_router, can_fuse_router_shape, fused_router_enabled


def test_fused_router_env_and_shape_guards(monkeypatch):
    monkeypatch.delenv("HALO_FUSED_ROUTER", raising=False)
    assert fused_router_enabled() is True
    assert not can_fuse_router(torch.zeros(4, 32), top_k=4)  # CPU tensor rejected

    cuda_dev = torch.device("cuda:0")
    assert can_fuse_router_shape(16, 32, 4, cuda_dev, torch.float32, n_group=1)
    assert can_fuse_router_shape(16, 128, 6, cuda_dev, torch.float32, n_group=8)
    assert can_fuse_router_shape(16, 256, 8, cuda_dev, torch.bfloat16, n_group=1)
    # Unsupported shapes fall back cleanly.
    assert not can_fuse_router_shape(16, 512, 8, cuda_dev, torch.float32, n_group=1)
    assert not can_fuse_router_shape(16, 128, 8, cuda_dev, torch.float32, n_group=3)
    assert not can_fuse_router_shape(0, 32, 4, cuda_dev, torch.float32, n_group=1)

    monkeypatch.setenv("HALO_FUSED_ROUTER", "0")
    assert fused_router_enabled() is False
    assert not can_fuse_router_shape(16, 32, 4, cuda_dev, torch.float32, n_group=1)

    monkeypatch.setenv("HALO_FUSED_ROUTER", "1")
    assert fused_router_enabled() is True
    assert can_fuse_router_shape(16, 32, 4, cuda_dev, torch.float32, n_group=1) is True


def test_warm_expert_kernels_warms_router_once(monkeypatch):
    class _FakeCudaDevice:
        type = "cuda"
        index = 0

    sel_calls = []
    monkeypatch.setattr(sel_mod, "warm_fused_router_kernels", lambda *a, **kw: sel_calls.append((a, kw)))
    sel_layer = sel_mod.EPGroupLimitedMoELayerBase.__new__(sel_mod.EPGroupLimitedMoELayerBase)
    sel_layer._expert_kernels_warmed = True
    sel_layer._router_kernels_warmed = False
    sel_layer._use_grouped_mm = False
    sel_layer.ep_size = 1
    sel_layer.num_experts = 128
    sel_layer.top_k = 6
    sel_layer.n_group = 1
    sel_layer.topk_group = 1
    sel_layer.norm_topk_prob = True
    sel_layer._native_balancing_target = lambda: (sel_layer, "bias")
    sel_layer._transient_balancing_bias = lambda _x: None
    for _ in range(2):
        sel_layer._warm_expert_kernels(torch.device("cpu"), torch.bfloat16, 2688, 6)
    assert sel_calls == []
    assert sel_layer._router_kernels_warmed is False
    for _ in range(3):
        sel_layer._warm_expert_kernels(_FakeCudaDevice(), torch.bfloat16, 2688, 6)
    assert len(sel_calls) == 1
    assert sel_layer._router_kernels_warmed is True


def test_fused_router_zero_rows_and_dtype_warmup_key(monkeypatch):
    """Zero-row inputs skip Triton launches and warmup keys include dtype."""

    def _forbid_launch(*_a, **_kw):
        raise AssertionError("Triton kernel must not launch on n_rows == 0")

    monkeypatch.setattr(fr, "_fused_sigmoid_topk_fwd_kernel", _forbid_launch)
    monkeypatch.setattr(fr, "_fused_sigmoid_topk_bwd_kernel", _forbid_launch)
    monkeypatch.setattr(fr, "_fused_softmax_topk_fwd_kernel", _forbid_launch)
    monkeypatch.setattr(fr, "_fused_softmax_topk_bwd_kernel", _forbid_launch)

    empty = torch.empty((0, 16), dtype=torch.bfloat16, requires_grad=True)
    idx_s, w_s = fr.fused_softmax_topk_router(empty, 4)
    assert idx_s.shape == (0, 4) and w_s.shape == (0, 4)
    w_s.sum().backward()
    assert empty.grad is not None and empty.grad.shape == (0, 16)

    empty2 = torch.empty((0, 16), dtype=torch.bfloat16, requires_grad=True)
    idx_g, w_g = fr.fused_sigmoid_topk_router(empty2, bias=None, top_k=4)
    assert idx_g.shape == (0, 4) and w_g.shape == (0, 4)
    w_g.sum().backward()
    assert empty2.grad is not None and empty2.grad.shape == (0, 16)

    # Verify warm_fused_router_kernels distinguishes fp32 vs bf16 in _warmed_router_keys for both kinds.
    warmed_dtypes: list[tuple[str, torch.dtype]] = []
    monkeypatch.setattr(fr, "_warmed_router_keys", set())
    monkeypatch.setenv("HALO_FUSED_ROUTER", "1")
    monkeypatch.setattr(fr, "can_fuse_router", lambda *_a, **_kw: True)

    def _fake_sigmoid(logits, *, bias, top_k, **_kw):
        warmed_dtypes.append(("sigmoid", logits.dtype))
        return torch.zeros((logits.shape[0], top_k), dtype=torch.long), logits[:, :top_k].float()

    def _fake_softmax(logits, top_k):
        warmed_dtypes.append(("softmax", logits.dtype))
        return torch.zeros((logits.shape[0], top_k), dtype=torch.long), logits[:, :top_k].float()

    monkeypatch.setattr(fr, "fused_sigmoid_topk_router", _fake_sigmoid)
    monkeypatch.setattr(fr, "fused_softmax_topk_router", _fake_softmax)
    real_zeros = torch.zeros

    class _FakeCudaDevice:
        type = "cuda"
        index = 0

    monkeypatch.setattr(
        fr.torch,
        "zeros",
        lambda shape, dtype=None, device=None, requires_grad=False: real_zeros(
            shape, dtype=dtype, requires_grad=requires_grad
        ),
    )
    fr.warm_fused_router_kernels(32, 4, _FakeCudaDevice(), kind="sigmoid", dtype=torch.float32)
    fr.warm_fused_router_kernels(32, 4, _FakeCudaDevice(), kind="sigmoid", dtype=torch.float32)
    fr.warm_fused_router_kernels(32, 4, _FakeCudaDevice(), kind="sigmoid", dtype=torch.bfloat16)
    fr.warm_fused_router_kernels(32, 4, _FakeCudaDevice(), kind="softmax", dtype=torch.float32)
    fr.warm_fused_router_kernels(32, 4, _FakeCudaDevice(), kind="softmax", dtype=torch.bfloat16)
    fr.warm_fused_router_kernels(32, 4, _FakeCudaDevice(), kind="softmax", dtype=torch.bfloat16)
    assert warmed_dtypes == [
        ("sigmoid", torch.float32),
        ("sigmoid", torch.bfloat16),
        ("softmax", torch.float32),
        ("softmax", torch.bfloat16),
    ]


def test_ep_wire_pad_gating_and_empty_rows():
    assert ep_wire_pad.fuse_wire_padding(torch.device("cuda:0"), torch.bfloat16) is True
    assert ep_wire_pad.fuse_wire_padding(torch.device("cuda:0"), torch.float32) is False
    assert ep_wire_pad.fuse_wire_padding(torch.device("cpu"), torch.bfloat16) is False
    empty = torch.empty((0, 16), dtype=torch.bfloat16)
    out = ep_wire_pad.wire_padded_rows(empty, 32)
    assert out.shape == (0, 32) and out.dtype == torch.bfloat16


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
