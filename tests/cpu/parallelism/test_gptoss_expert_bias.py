"""Segmented bias gradients and router/warmup contracts for GPT-OSS EP layers."""

import pytest
import torch
import torch.nn.functional as F
from transformers.models.gpt_oss import GptOssConfig, GptOssForCausalLM, modeling_gpt_oss

from halo.distributed.expert_parallel.families import gpt_oss as gpt_oss_mod
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels.moe_permute import MoEExpertBiasGather
from tests.common.grouped_gemm_layers import gemm_layer, routed_receive
from tests.common.models import TINY_GPTOSS_CONFIG
from tests.common.parallelism import single_process_ep_config


@pytest.mark.parametrize("counts", [[0, 0], [0, 513, 0, 3, 0]])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_bias_gather_and_segment_gradient(counts, dtype):
    counts = torch.tensor(counts, dtype=torch.int32)
    bias = torch.arange(5 * len(counts), dtype=dtype).reshape(-1, 5).requires_grad_()
    ids = torch.repeat_interleave(torch.arange(len(counts)), counts)
    ends = counts.cumsum(0, dtype=torch.int32)
    output = MoEExpertBiasGather.apply(bias, ids, ends)
    torch.testing.assert_close(output, bias[ids], atol=0, rtol=0)
    gradient = (torch.arange(len(ids) * 10).reshape(-1, 10) % 13 - 6).to(dtype)[:, 1::2]
    output.backward(gradient)
    expected = torch.zeros_like(bias, dtype=torch.float64).index_add_(0, ids, gradient.double())
    torch.testing.assert_close(bias.grad, expected.to(dtype), atol=0, rtol=0)


def _fp64_reference(num_experts: int, eids: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    out = torch.zeros((num_experts, grad.shape[-1]), dtype=torch.float64)
    if eids.numel() > 0:
        out.index_add_(0, eids, grad.double())
    return out


def test_bias_gather_without_offs_handles_unsorted_eids():
    g = torch.Generator().manual_seed(7)
    num_experts, dim, n = 8, 160, 73
    eids = torch.randint(0, num_experts, (n,), generator=g)
    eids = eids[eids != 3]  # guarantee empty expert
    bias = torch.randn(num_experts, dim, generator=g, dtype=torch.bfloat16)
    grad = torch.randn(eids.shape[0], dim, generator=g, dtype=torch.bfloat16)

    b = bias.clone().requires_grad_(True)
    out = MoEExpertBiasGather.apply(b, eids)
    assert torch.equal(out, bias.index_select(0, eids))
    (out * grad).sum().backward()

    ref = _fp64_reference(num_experts, eids, grad).to(torch.bfloat16)
    torch.testing.assert_close(b.grad, ref, atol=1e-2, rtol=2e-2)
    assert torch.equal(b.grad[3], torch.zeros(dim, dtype=torch.bfloat16))


@pytest.mark.parametrize("layout", ["ep1", "ep2", "etp2"])
@pytest.mark.parametrize("packed", [True, False], ids=["packed", "split"])
def test_gptoss_grouped_layer_bias_gradients_match_per_expert_reference(monkeypatch, layout: str, packed: bool):
    monkeypatch.setenv("HALO_GPTOSS_PACKED_GATE_UP", "1" if packed else "0")
    layer = gemm_layer("gpt_oss", layout, "defaults")
    tokens, experts, weights, counts = routed_receive(layer, rows_per_expert=3)

    # Grouped path (uses fused bias+GLU and biased weighted unpermute)
    layer.zero_grad(set_to_none=True)
    t_grouped = tokens.clone().detach().requires_grad_(True)
    w_grouped = weights.clone().detach().requires_grad_(True)
    out_grouped = layer._compute_experts(t_grouped, experts, w_grouped, torch.bfloat16, recv_counts=counts)
    out_grouped.float().sum().backward()
    grouped_bias_grads = {
        name: param.grad.clone()
        for name, param in layer.named_parameters()
        if "bias" in name and param.grad is not None
    }
    assert grouped_bias_grads, f"expected bias gradients on gpt_oss {layout}"

    # Per-expert reference path on the exact same weights/biases
    layer.zero_grad(set_to_none=True)
    t_ref = tokens.clone().detach().requires_grad_(True)
    w_ref = weights.clone().detach().requires_grad_(True)
    is_packed = hasattr(layer, "gate_up_proj")
    gate_attr, up_attr = (None, None) if is_packed else layer._deinterleaved_gate_up_attrs()
    out_ref = torch.zeros_like(t_ref, dtype=torch.bfloat16)
    for local_idx in range(layer.experts_per_rank):
        top_k_pos, token_idx = torch.where((experts == local_idx).t())
        if token_idx.numel() == 0:
            continue
        x = t_ref.index_select(0, token_idx)
        if is_packed:
            out_e = layer._expert_forward(local_idx, x)
        else:
            gate = layer._proj_with_bias(local_idx, x, gate_attr)
            up = layer._proj_with_bias(local_idx, x, up_attr)
            gated = layer._gptoss_glu(gate, up)
            out_e = layer._proj_with_bias(local_idx, gated.to(torch.bfloat16), "down_proj")
        ew = w_ref[token_idx, top_k_pos].unsqueeze(-1).to(torch.bfloat16)
        out_ref.index_add_(0, token_idx, out_e.to(torch.bfloat16) * ew)
    out_ref.float().sum().backward()

    for name, g_grad in grouped_bias_grads.items():
        ref_grad = dict(layer.named_parameters())[name].grad
        assert ref_grad is not None
        torch.testing.assert_close(g_grad, ref_grad, atol=2e-2, rtol=2e-2)


def test_gptoss_fused_router_installed_once_and_fires_backward_only_hook(monkeypatch):
    """M9/D12: fused router runs through ``Module.__call__`` via ``patch_layer_forward``, firing backward-only hooks
    without mutating ``router.__dict__``."""
    cfg_dict = {
        **TINY_GPTOSS_CONFIG,
        "num_hidden_layers": 1,
        "layer_types": ["full_attention"],
    }

    def _build_layer():
        torch.manual_seed(17)
        model = GptOssForCausalLM(GptOssConfig(**cfg_dict)).float()
        apply_ep_layers(model, single_process_ep_config(cfg_dict["num_local_experts"], use_grouped_gemm=False))
        return model.model.layers[0].mlp

    x = torch.randn(2, 6, cfg_dict["hidden_size"], generator=torch.Generator().manual_seed(19))

    # Eager baseline with a backward-only hook (no forward hooks).
    monkeypatch.setenv("HALO_FUSED_ROUTER", "0")
    eager_layer = _build_layer()
    eager_bwd: list[torch.Tensor] = []
    assert not eager_layer.router._forward_hooks and not eager_layer.router._forward_pre_hooks
    eager_layer.router.register_full_backward_hook(
        lambda _mod, grad_in, _grad_out: eager_bwd.append(grad_in[0].clone())
    )
    x_e = x.clone().requires_grad_(True)
    out_e, _ = eager_layer(x_e)
    out_e.sum().backward()

    # Fused path with only a backward hook on self.router.
    fused_calls = 0

    def _ref_fused(logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal fused_calls
        fused_calls += 1
        top_vals, indices = torch.topk(logits, top_k, dim=-1)
        return indices, F.softmax(top_vals.float(), dim=-1)

    monkeypatch.setenv("HALO_FUSED_ROUTER", "1")
    monkeypatch.setattr(gpt_oss_mod, "can_fuse_router_shape", lambda *_a, **_kw: True)
    monkeypatch.setattr(gpt_oss_mod, "fused_softmax_topk_router", _ref_fused)

    fused_layer = _build_layer()
    assert getattr(modeling_gpt_oss.GptOssTopKRouter.forward, "_halo_fused_router", False)
    assert "forward" not in fused_layer.router.__dict__
    assert not fused_layer.router._forward_hooks and not fused_layer.router._forward_pre_hooks

    fused_bwd: list[torch.Tensor] = []
    fused_layer.router.register_full_backward_hook(
        lambda _mod, grad_in, _grad_out: fused_bwd.append(grad_in[0].clone())
    )
    x_f = x.clone().requires_grad_(True)
    out_f, _ = fused_layer(x_f)
    out_f.sum().backward()

    assert fused_calls == 1
    assert "forward" not in fused_layer.router.__dict__
    assert len(fused_bwd) == 1 and len(eager_bwd) == 1
    torch.testing.assert_close(fused_bwd[0], eager_bwd[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_f.detach(), out_e.detach(), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fused_layer.router.weight.grad, eager_layer.router.weight.grad, atol=1e-5, rtol=1e-5)


def test_gptoss_packed_grouped_mm_skips_unused_fused_glu_warmup(monkeypatch):
    """Packed grouped GEMM warms ``fused_interleaved_bias_gptoss_glu`` inside ``_warm_expert_gemm`` and must not
    compile the unused ``fused_glu`` combine during ``_warm_expert_activation``."""
    monkeypatch.setenv("HALO_GPTOSS_PACKED_GATE_UP", "1")
    packed = gemm_layer("gpt_oss", "ep2", "defaults")
    assert hasattr(packed, "gate_up_proj")
    packed._gptoss_glu = lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unused fused_glu must not warm"))
    gate_up = torch.zeros((4, 2 * packed._expert_intermediate_width()), requires_grad=True)
    warmed = packed._warm_expert_activation(gate_up)
    (grad,) = torch.autograd.grad(warmed.sum(), gate_up)
    assert grad.shape == gate_up.shape

    monkeypatch.setenv("HALO_GPTOSS_PACKED_GATE_UP", "0")
    deinterleaved = gemm_layer("gpt_oss", "ep2", "defaults")
    assert not hasattr(deinterleaved, "gate_up_proj")
    calls: list[bool] = []
    deinterleaved._gptoss_glu = lambda g, u: calls.append(g.is_contiguous() and u.is_contiguous()) or g
    deinterleaved._warm_expert_activation(torch.zeros((4, 2 * deinterleaved._expert_intermediate_width())))
    assert calls == [True]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
