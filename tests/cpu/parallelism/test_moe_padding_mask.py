"""CPU parity tests for empty-receive guards and collective backward participation in EP MoE layers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer


def _cpu_grouped_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, *, offs: torch.Tensor):
    """Small CPU oracle for the CUDA-only grouped GEMM operator used by expert compute."""
    ends = offs.tolist()
    starts = [0, *ends[:-1]]
    if mat_b.ndim == 2:
        return torch.stack(
            [mat_a[:, start:end] @ mat_b[start:end] for start, end in zip(starts, ends, strict=True)], dim=0
        )
    return torch.cat(
        [mat_a[start:end] @ mat_b[group] for group, (start, end) in enumerate(zip(starts, ends, strict=True))], dim=0
    )


class _SimulatedEPDispatcher:
    """Single-process stand-in for DeepEP dispatch/combine that honors ``-1`` discarded slots."""

    def __init__(self, expert_start: int, expert_end: int):
        self.expert_start = expert_start
        self.expert_end = expert_end
        self.dispatched_experts: list[torch.Tensor] = []
        self.dispatched_weights: list[torch.Tensor] = []
        self.combine_calls = 0

    def dispatch(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor, *, owner: nn.Module):
        self.dispatched_experts.append(topk_idx.detach().clone())
        self.dispatched_weights.append(topk_weights.detach().clone())
        local_mask = (topk_idx >= self.expert_start) & (topk_idx < self.expert_end)
        keep_rows = local_mask.any(dim=-1)
        row_indices = torch.nonzero(keep_rows, as_tuple=False).squeeze(-1)
        recv_x = x.index_select(0, row_indices)
        recv_idx = torch.where(
            local_mask.index_select(0, row_indices),
            topk_idx.index_select(0, row_indices) - self.expert_start,
            torch.full_like(topk_idx.index_select(0, row_indices), -1),
        )
        recv_w = topk_weights.index_select(0, row_indices)
        counts = tuple(int((recv_idx == e).sum().item()) for e in range(self.expert_end - self.expert_start))
        return recv_x, recv_idx, recv_w, (row_indices, x.shape[0]), counts

    def combine(self, x: torch.Tensor, topk_weights: torch.Tensor, handle: object, *, owner: nn.Module):
        self.combine_calls += 1
        row_indices, total_rows = handle
        out = x.new_zeros((total_rows, x.shape[-1]))
        if row_indices.numel() == 0:
            return out + x.sum() * 0
        return out.index_add(0, row_indices, x)


class _TinyGemma4Experts(nn.Module):
    def __init__(self, num_experts: int, hidden: int, intermediate: int):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * intermediate, hidden) * 0.1)
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden, intermediate) * 0.1)
        self.act_fn = F.gelu


class _TinyGemma4Backbone(nn.Module):
    """Minimal causal + Gemma4 EP MoE backbone exposing ``last_hidden_state`` like HF PreTrainedModel."""

    def __init__(
        self,
        *,
        vocab_size: int = 32,
        hidden: int = 16,
        intermediate: int = 12,
        num_experts: int = 4,
        top_k: int = 2,
        ep_size: int = 2,
        output_router_logits: bool = False,
        output_hidden_states: bool = False,
    ):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden,
            output_router_logits=output_router_logits,
            output_hidden_states=output_hidden_states,
            get_text_config=lambda: SimpleNamespace(hidden_size=hidden),
        )
        self.embed = nn.Embedding(vocab_size, hidden)
        self.router = nn.Linear(hidden, num_experts, bias=False)
        self.top_k = top_k

        raw_experts = _TinyGemma4Experts(num_experts, hidden, intermediate)
        # Construct EPGemma4MoELayer at ep_size=1 so DeepEP isn't imported, then attach simulated EP dispatcher.
        base_cfg = EPConfig(
            ep_size=1,
            stage_world_size=1,
            nvlink_domain_size=1,
            use_grouped_gemm=False,
            experts_fsdp_managed=False,
        )
        base_cfg.finalize_expert_assignment(num_experts)
        self.ep_experts = EPGemma4MoELayer(raw_experts, base_cfg)
        self.ep_experts.ep_size = ep_size
        self.ep_experts.experts_per_rank = num_experts
        self.ep_experts.expert_start = 0
        self.ep_experts.expert_end = num_experts
        self.sim_dispatcher = _SimulatedEPDispatcher(0, num_experts)
        if ep_size > 1:
            self.ep_experts.dispatcher = self.sim_dispatcher

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_dict: bool = True,
        **kwargs,
    ):
        h = self.embed(input_ids)
        bsz, seq, hidden = h.shape
        flat = h.reshape(bsz * seq, hidden)
        logits = self.router(flat)
        probs = F.softmax(logits, dim=-1)
        top_w, top_i = torch.topk(probs, self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        routed = self.ep_experts(flat, top_i, top_w).reshape(bsz, seq, hidden)
        out = h + routed
        return (out,)


def _clone_backbone(src: _TinyGemma4Backbone, *, ep_size: int = 2) -> _TinyGemma4Backbone:
    dst = _TinyGemma4Backbone(ep_size=ep_size)
    dst.load_state_dict(src.state_dict())
    return dst


def _ranked_backbones(
    src: _TinyGemma4Backbone,
) -> tuple[_TinyGemma4Backbone, _TinyGemma4Backbone, _TinyGemma4Backbone]:
    """Build a full-rank reference, a working peer, and an idle peer with identical expert parameters."""
    reference = _clone_backbone(src, ep_size=1)
    peer = _clone_backbone(src, ep_size=2)
    empty = _clone_backbone(src, ep_size=2)
    for model, start, end in ((reference, 0, 4), (peer, 0, 4), (empty, 4, 8)):
        model.sim_dispatcher = _SimulatedEPDispatcher(start, end)
        model.ep_experts.dispatcher = model.sim_dispatcher
        model.ep_experts.expert_start = start
        model.ep_experts.expert_end = end
        # This test exercises dispatch/compute itself; do not spend time in the CUDA warmup helper on every clone.
        model.ep_experts._expert_kernels_warmed = True
    return reference, peer, empty


def _route_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    hidden = torch.randn(6, 16)
    top_indices = torch.tensor([[0, 1], [2, 3], [1, 2], [3, 0], [0, 2], [1, 3]], dtype=torch.long)
    top_weights = torch.tensor(
        [[0.6, 0.4], [0.2, 0.8], [0.7, 0.3], [0.25, 0.75], [0.55, 0.45], [0.35, 0.65]],
        dtype=torch.float32,
    )
    cotangent = torch.randn_like(hidden)
    return hidden, top_indices, top_weights, cotangent


def _run_rank(
    model: _TinyGemma4Backbone,
    hidden: torch.Tensor,
    top_indices: torch.Tensor,
    top_weights: torch.Tensor,
    cotangent: torch.Tensor,
    *,
    grouped: bool,
    train_input: bool,
    train_weights: bool,
    train_experts: bool,
) -> dict[str, object]:
    layer = model.ep_experts
    layer._use_grouped_mm = grouped
    for parameter in layer.expert_named_params():
        parameter[1].requires_grad_(train_experts)
    layer.zero_grad(set_to_none=True)
    input_leaf = hidden.detach().clone().requires_grad_(train_input)
    weight_leaf = top_weights.detach().clone().requires_grad_(train_weights)
    output = layer(input_leaf, top_indices, weight_leaf)
    (output * cotangent).sum().backward()
    return {
        "output": output.detach(),
        "input_grad": None if input_leaf.grad is None else input_leaf.grad.detach().clone(),
        "weight_grad": None if weight_leaf.grad is None else weight_leaf.grad.detach().clone(),
        "expert_grads": {
            name: None if parameter.grad is None else parameter.grad.detach().clone()
            for name, parameter in layer.expert_named_params()
        },
    }


@pytest.mark.parametrize(
    "frozen_input_router_only",
    [False, True],
    ids=("normal_gradients", "frozen_input_router_only"),
)
def test_empty_receive_matches_full_rank_and_preserves_backward_edges(monkeypatch, frozen_input_router_only):
    """An idle EP rank still enters dispatch/combine and returns zero without manufacturing expert gradients."""
    monkeypatch.setattr(F, "grouped_mm", _cpu_grouped_mm)
    torch.manual_seed(23)
    source = _TinyGemma4Backbone(ep_size=2)
    hidden, top_indices, top_weights, cotangent = _route_inputs()
    results_by_path: dict[bool, tuple[dict[str, object], dict[str, object], dict[str, object]]] = {}

    for grouped in (False, True):
        reference, peer, empty = _ranked_backbones(source)
        train_input = not frozen_input_router_only
        train_experts = not frozen_input_router_only
        reference_result = _run_rank(
            reference,
            hidden,
            top_indices,
            top_weights,
            cotangent,
            grouped=grouped,
            train_input=train_input,
            train_weights=True,
            train_experts=train_experts,
        )
        peer_result = _run_rank(
            peer,
            hidden,
            top_indices,
            top_weights,
            cotangent,
            grouped=grouped,
            train_input=train_input,
            train_weights=True,
            train_experts=train_experts,
        )
        empty_result = _run_rank(
            empty,
            hidden,
            top_indices,
            top_weights,
            cotangent,
            grouped=grouped,
            train_input=train_input,
            train_weights=True,
            train_experts=train_experts,
        )
        results_by_path[grouped] = (reference_result, peer_result, empty_result)

        torch.testing.assert_close(peer_result["output"], reference_result["output"], rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(empty_result["output"], torch.zeros_like(empty_result["output"]))
        if train_input:
            assert peer_result["input_grad"] is not None
            assert empty_result["input_grad"] is not None
            assert reference_result["input_grad"] is not None
            torch.testing.assert_close(
                peer_result["input_grad"] + empty_result["input_grad"],
                reference_result["input_grad"],
                rtol=2e-5,
                atol=2e-6,
            )
        else:
            assert peer_result["input_grad"] is None
            assert empty_result["input_grad"] is None
            assert reference_result["input_grad"] is None
        assert peer_result["weight_grad"] is not None
        assert empty_result["weight_grad"] is not None
        assert reference_result["weight_grad"] is not None
        torch.testing.assert_close(
            peer_result["weight_grad"] + empty_result["weight_grad"],
            reference_result["weight_grad"],
            rtol=2e-5,
            atol=2e-6,
        )

        peer_expert_grads = peer_result["expert_grads"]
        empty_expert_grads = empty_result["expert_grads"]
        reference_expert_grads = reference_result["expert_grads"]
        assert isinstance(peer_expert_grads, dict)
        assert isinstance(empty_expert_grads, dict)
        assert isinstance(reference_expert_grads, dict)
        if train_experts:
            assert all(grad is not None for grad in peer_expert_grads.values())
            assert all(grad is not None for grad in reference_expert_grads.values())
            assert all(grad is None for grad in empty_expert_grads.values())
            for name, peer_grad in peer_expert_grads.items():
                torch.testing.assert_close(peer_grad, reference_expert_grads[name], rtol=2e-5, atol=2e-6)
        else:
            assert all(grad is None for grad in peer_expert_grads.values())
            assert all(grad is None for grad in empty_expert_grads.values())
            assert all(grad is None for grad in reference_expert_grads.values())

        assert len(peer.sim_dispatcher.dispatched_experts) == 1
        assert len(empty.sim_dispatcher.dispatched_experts) == 1
        assert peer.sim_dispatcher.combine_calls == 1
        assert empty.sim_dispatcher.combine_calls == 1

    loop_reference, loop_peer, loop_empty = results_by_path[False]
    grouped_reference, grouped_peer, grouped_empty = results_by_path[True]
    for loop_result, grouped_result in (
        (loop_reference, grouped_reference),
        (loop_peer, grouped_peer),
        (loop_empty, grouped_empty),
    ):
        torch.testing.assert_close(loop_result["output"], grouped_result["output"], rtol=2e-5, atol=2e-6)
        for key in ("input_grad", "weight_grad"):
            loop_grad = loop_result[key]
            grouped_grad = grouped_result[key]
            if loop_grad is None or grouped_grad is None:
                assert loop_grad is grouped_grad
            else:
                torch.testing.assert_close(loop_grad, grouped_grad, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize(
    "frozen_input_router_only",
    [False, True],
    ids=("normal_gradients", "frozen_input_router_only"),
)
def test_globally_empty_routes_keep_collective_backward_participation(monkeypatch, frozen_input_router_only):
    """When no rank owns a route, both ranks still build the zero backward graph and call combine."""
    monkeypatch.setattr(F, "grouped_mm", _cpu_grouped_mm)
    torch.manual_seed(29)
    source = _TinyGemma4Backbone(ep_size=2)
    hidden, _, _, cotangent = _route_inputs()
    no_routes = torch.full((hidden.shape[0], 2), -1, dtype=torch.long)
    no_weights = torch.zeros((hidden.shape[0], 2), dtype=torch.float32)

    for grouped in (False, True):
        _, peer, empty = _ranked_backbones(source)
        train_input = not frozen_input_router_only
        train_experts = not frozen_input_router_only
        peer_result = _run_rank(
            peer,
            hidden,
            no_routes,
            no_weights,
            cotangent,
            grouped=grouped,
            train_input=train_input,
            train_weights=True,
            train_experts=train_experts,
        )
        empty_result = _run_rank(
            empty,
            hidden,
            no_routes,
            no_weights,
            cotangent,
            grouped=grouped,
            train_input=train_input,
            train_weights=True,
            train_experts=train_experts,
        )
        torch.testing.assert_close(peer_result["output"], torch.zeros_like(peer_result["output"]))
        torch.testing.assert_close(empty_result["output"], torch.zeros_like(empty_result["output"]))
        for result in (peer_result, empty_result):
            if train_input:
                assert result["input_grad"] is not None
                torch.testing.assert_close(result["input_grad"], torch.zeros_like(hidden))
            else:
                assert result["input_grad"] is None
            assert result["weight_grad"] is not None
            torch.testing.assert_close(result["weight_grad"], torch.zeros_like(no_weights))
            assert all(grad is None for grad in result["expert_grads"].values())
        # A transport buffer can be non-empty while every local expert count is zero. The zero graph edge must
        # not read NaN/sentinel payloads merely to make an idle rank participate in backward.
        layer = peer.ep_experts
        for _, parameter in layer.expert_named_params():
            parameter.requires_grad_(train_experts)
        layer.zero_grad(set_to_none=True)
        sentinel_tokens = torch.full((2, 16), float("nan"), requires_grad=True)
        sentinel_indices = torch.full((2, 2), -1, dtype=torch.long)
        sentinel_weights = torch.ones((2, 2), requires_grad=True)
        sentinel_output = layer._compute_experts(
            sentinel_tokens,
            sentinel_indices,
            sentinel_weights,
            torch.float32,
            recv_counts=(0, 0, 0, 0),
        )
        assert torch.isfinite(sentinel_output).all()
        torch.testing.assert_close(sentinel_output, torch.zeros_like(sentinel_output))
        sentinel_output.sum().backward()
        torch.testing.assert_close(sentinel_tokens.grad, torch.zeros_like(sentinel_tokens))
        torch.testing.assert_close(sentinel_weights.grad, torch.zeros_like(sentinel_weights))
        assert all(parameter.grad is None for _, parameter in layer.expert_named_params())
        assert all((ids == -1).all() for ids in peer.sim_dispatcher.dispatched_experts)
        assert all((ids == -1).all() for ids in empty.sim_dispatcher.dispatched_experts)
        assert peer.sim_dispatcher.combine_calls == 1
        assert empty.sim_dispatcher.combine_calls == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
