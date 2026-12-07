#!/usr/bin/env python
"""A single-group EP sweep normalizes expert gradients before clipping and optimizer hooks observe the result."""

from __future__ import annotations

from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.parallelism.grad_clipping import clip_coefficient

_SWEEP_METHODS = (
    "_run_deferred_grad_sweep",
    "_classify_deferred_params",
    "_compute_global_grad_norm",
    "_bucket_grad_shards",
    "_global_norm_clip",
    "_grad_scale_deferring_optimizer",
    "_install_ep_clip",
)


class _Model(nn.Module):
    def __init__(self, dtype: torch.dtype):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.experts = nn.Parameter(torch.randn(4, 8, 16, generator=generator).to(dtype))
        self.dense = nn.Parameter(torch.randn(16, 8, generator=generator).to(dtype))


def _host(model: _Model, optimizer, divisor: int):
    """One EP group of ``divisor`` ranks, using the production sweep and clip on one CPU rank."""
    host = SimpleNamespace(
        model=model,
        optimizer=optimizer,
        accelerator=SimpleNamespace(clip_grad_norm_=None),
        parallelism_config=SimpleNamespace(is_tp_mode=False),
        _ep_layers=lambda: [object()],
        _ep_config=SimpleNamespace(
            sweep_reduces_across_replicas=False,
            runs_post_backward_sweep=True,
            expert_replica_group=None,
            stage_world_size=divisor,
            expert_tp_size=1,
            fp32_grad_reduce=False,
            dispatch_ep_group=None,
        ),
        state=SimpleNamespace(global_step=0),
        _device_mesh=None,
        _fsdp_wrapped=False,
        _pp_chain_group=None,
        _get_sharded_expert_param_ids=lambda: {id(model.experts)},
        _get_ep_param_ids=lambda: {id(model.experts)},
        _tp_sharded_plain_param_ids=lambda: set(),
        _top_level_model=lambda: model,
    )
    for name in _SWEEP_METHODS:
        setattr(host, name, MethodType(getattr(DistributedTrainerMixin, name), host))
    host._install_ep_clip()
    return host


def _grads(model: _Model, scale: float) -> None:
    generator = torch.Generator().manual_seed(1)
    for p in model.parameters():
        p.grad = (torch.randn(p.shape, generator=generator) * scale).to(p.dtype)


def _reference(model: _Model, optimizer_cls, divisor: int, max_norm: float):
    optimizer = optimizer_cls(list(model.named_parameters()), lr=1e-2)
    _grads(model, 8.0)
    model.experts.grad.div_(divisor)
    # Match the production bucket reductions: each bucket first forms a squared norm from its foreach result, then
    # the bucket squares are summed and square-rooted. Computing one vector norm over both parameters can round BF16
    # values differently even though it prints the same decimal value (notably for divisors 6 and 8).
    bucket_norm_sq = []
    for params in ((model.experts,), (model.dense,)):
        norms = torch._foreach_norm([param.grad for param in params], dtype=torch.float32)
        bucket_norm_sq.append(torch.linalg.vector_norm(torch.stack(norms)).pow(2))
    norm = torch.stack(bucket_norm_sq).sum().sqrt()
    if max_norm > 0 and max_norm < float("inf"):
        coefficient = clip_coefficient(max_norm, norm)
        for p in model.parameters():
            p.grad.mul_(coefficient)
    optimizer.step()
    return norm, model, optimizer


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32), ids=("bf16", "fp32"))
@pytest.mark.parametrize("divisor", (2, 6, 8))
def test_the_visible_sweep_matches_divide_then_clip(dtype, divisor):
    model = _Model(dtype)
    optimizer = AdamWBF16(list(model.named_parameters()), lr=1e-2)
    host = _host(model, optimizer, divisor)
    _grads(model, 8.0)
    norm = host.accelerator.clip_grad_norm_(list(model.parameters()), 1.0)

    reference_norm, reference, reference_optimizer = _reference(_Model(dtype), AdamWBF16, divisor, 1.0)
    optimizer.step()
    assert torch.equal(norm, reference_norm)
    for (name, param), ref in zip(model.named_parameters(), reference.parameters(), strict=True):
        assert torch.equal(param, ref), name
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(optimizer.state[param][key], reference_optimizer.state[ref][key]), (name, key)


@pytest.mark.parametrize("max_norm", [0.0, float("inf")], ids=("disabled", "infinite"))
def test_normalized_expert_gradient_reaches_pre_step_hook_when_clip_is_disabled(max_norm):
    model = _Model(torch.float32)
    optimizer = torch.optim.SGD(list(model.named_parameters()), lr=0.0)
    host = _host(model, optimizer, 8)
    _grads(model, 1.0)
    before = model.experts.grad.clone()
    observed = []
    optimizer.register_step_pre_hook(lambda *_: observed.append(model.experts.grad.clone()))

    host.accelerator.clip_grad_norm_(list(model.parameters()), max_norm)
    optimizer.step()

    assert torch.equal(model.experts.grad, before / 8)
    assert torch.equal(observed[0], before / 8)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
