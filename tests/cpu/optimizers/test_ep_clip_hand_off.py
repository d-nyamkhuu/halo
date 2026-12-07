"""The EP clip applies its coefficient once: a pending scale on AdamWBF16, or in place elsewhere, equal to
clip-then-step. A coefficient never handed over trains unclipped with no other symptom."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin, clip_coefficient

MAX_NORM = 0.5


class _EPTrainer(GradientClippingMixin):
    """On one rank with EP layers and no TP."""

    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.accelerator = SimpleNamespace(clip_grad_norm_=None)
        self.parallelism_config = SimpleNamespace(is_tp_mode=False)
        self._ep_layers = lambda: [object()]
        self._ep_config = SimpleNamespace()
        self._expert_params = []
        self._expert_divisor = 1
        self._install_ep_clip()

    def _run_deferred_grad_sweep(self, normalized_norms=None) -> None:
        if normalized_norms is None:
            return
        for param in self._expert_params:
            if param.grad is not None:
                param.grad.div_(self._expert_divisor)
                normalized_norms[id(param.grad)] = torch.linalg.vector_norm(param.grad, dtype=torch.float32)

    def _compute_global_grad_norm(self, params, expert_norms=None) -> torch.Tensor:
        return torch.linalg.vector_norm(
            torch.stack(
                [
                    expert_norms[id(p.grad)]
                    if expert_norms and id(p.grad) in expert_norms
                    else torch.linalg.vector_norm(p.grad, dtype=torch.float32)
                    for p in params
                ]
            )
        )


def _params(dtype: torch.dtype = torch.float32, seed: int = 0) -> list[nn.Parameter]:
    generator = torch.Generator().manual_seed(seed)
    params = [nn.Parameter(torch.randn(8, 4, generator=generator).to(dtype)) for _ in range(3)]
    for p in params:
        p.grad = (torch.randn(p.shape, generator=generator) * 3).to(dtype)  # Well past MAX_NORM.
    return params


def _named(params: list[nn.Parameter]) -> list[tuple[str, nn.Parameter]]:
    return [(f"p{i}", p) for i, p in enumerate(params)]


def _clip_then_step(optimizer_cls, dtype: torch.dtype = torch.float32) -> torch.optim.Optimizer:
    params = _params(dtype)
    norm = torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(p.grad, dtype=torch.float32) for p in params])
    )
    for p in params:
        p.grad.mul_(clip_coefficient(MAX_NORM, norm))
    optimizer = optimizer_cls(_named(params), lr=1e-2)
    optimizer.step()
    return optimizer


def _assert_steps_match(optimizer: torch.optim.Optimizer, reference: torch.optim.Optimizer) -> None:
    """A first Adam step is nearly scale-invariant (``m / sqrt(v)``), so the moment shows the scale applied."""
    got, want = optimizer.param_groups[0]["params"], reference.param_groups[0]["params"]
    for p, ref in zip(got, want, strict=True):
        assert torch.equal(p.detach(), ref.detach()), "the step did not apply the clip coefficient as the clip would"
        if "exp_avg" in reference.state[ref]:
            assert torch.equal(optimizer.state[p]["exp_avg"], reference.state[ref]["exp_avg"])


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16), ids=("fp32", "bf16"))
def test_adamw_bf16_takes_the_scale_and_steps_as_if_clipped_first(dtype):
    """For bf16 the in-place multiply rounds to bf16, and the deferred scale must round the same way."""
    params = _params(dtype)
    grads_before = [p.grad.clone() for p in params]
    optimizer = AdamWBF16(_named(params), lr=1e-2)
    trainer = _EPTrainer(optimizer)

    norm = trainer.accelerator.clip_grad_norm_(params, MAX_NORM)

    assert torch.equal(optimizer._grad_scale, clip_coefficient(MAX_NORM, norm).reshape(()))
    for p, before in zip(params, grads_before, strict=True):
        assert torch.equal(p.grad, before), "the deferred path must leave the gradients unscaled"
    assert optimizer._grad_scale.bfloat16().float() != optimizer._grad_scale  # Premise: rounding matters.
    optimizer.step()
    _assert_steps_match(optimizer, _clip_then_step(AdamWBF16, dtype))


@pytest.mark.parametrize("optimizer_cls", (torch.optim.AdamW, torch.optim.SGD))
def test_another_optimizer_gets_the_gradients_scaled_in_place(optimizer_cls):
    params = _params()
    grads_before = [p.grad.clone() for p in params]
    optimizer = optimizer_cls(_named(params), lr=1e-2)
    trainer = _EPTrainer(optimizer)

    norm = trainer.accelerator.clip_grad_norm_(params, MAX_NORM)

    coefficient = clip_coefficient(MAX_NORM, norm)
    for p, before in zip(params, grads_before, strict=True):
        torch.testing.assert_close(p.grad, before * coefficient, rtol=0, atol=0)
    optimizer.step()
    _assert_steps_match(optimizer, _clip_then_step(optimizer_cls))


@pytest.mark.parametrize("max_norm", [0.0, float("inf")], ids=["disabled", "infinite"])
def test_normalized_expert_grads_are_visible_to_step_hooks_when_clip_is_skipped(max_norm):
    """The divide happens before norm/optimizer hooks even when the threshold disables clipping."""
    params = _params()
    before = [p.grad.clone() for p in params]
    optimizer = torch.optim.SGD(_named(params), lr=0.0)
    trainer = _EPTrainer(optimizer)
    trainer._expert_params = params
    trainer._expert_divisor = 8
    trainer._expert_norm_dtypes = {torch.float32}  # Exercise the CUDA-eligible normalized path on CPU.
    observed = []
    optimizer.register_step_pre_hook(lambda *_: observed.extend(p.grad.clone() for p in params))

    trainer.accelerator.clip_grad_norm_(params, max_norm)
    expected = [grad / trainer._expert_divisor for grad in before]
    for param, want in zip(params, expected, strict=True):
        torch.testing.assert_close(param.grad, want, rtol=0, atol=0)

    optimizer.step()
    for got, want in zip(observed, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_a_non_l2_norm_is_refused_rather_than_ignored():
    """The clip sums squared L2 shard norms, so an L1 or inf request would come back as L2."""
    params = _params()
    trainer = _EPTrainer(torch.optim.SGD(params, lr=1e-2))

    with pytest.raises(ValueError, match="norm_type=2 only"):
        trainer.accelerator.clip_grad_norm_(params, MAX_NORM, norm_type=1)


def test_installing_the_clip_on_a_model_without_ep_layers_raises():
    """A model without EP layers there has no expert grad sync at all."""

    class _NoEPLayers(_EPTrainer):
        def __init__(self):
            self.accelerator = SimpleNamespace(clip_grad_norm_=None)
            self._ep_layers = list
            self._install_ep_clip()

    with pytest.raises(RuntimeError, match="no EP-patched layers"):
        _NoEPLayers()


def test_installing_the_clip_without_an_ep_config_raises():
    """The expert legs reduce over its groups; without it they would drop silently."""

    class _NoEPConfig(_EPTrainer):
        def __init__(self):
            self.accelerator = SimpleNamespace(clip_grad_norm_=None)
            self._ep_layers = lambda: [object()]
            self._ep_config = None
            self._install_ep_clip()

    with pytest.raises(RuntimeError, match="no EPConfig was captured"):
        _NoEPConfig()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
