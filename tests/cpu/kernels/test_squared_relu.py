#!/usr/bin/env python
"""The squared-ReLU kernels (``halo/kernels/squared_relu.py``) against transformers' ``relu2`` under Triton's
interpreter in a fresh process, bit for bit in fp32, and Nemotron-H's EP layer taking them on CUDA."""

from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel import config as ep_config
from halo.distributed.expert_parallel.families import nemotron_h as ep_nemotron_h
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.kernels.squared_relu import _SquaredReLU, squared_relu, squared_relu_enabled
from tests.common.parallelism import single_process_ep_config
from tests.common.repo import probe_findings
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_MARKER = "SQUARED_RELU_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from halo.kernels import squared_relu
{setup}from tests.common.squared_relu_reference import {check}
print({marker!r} + "|".join({check}()))
"""
# 64-element blocks: every size but one spans several.
_TILINGS = {"launch": "", "small_blocks": "squared_relu._BLOCK = 64\n"}


def _probe(check: str, setup: str = "") -> list[str]:
    return probe_findings(_PROBE.format(setup=setup, check=check, marker=_MARKER), _MARKER)


@pytest.mark.parametrize("tiling", _TILINGS)
def test_the_kernels_equal_relu2(tiling):
    assert _probe("bitwise_findings", _TILINGS[tiling]) == []


def test_the_comparison_catches_a_second_rounding():
    assert _probe("bitwise_control_findings") == []


def test_every_size_launches_the_binaries_a_first_launch_compiled():
    assert _probe("launch_key_findings") == []


@pytest.mark.parametrize(
    ("grouped", "activation", "eligible"), [(True, "relu2", True), (False, "relu2", False), (True, "silu", False)]
)
def test_only_the_native_activation_on_a_warmed_layout_is_eligible(grouped, activation, eligible, monkeypatch):
    monkeypatch.setattr(ep_config, "supports_grouped_mm", lambda: True)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"], overrides={"mlp_hidden_act": activation})
    ep = single_process_ep_config(use_grouped_gemm=grouped)
    apply_ep_layers(model, ep)
    layers = named_ep_layers(model)
    assert layers and all(layer._squared_relu is eligible for _, layer in layers)


class _ReportsCuda(torch.Tensor):
    """Takes the activation's CUDA branch without a GPU."""

    @property
    def is_cuda(self) -> bool:
        return True


@pytest.mark.parametrize("latched", [True, False])
def test_on_cuda_the_ep_layer_runs_the_kernel_where_its_activation_is_relu2(monkeypatch, latched):
    calls = []
    monkeypatch.setattr(ep_nemotron_h, "squared_relu", lambda tokens: calls.append("kernel") or tokens)
    layer = SimpleNamespace(_squared_relu=latched, act_fn=lambda tokens: calls.append("eager") or tokens)
    EPNemotronHMoELayer._expert_activation(layer, torch.zeros(2, 4).as_subclass(_ReportsCuda))
    EPNemotronHMoELayer._expert_activation(layer, torch.zeros(2, 4))
    assert calls == (["kernel", "eager"] if latched else ["eager", "eager"])


def test_empty_tensor_guards_and_cpu_fallback(monkeypatch):
    """Empty tensors skip Triton launches (0-token EP ranks), and CPU/kill-switch paths run eager."""
    empty_x = torch.empty((0, 16), dtype=torch.bfloat16, requires_grad=True)
    y = _SquaredReLU.apply(empty_x)
    assert y.shape == (0, 16)
    y.sum().backward()
    assert empty_x.grad.shape == (0, 16)

    x = torch.tensor([-2.0, 0.0, 3.0], requires_grad=True)
    assert torch.allclose(squared_relu(x), torch.tensor([0.0, 0.0, 9.0]))

    monkeypatch.delenv("HALO_SQUARED_RELU", raising=False)
    assert squared_relu_enabled() is True
    monkeypatch.setenv("HALO_SQUARED_RELU", "0")
    assert squared_relu_enabled() is False
    reported: list[tuple[str, str]] = []
    monkeypatch.setattr("halo.kernels.squared_relu.report_backend", lambda c, ch, **_k: reported.append((c, ch)))
    monkeypatch.setattr(_SquaredReLU, "apply", lambda *_a, **_k: pytest.fail("kill-switch bypassed"))
    assert torch.allclose(squared_relu(x.as_subclass(_ReportsCuda)), torch.tensor([0.0, 0.0, 9.0]))
    assert reported == [("squared_relu", "eager")]


def test_squared_relu_flag_is_rank_uniform(monkeypatch):
    monkeypatch.delenv("HALO_SQUARED_RELU", raising=False)
    assert rank_uniform_settings()["HALO_SQUARED_RELU"] is True
    monkeypatch.setenv("HALO_SQUARED_RELU", "0")
    assert rank_uniform_settings()["HALO_SQUARED_RELU"] is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
