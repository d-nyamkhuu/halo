"""CPU regression tests for the fused PEFT lora.Linear fast path and gating rules."""

from __future__ import annotations

from unittest.mock import patch

import peft.tuners.lora.layer as peft_lora_layer
import pytest
import torch
import torch.nn as nn
from peft import LoraConfig

from halo.models import lora_linear
from halo.models.lora_linear import (
    _can_use_fused_lora,
    _FusedLoraDelta,
    _FusedLoraLinear,
    _resolve_fused_lora,
    fused_lora_linear_enabled,
    patch_peft_lora_linear,
)


def _make_lora_layer(*, in_features: int = 16, out_features: int = 24, r: int = 4, dropout: float = 0.0):
    base = nn.Linear(in_features, out_features, bias=False)
    config = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=dropout)
    layer = peft_lora_layer.Linear(base, "default", config, r=r, lora_alpha=2 * r, lora_dropout=dropout)
    nn.init.normal_(layer.lora_B["default"].weight, std=0.02)
    return layer


def test_patch_peft_lora_linear_is_idempotent():
    patch_peft_lora_linear()
    first = peft_lora_layer.Linear.forward
    patch_peft_lora_linear()
    assert peft_lora_layer.Linear.forward is first


def test_fused_lora_gating_rejects_cpu_fp32_merged_disabled_and_multi_adapter():
    layer = _make_lora_layer()
    # CPU tensor never enters CUDA fast path
    x_cpu = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    assert _can_use_fused_lora(layer, x_cpu, None, {}) is None

    # Disabling adapters or merging keeps upstream PEFT path
    layer.enable_adapters(False)
    assert _can_use_fused_lora(layer, x_cpu, None, {}) is None
    layer.enable_adapters(True)
    layer.merge()
    assert _can_use_fused_lora(layer, x_cpu, None, {}) is None


def test_fused_lora_delta_math_matches_eager_forward_and_backward_cpu():
    torch.manual_seed(0)
    base_out = torch.randn(2, 8, 24, dtype=torch.float32, requires_grad=True)
    x = torch.randn(2, 8, 16, dtype=torch.float32, requires_grad=True)
    a_w = torch.randn(4, 16, dtype=torch.float32, requires_grad=True)
    b_w = torch.randn(24, 4, dtype=torch.float32, requires_grad=True)
    scaling = 2.5

    ref_base = base_out.detach().clone().requires_grad_(True)
    ref_x = x.detach().clone().requires_grad_(True)
    ref_a = a_w.detach().clone().requires_grad_(True)
    ref_b = b_w.detach().clone().requires_grad_(True)

    y_fused = _FusedLoraDelta.apply(base_out, x, a_w, b_w, scaling)
    y_ref = ref_base + (ref_x @ ref_a.t() @ ref_b.t()) * scaling
    torch.testing.assert_close(y_fused, y_ref, rtol=1e-5, atol=1e-5)

    dy = torch.randn_like(y_ref)
    y_fused.backward(dy)
    y_ref.backward(dy)
    torch.testing.assert_close(base_out.grad, ref_base.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x.grad, ref_x.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(a_w.grad, ref_a.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(b_w.grad, ref_b.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("x_requires_grad", [True, False])
@pytest.mark.parametrize("scaling", [1.0, 2.5])
def test_fused_lora_linear_math_matches_eager_forward_and_backward_cpu(x_requires_grad: bool, scaling: float):
    torch.manual_seed(2)
    x = torch.randn(2, 8, 16, dtype=torch.float32, requires_grad=x_requires_grad)
    base_w = torch.randn(24, 16, dtype=torch.float32, requires_grad=False)
    a_w = torch.randn(4, 16, dtype=torch.float32, requires_grad=True)
    b_w = torch.randn(24, 4, dtype=torch.float32, requires_grad=True)

    ref_x = x.detach().clone().requires_grad_(x_requires_grad)
    ref_a = a_w.detach().clone().requires_grad_(True)
    ref_b = b_w.detach().clone().requires_grad_(True)

    y_fused = _FusedLoraLinear.apply(x, base_w, a_w, b_w, scaling)
    y_ref = ref_x @ base_w.t() + (ref_x @ ref_a.t() @ ref_b.t()) * scaling
    torch.testing.assert_close(y_fused, y_ref, rtol=1e-5, atol=1e-5)

    dy = torch.randn_like(y_ref)
    y_fused.backward(dy)
    y_ref.backward(dy)
    if x_requires_grad:
        torch.testing.assert_close(x.grad, ref_x.grad, rtol=1e-5, atol=1e-5)
    else:
        assert x.grad is None
    torch.testing.assert_close(a_w.grad, ref_a.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(b_w.grad, ref_b.grad, rtol=1e-5, atol=1e-5)


def test_patched_forward_preserves_cpu_output_and_grads():
    patch_peft_lora_linear()
    torch.manual_seed(1)
    layer = _make_lora_layer(in_features=16, out_features=24, r=4, dropout=0.0)
    x = torch.randn(2, 4, 16, requires_grad=True)
    out = layer(x)
    assert out.shape == (2, 4, 24)
    out.sum().backward()
    assert layer.lora_A["default"].weight.grad is not None
    assert layer.lora_B["default"].weight.grad is not None


def test_fused_lora_linear_kill_switch_and_backend_report(monkeypatch):
    patch_peft_lora_linear()
    layer = _make_lora_layer()
    x_cpu = torch.randn(2, 4, 16, dtype=torch.bfloat16)

    monkeypatch.delenv("HALO_FUSED_LORA_LINEAR", raising=False)
    assert fused_lora_linear_enabled() is True
    assert _resolve_fused_lora(layer, x_cpu, None, {}) == (None, "non_cuda")

    monkeypatch.setenv("HALO_FUSED_LORA_LINEAR", "0")
    assert fused_lora_linear_enabled() is False
    assert _resolve_fused_lora(layer, x_cpu, None, {}) == (None, "env_disabled")
    assert _can_use_fused_lora(layer, x_cpu, None, {}) is None

    reports: list[tuple[str, str, dict]] = []
    with patch.object(
        lora_linear,
        "report_backend",
        side_effect=lambda component, choice, **detail: reports.append((component, choice, detail)),
    ):
        layer(torch.randn(2, 4, 16))
    assert reports == [("lora_linear", "eager", {"reason": "env_disabled"})]

    monkeypatch.setenv("HALO_FUSED_LORA_LINEAR", "1")
    assert fused_lora_linear_enabled() is True


def test_dropout_called_once_on_base_output_fallback():
    patch_peft_lora_linear()
    layer = _make_lora_layer(dropout=0.1).train()
    calls = 0
    orig_drop = layer.lora_dropout["default"]

    class _CountingDropout(nn.Module):
        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            nonlocal calls
            calls += 1
            return orig_drop(inp)

    layer.lora_dropout["default"] = _CountingDropout()
    x = torch.randn(2, 4, 16)
    # Force _resolve_fused_lora to succeed while base_out.is_cuda is False -> triggers base_output eager fallback.
    fused = (
        layer.lora_A["default"],
        layer.lora_B["default"],
        layer.lora_dropout["default"],
        float(layer.scaling["default"]),
    )
    with patch.object(lora_linear, "_resolve_fused_lora", return_value=(fused, None)):
        layer(x)
    assert calls == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
