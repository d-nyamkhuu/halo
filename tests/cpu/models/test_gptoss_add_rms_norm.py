"""CPU tests for fused GPT-OSS residual-add + RMSNorm and decoder patching."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from transformers.models.gpt_oss import GptOssConfig, modeling_gpt_oss

from halo.kernels.residual_rms_norm import _AddRMSNorm, add_rms_norm, residual_rms_norm_enabled
from halo.models.families import gpt_oss as gpt_oss_family


def test_add_rms_norm_cpu_forward_and_backward_match_reference() -> None:
    torch.manual_seed(0)
    r = torch.randn(2, 5, 16, requires_grad=True)
    d = torch.randn(2, 5, 16, requires_grad=True)
    w = torch.randn(16, requires_grad=True)
    gy = torch.randn(2, 5, 16)
    gs = torch.randn(2, 5, 16)

    y, s = add_rms_norm(r, d, w, 1e-5)
    torch.autograd.backward((y, s), (gy, gs))

    r_ref, d_ref, w_ref = (
        r.detach().clone().requires_grad_(True),
        d.detach().clone().requires_grad_(True),
        w.detach().clone().requires_grad_(True),
    )
    s_ref = r_ref + d_ref
    y_ref = F.rms_norm(s_ref, (16,), w_ref, 1e-5)
    torch.autograd.backward((y_ref, s_ref), (gy, gs))

    torch.testing.assert_close(y, y_ref)
    torch.testing.assert_close(s, s_ref)
    torch.testing.assert_close(r.grad, r_ref.grad)
    torch.testing.assert_close(d.grad, d_ref.grad)
    torch.testing.assert_close(w.grad, w_ref.grad)


def test_gpt_oss_decoder_patch_fuses_when_warmed_and_respects_hooks() -> None:
    gpt_oss_family.patch_gpt_oss_decoder()
    assert getattr(modeling_gpt_oss.GptOssDecoderLayer.forward, "_halo_add_rms_norm", False)

    cfg = GptOssConfig(
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        num_local_experts=2,
        num_experts_per_tok=1,
        rms_norm_eps=1e-5,
    )
    norm = modeling_gpt_oss.GptOssRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.native_rms_casting_mode = "gemma"
    r = torch.randn(2, 4, cfg.hidden_size)
    d = torch.randn(2, 4, cfg.hidden_size)
    layout = (r.device, r.dtype, cfg.hidden_size, cfg.rms_norm_eps)

    # Without warmup: falls back to norm(r + d)
    with (
        patch.object(gpt_oss_family, "_warmed_norms", set()),
        patch.object(gpt_oss_family, "add_rms_norm", side_effect=AssertionError("should not fuse before warmup")),
    ):
        y, s = gpt_oss_family._add_norm(norm, r, d)
        torch.testing.assert_close(s, r + d)
        torch.testing.assert_close(y, norm(r + d))

    # With warmup: calls add_rms_norm
    calls = []

    def spy_add_rms_norm(res, delta, weight, eps):
        calls.append((res.shape, eps))
        return add_rms_norm(res, delta, weight, eps)

    with (
        patch.object(gpt_oss_family, "_warmed_norms", {layout}),
        patch.object(gpt_oss_family, "add_rms_norm", side_effect=spy_add_rms_norm),
    ):
        y, s = gpt_oss_family._add_norm(norm, r, d)
        assert len(calls) == 1
        torch.testing.assert_close(s, r + d)
        torch.testing.assert_close(y, norm(r + d))

    # Forward hook disables fusion cleanly
    handle = norm.register_forward_hook(lambda mod, inp, out: out)
    try:
        with (
            patch.object(gpt_oss_family, "_warmed_norms", {layout}),
            patch.object(gpt_oss_family, "add_rms_norm", side_effect=AssertionError("must not bypass hook")),
        ):
            y, s = gpt_oss_family._add_norm(norm, r, d)
            torch.testing.assert_close(s, r + d)
    finally:
        handle.remove()


def test_add_rms_norm_empty_tensor_and_kill_switch(monkeypatch) -> None:
    empty_r = torch.empty((0, 16), dtype=torch.bfloat16, requires_grad=True)
    empty_d = torch.empty((0, 16), dtype=torch.bfloat16, requires_grad=True)
    w = torch.ones(16, dtype=torch.bfloat16, requires_grad=True)
    y, s = _AddRMSNorm.apply(empty_r, empty_d, w, 1e-5)
    assert y.shape == (0, 16) and s.shape == (0, 16)
    (y.sum() + s.sum()).backward()
    assert empty_r.grad.shape == (0, 16)
    assert empty_d.grad.shape == (0, 16)
    assert torch.equal(w.grad, torch.zeros_like(w))

    monkeypatch.setenv("HALO_RESIDUAL_RMS_NORM", "0")
    assert residual_rms_norm_enabled() is False
    norm = modeling_gpt_oss.GptOssRMSNorm(16, eps=1e-5)
    norm.native_rms_casting_mode = "gemma"
    r = torch.randn(2, 4, 16)
    d = torch.randn(2, 4, 16)
    layout = (r.device, r.dtype, 16, 1e-5)
    with (
        patch.object(gpt_oss_family, "_warmed_norms", {layout}),
        patch.object(gpt_oss_family, "add_rms_norm", side_effect=AssertionError("kill switch must disable fusion")),
    ):
        y_off, s_off = gpt_oss_family._add_norm(norm, r, d)
        torch.testing.assert_close(s_off, r + d)
        torch.testing.assert_close(y_off, norm(r + d))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
