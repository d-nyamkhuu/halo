"""Time-step rounding, clamp boundaries and gradients against the native mixer."""

import os
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.mamba_inputs import mamba_conv_scan_inputs, mamba_time_step
from tests.common.repo import probe_findings


def compare_conv_scan_inputs():
    inner, channels, heads = 16, 24, 4
    # Length > _CONV_FWD_BLOCK_T + 3 (67) so both interior fast-path and boundary blocks execute.
    for length, packed, masked in ((2, False, False), (140, False, False), (140, True, False), (140, True, True)):
        g = torch.Generator().manual_seed(17 + length + int(packed) * 3 + int(masked) * 5)
        proj0 = torch.randn(2, length, inner + channels + heads, generator=g, dtype=torch.bfloat16) * 0.2
        weight0 = torch.randn(channels, 4, generator=g, dtype=torch.bfloat16) * 0.2
        bias0 = torch.randn(channels, generator=g, dtype=torch.bfloat16) * 0.1
        dt_bias0 = torch.randn(heads, generator=g, dtype=torch.float32) * 0.1
        starts = None
        if packed:
            base = torch.arange(length, dtype=torch.int64)
            starts = torch.where(base < 70, 0, 70).unsqueeze(0).expand(2, length).contiguous()
        mask = torch.ones(2, length, dtype=torch.bool) if masked else None
        if mask is not None:
            mask[:, -3:] = False
        gy = torch.randn(2, length, channels, generator=g, dtype=torch.bfloat16)
        gs = torch.randn(2, length, heads, generator=g, dtype=torch.float32)

        outs = []
        for flag in ("0", "1"):
            with patch.dict(os.environ, {"HALO_MAMBA_FAST_KERNELS": flag}):
                proj = proj0.clone().requires_grad_(True)
                w = weight0.clone().requires_grad_(True)
                b = bias0.clone().requires_grad_(True)
                db = dt_bias0.clone().requires_grad_(True)
                _, y, steps = mamba_conv_scan_inputs(
                    proj, inner, channels, w, b, db, (0.0, float("inf")), starts, mask
                )
                grads = torch.autograd.grad((y.float() * gy.float()).sum() + (steps * gs).sum(), (proj, w, b, db))
                outs.append((y.detach(), steps.detach(), *(t.detach() for t in grads)))
        ref, got = outs
        for idx, (r, v) in enumerate(zip(ref, got, strict=True)):
            torch.testing.assert_close(
                v, r, atol=0, rtol=0, msg=f"len={length} packed={packed} masked={masked} idx={idx}"
            )


def test_fast_conv_kernels_match_base_bitwise():
    assert (
        probe_findings(
            'import os\nos.environ["TRITON_INTERPRET"] = "1"\n'
            "from tests.cpu.kernels.test_mamba_inputs import compare_conv_scan_inputs\n"
            'compare_conv_scan_inputs()\nprint("CONV:")',
            "CONV:",
        )
        == []
    )


def compare_time_steps():
    for dtype in (torch.float32, torch.bfloat16):
        data = torch.tensor([-70.0, -20.0, -4.2, 0.0, 2.0, 21.0, 64.0], dtype=dtype)
        dt = data.expand(2, 3, 7).repeat(1, 1, 2)[..., 7:].requires_grad_()
        bias = torch.zeros(7, requires_grad=True)
        for limits in ((0.0, float("inf")), (0.02, 2.0)):
            got = mamba_time_step(dt, bias, limits)
            expected = F.softplus(dt + bias.to(dtype)).clamp(*limits).float()
            # The interpreter truncates bf16 stores. CUDA rounds them to nearest.
            torch.testing.assert_close(got, expected, atol=1e-32, rtol=0.008 if dtype == torch.bfloat16 else 2e-6)
            for actual, reference in zip(
                torch.autograd.grad(got.sum(), (dt, bias)),
                torch.autograd.grad(expected.sum(), (dt, bias)),
                strict=True,
            ):
                torch.testing.assert_close(actual, reference, atol=0, rtol=0)


def test_strided_time_steps_preserve_the_projection_roundings_and_gradients():
    assert (
        probe_findings(
            'import os\nos.environ["TRITON_INTERPRET"] = "1"\n'
            "from tests.cpu.kernels.test_mamba_inputs import compare_time_steps\n"
            'compare_time_steps()\nprint("STEP:")',
            "STEP:",
        )
        == []
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
