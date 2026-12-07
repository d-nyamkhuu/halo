"""Time-step rounding, clamp boundaries and gradients against the native mixer."""

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.mamba_inputs import mamba_time_step
from tests.common.repo import probe_findings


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
