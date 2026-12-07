"""The norm counts the values written to each expert gradient, including its storage rounding."""

import pytest

from tests.common.repo import probe_findings


def test_normalized_expert_norm_in_interpreter():
    code = """
import os
os.environ['TRITON_INTERPRET'] = '1'
import torch
from halo.kernels.gradient_norm import normalize_expert_grad_
for dtype in (torch.float32, torch.bfloat16):
    grad = torch.linspace(-3, 5, 2051).to(dtype)
    # The interpreter truncates FP32 -> BF16. EP8 is an exact power-of-two scale.
    divisor = 8
    expected = grad.clone().div_(divisor)
    norm = normalize_expert_grad_(grad, divisor)
    torch.testing.assert_close(grad, expected, rtol=0, atol=0)
    torch.testing.assert_close(norm, expected.float().norm())
empty = torch.empty(0)
assert normalize_expert_grad_(empty, 8).item() == 0.0
print('NORM:')
"""
    assert not probe_findings(code, "NORM:")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
