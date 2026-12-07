#!/usr/bin/env python
"""The squared-ReLU kernels bit for bit against transformers' ``relu2`` on CUDA, in bf16 and fp32, forward and
backward: the CPU tier's interpreter truncates casts to bf16, so only a GPU holds bf16 to every bit."""

import torch
from transformers.activations import ACT2FN

from halo.kernels.squared_relu import squared_relu
from tests.common.harness import gpu_test_main, record_check

# Lightning's expert width at ep8's routed rows, and sizes off the block.
_SHAPES = ((1, 1), (333, 1856), (49152, 1856))


def _run(activation, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    leaf = x.clone().requires_grad_(True)
    out = activation(leaf)
    grad_out = torch.randn(out.shape, device=x.device, generator=torch.Generator(device=x.device).manual_seed(1))
    (grad,) = torch.autograd.grad(out, leaf, grad_out.to(out.dtype))
    return out.detach(), grad


def test_the_kernels_equal_relu2_bit_for_bit(device: torch.device, dtype: torch.dtype) -> None:
    for shape in _SHAPES:
        generator = torch.Generator(device=device).manual_seed(shape[0])
        x = (torch.randn(shape, device=device, generator=generator) * 4.0).to(dtype)
        for name, got, expected in zip(("out", "grad"), _run(squared_relu, x), _run(ACT2FN["relu2"], x), strict=True):
            assert torch.equal(got, expected), f"{name} at {shape} {dtype} differs from relu2"


@gpu_test_main(exact_world_size=1, prefix="squared_relu")
def run(ctx):
    checks: dict[str, bool] = {}
    for dtype in (torch.bfloat16, torch.float32):
        record_check(
            checks,
            f"the_kernels_equal_relu2_bit_for_bit[{dtype}]",
            lambda dtype=dtype: test_the_kernels_equal_relu2_bit_for_bit(ctx.device, dtype),
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
