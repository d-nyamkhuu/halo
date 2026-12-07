"""The squared-ReLU kernels' oracle: against transformers' ``relu2``, forward and backward, and each launch's Triton
specialization against the first's. Under ``TRITON_INTERPRET=1``, whose casts to bf16 truncate where a GPU's round to
nearest: fp32 is compared bit for bit, bf16 to one ulp, and ``tests/gpu/kernels/test_squared_relu.py`` holds bf16 bit for
bit."""

from __future__ import annotations

import torch
from transformers.activations import ACT2FN

from halo.kernels import squared_relu as kernels
from halo.kernels.squared_relu import squared_relu
from tests.common.triton_launch_keys import moved_arguments, recorded_launch_keys

_SEED = 5
# One element, one block short and a few blocks past, at the default and any narrowed block.
SIZES = ((1,), (7, 300), (3, 1856))


def _inputs(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    x = torch.randn(shape, generator=torch.Generator().manual_seed(_SEED + len(shape))) * 4.0
    flat = x.view(-1)
    # Exact zeros, where relu's gradient is zero on both sides, and saturating magnitudes.
    flat[::5] = 0.0
    flat[1::7] *= 1e3
    return x.to(dtype)


def _run(activation, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    leaf = x.clone().requires_grad_(True)
    out = activation(leaf)
    grad_out = torch.randn(out.shape, generator=torch.Generator().manual_seed(_SEED)).to(out.dtype)
    (grad,) = torch.autograd.grad(out, leaf, grad_out)
    return out.detach(), grad


def _ulps_apart(got: torch.Tensor, expected: torch.Tensor) -> int:
    """The most representable steps between two same-dtype tensors' elements."""
    bits = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[expected.dtype]
    return int((got.view(bits).int() - expected.view(bits).int()).abs().max())


def bitwise_findings(activation=squared_relu) -> list[str]:
    """Each shape and dtype where ``activation`` or its gradient differs from ``relu2``'s: in any bit in fp32, by more
    than one ulp in bf16."""
    findings = []
    for shape in SIZES:
        for dtype, allowed in ((torch.float32, 0), (torch.bfloat16, 1)):
            x = _inputs(shape, dtype)
            pairs = zip(("out", "grad"), _run(activation, x), _run(ACT2FN["relu2"], x), strict=True)
            for name, got, expected in pairs:
                if got.dtype != expected.dtype or _ulps_apart(got, expected) > allowed:
                    findings.append(f"{name} at {shape} {dtype}: differs from relu2")
    return findings


def bitwise_control_findings() -> list[str]:
    """Empty when the comparison catches a kernel whose output rounds twice, through fp16, which moves fp32 values."""

    def double_rounded(x):
        return squared_relu(x).to(torch.float16).to(x.dtype)

    return [] if bitwise_findings(double_rounded) else ["a twice-rounded squared ReLU passed"]


def launch_key_findings() -> list[str]:
    """Each launch whose Triton specialization differs from a first one at one element, as a warm-up's."""
    kernel_list = [kernels._squared_relu_fwd_kernel, kernels._squared_relu_bwd_kernel]
    findings = []
    with recorded_launch_keys(kernel_list) as launches:
        _run(squared_relu, torch.zeros(1, 2, dtype=torch.bfloat16))
        warm = {name: key for name, _, key in launches}
        for shape in SIZES:
            launches.clear()
            _run(squared_relu, _inputs(shape, torch.bfloat16))
            for name, names, key in launches:
                moved = moved_arguments(names, key, warm[name])
                if moved:
                    findings.append(
                        f"{name} at {shape}: specialized apart from the first launch on {', '.join(moved)}"
                    )
    return findings
