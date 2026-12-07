#!/usr/bin/env python
"""Inkling 2's fused dynamic short convolution compiled on CUDA: output and every gradient against the transformers
module (the family's patched module on a packed row) on padded, plain and packed rows at Inkling-2-Mini's K/V width
in bf16 and fp32, and one compiled binary serving every row count."""

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels import dynamic_short_convolution as kernel
from halo.kernels.dynamic_short_convolution import dynamic_short_convolution
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err

HEADS, HEAD_DIM, KERNEL_SIZE, INPUTS = 8, 128, 4, 2304
DTYPE_TOLS = ((torch.float32, 1e-5), (torch.bfloat16, 2e-2))


def _module(dtype: torch.dtype) -> torch.nn.Module:
    torch.manual_seed(0)
    module = inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution(
        HEADS * HEAD_DIM, INPUTS, HEADS, KERNEL_SIZE, layer_idx=0, conv_idx=0
    ).to(device="cuda", dtype=dtype)
    with torch.no_grad():
        module.static_weight.normal_()
        module.weight_proj.weight.normal_(std=0.02)
    return module


def _run(module, hidden, dynamic_input, mask, positions, *, fused: bool):
    module.zero_grad(set_to_none=True)
    leaves = [hidden.clone().requires_grad_(), dynamic_input.clone().requires_grad_()]
    batch, length, _ = hidden.shape
    if fused:
        weights = module.weight_proj(leaves[1]).float().view(batch, length, HEADS, KERNEL_SIZE)
        limits = None if positions is None else positions[0].to(torch.int32)
        out = dynamic_short_convolution(leaves[0], module.static_weight, weights, padding_mask=mask, limits=limits)
    else:
        # The eager forward: on CPU tensors the patched module never takes the kernel.
        module.cpu()
        module.document_positions = None if positions is None else positions.cpu()
        cpu_leaves = [leaf.detach().cpu().requires_grad_() for leaf in leaves]
        out = module(*cpu_leaves, conv_mask=None if mask is None else mask.cpu())
        leaves = cpu_leaves
    out.float().pow(2).sum().backward()
    grads = [out.detach(), *(leaf.grad for leaf in leaves), module.static_weight.grad, module.weight_proj.weight.grad]
    module.cuda()
    return [grad.cuda() for grad in grads]


def test_matches_the_module(dtype, tol):
    module = _module(dtype)
    generator = torch.Generator(device="cuda").manual_seed(1)
    cases = (
        ("padded", 3, 333, True, None),
        ("plain", 2, 4099, False, None),
        ("packed", 1, 2051, False, (1000, 2, 1049)),
    )
    for name, batch, length, padded, documents in cases:
        hidden = torch.randn(batch, length, HEADS * HEAD_DIM, generator=generator, device="cuda").to(dtype)
        dynamic_input = torch.randn(batch, length, INPUTS, generator=generator, device="cuda").to(dtype)
        mask = None
        if padded:
            mask = torch.ones(batch, length, dtype=torch.long, device="cuda")
            mask[0, :17] = 0
            mask[-1, -40:] = 0
        positions = None
        if documents is not None:
            positions = torch.cat([torch.arange(n) for n in documents]).unsqueeze(0).cuda()
        expected = _run(module, hidden, dynamic_input, mask, positions, fused=False)
        got = _run(module, hidden, dynamic_input, mask, positions, fused=True)
        rels = [max_abs_rel_err(g, e) for g, e in zip(got, expected, strict=True)]
        assert all(rel < tol for rel in rels), f"{name} [{dtype}] rel out/d_hidden/d_input/d_static/d_proj={rels}"


def _compiled_binaries(jit_kernel) -> int:
    return len(jit_kernel.device_caches[torch.cuda.current_device()][0])


def test_one_compile_serves_every_row_count():
    """The micro-batch's row count and length change every step and must not select a new binary."""
    kernels = (kernel._dynamic_conv_fwd_kernel, kernel._dynamic_conv_bwd_kernel)
    channels = HEADS * HEAD_DIM

    def run(batch: int, length: int) -> None:
        hidden = torch.randn(batch, length, channels, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        static = torch.randn(KERNEL_SIZE, channels, device="cuda", requires_grad=True)
        weights = torch.randn(batch, length, HEADS, KERNEL_SIZE, device="cuda", requires_grad=True)
        dynamic_short_convolution(hidden, static, weights).float().sum().backward()

    for jit_kernel in kernels:
        jit_kernel.device_caches.clear()
    run(1, 16)
    warm = [_compiled_binaries(jit_kernel) for jit_kernel in kernels]
    for batch, length in ((1, 1), (1, 17), (2, 33), (4, 1025), (1, 8192)):
        run(batch, length)
    assert [_compiled_binaries(jit_kernel) for jit_kernel in kernels] == warm, "a row count compiled a new binary"


@gpu_test_main(exact_world_size=1, prefix="dynamic_short_convolution", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    for dtype, tol in DTYPE_TOLS:
        record_check(checks, f"matches_the_module[{dtype}]", lambda: test_matches_the_module(dtype, tol))
    record_check(checks, "one_compile_serves_every_row_count", test_one_compile_serves_every_row_count)
    return {"checks": checks}


if __name__ == "__main__":
    run()
