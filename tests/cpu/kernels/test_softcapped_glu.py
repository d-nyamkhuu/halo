#!/usr/bin/env python
"""Inkling 2's softcapped SwiGLU on the fused GLU kernel: the eager combine is the family's activation bit for bit, the
kernel body (under Triton's interpreter in a fresh process) is its forward and analytic backward, and both Inkling 2 EP
layers latch it at their module's caps. The interpreter cannot run libdevice's ``tanh``, so the probe swaps in an
``exp`` form; ``tests/gpu/kernels/test_fused_glu.py`` runs the kernel as built."""

import pytest
import torch
import torch.nn as nn
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer, EPInkling2MoELayer
from halo.kernels.fused_glu import GluCombine, verify_glu_combine
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT
from tests.common.parallelism import single_process_ep_config
from tests.common.repo import probe_findings

# The release's caps, and a pair below 1 that saturates on every probe scale; the gate and up caps stay unequal, so
# swapping them shows.
CAPS = ((4.0, 25.0), (0.5, 0.3))
_FAMILIES = {
    "inkling2": (inkling2_modeling, "Inkling2", EPInkling2MoELayer, TINY_INKLING2_TEXT),
    "inkling2_loop": (inkling2_loop_modeling, "Inkling2Loop", EPInkling2LoopMoELayer, TINY_INKLING2_LOOP_TEXT),
}
_MARKER = "SOFTCAPPED_GLU_MISMATCHES:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import triton
import triton.language as tl
from halo.kernels import fused_glu

@triton.jit
def _exp_tanh(x):
    return 1.0 - 2.0 / (tl.exp(2.0 * x) + 1.0)

fused_glu.tanh = _exp_tanh
# CPU tensors have device.index is None; avoid querying an NVIDIA driver before launch_triton_fast
# falls back to TRITON_INTERPRET=1.
torch.cuda.current_device = lambda: 0

def reference(gate, up, gate_softcap, up_softcap):
    return torch.tanh(gate / gate_softcap) * gate_softcap * torch.sigmoid(gate) * (torch.tanh(up / up_softcap) * up_softcap)

findings = []
for (gate_softcap, up_softcap), kernel_caps in zip({caps}, {kernel_caps}):
    combine = fused_glu.GluCombine.softcapped_silu(*kernel_caps)
    generator = torch.Generator().manual_seed(0)
    # 5 rows of an odd width, two rows past a kernel block, at a scale that saturates both caps.
    base = torch.randn(5, 2 * 37, generator=generator, dtype=torch.float64) * 4 * up_softcap
    base[0, :37] = torch.linspace(-80.0, 80.0, 37, dtype=torch.float64)
    grad = torch.randn(5, 37, generator=generator, dtype=torch.float64)
    expected_in = base.clone().requires_grad_(True)
    expected = reference(*expected_in.chunk(2, dim=-1), gate_softcap, up_softcap)
    expected.backward(grad)
    for name in ("packed", "halves"):
        gate_up = base.float().requires_grad_(True)
        if name == "packed":
            out = fused_glu._FusedPackedGLU.apply(gate_up, combine)
        else:
            out = fused_glu._FusedGLU.apply(*gate_up.chunk(2, dim=-1), combine)
        out.backward(grad.float())
        for what, got, want in (("out", out, expected), ("grad", gate_up.grad, expected_in.grad)):
            error = (got.double() - want).abs().max().item()
            scale = want.abs().max().item()
            if not error <= 1e-5 * max(scale, 1.0):
                findings.append(f"{{name}} {{what}} at caps ({{gate_softcap}}, {{up_softcap}}): {{error:.2e}} of {{scale:.2e}}")
print({marker!r} + "|".join(findings))
"""


def _grid(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Every pair of values from saturated negative to saturated positive, zero and near-zero included."""
    values = torch.tensor([-200.0, -30.0, -4.0, -1.0, -1e-3, 0.0, 1e-3, 0.5, 1.0, 4.0, 30.0, 200.0], dtype=dtype)
    return values.repeat_interleave(values.numel()), values.repeat(values.numel())


def _activation(family: str, gate_softcap: float, up_softcap: float) -> nn.Module:
    modeling, prefix, _layer, tiny = _FAMILIES[family]
    config_class = getattr(modeling, f"{prefix}TextConfig")
    config = config_class(**{**tiny, "mlp_gate_softcap": gate_softcap, "mlp_up_softcap": up_softcap})
    return getattr(modeling, f"{prefix}SoftcappedSwiGLU")(config)


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize("caps", CAPS)
@pytest.mark.parametrize("family", _FAMILIES)
def test_the_eager_combine_is_the_family_activation_and_its_gradient_bit_for_bit(family, caps, dtype):
    act_fn = _activation(family, *caps)
    combine = GluCombine.softcapped_silu(*caps)
    gate, up = _grid(dtype)
    upstream_in = [t.clone().requires_grad_(True) for t in (gate, up)]
    combine_in = [t.clone().requires_grad_(True) for t in (gate, up)]
    expected, got = act_fn(*upstream_in), combine(*combine_in)
    assert got.dtype == dtype and torch.equal(got, expected)
    cotangent = torch.linspace(-1.0, 1.0, gate.numel()).to(dtype)
    expected.backward(cotangent)
    got.backward(cotangent)
    assert torch.equal(combine_in[0].grad, upstream_in[0].grad) and torch.equal(
        combine_in[1].grad, upstream_in[1].grad
    )


def test_the_kernel_body_is_the_activation_and_its_analytic_gradient():
    """Read in place and as two halves: a gate/up stride swap or the caps routed to the other half are O(1) off."""
    probe = _PROBE.format(caps=CAPS, kernel_caps=CAPS, marker=_MARKER)
    assert probe_findings(probe, _MARKER) == []


def test_the_kernel_check_fails_its_negative_control():
    """With the caps swapped, the same comparison must report every case."""
    swapped = tuple((up_softcap, gate_softcap) for gate_softcap, up_softcap in CAPS)
    findings = probe_findings(_PROBE.format(caps=CAPS, kernel_caps=swapped, marker=_MARKER), _MARKER)
    assert len(findings) == 4 * len(CAPS), findings


@pytest.mark.parametrize("family", _FAMILIES)
def test_each_inkling2_ep_layer_latches_the_softcapped_kernel_at_its_modules_caps(family):
    modeling, prefix, layer_class, tiny = _FAMILIES[family]
    config = getattr(modeling, f"{prefix}TextConfig")(**{**tiny, "mlp_gate_softcap": 0.5, "mlp_up_softcap": 0.3})
    block = getattr(modeling, f"{prefix}SparseMoeBlock")(config)
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.2)
    layer = layer_class(block, single_process_ep_config(config.n_routed_experts))
    assert layer._fused_glu_mul == GluCombine.softcapped_silu(0.5, 0.3)
    assert layer._glu_combine_name() == "softcapped_silu"


def test_stock_experts_pack_the_projection_and_keep_activation_hooks(monkeypatch):
    apply_inkling2_patches()
    config = inkling2_loop_modeling.Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    experts = inkling2_loop_modeling.Inkling2LoopExperts(config)
    calls = []
    packed = GluCombine.packed

    def trace(combine, projection):
        calls.append(projection)
        return packed(combine, projection)

    monkeypatch.setattr(GluCombine, "packed", trace)
    inputs = torch.randn(7, 2 * config.moe_intermediate_size, requires_grad=True)
    got = experts._apply_gate(inputs)
    assert len(calls) == 1 and calls[0] is inputs
    with experts.act_fn.gate_softcap.register_forward_hook(lambda *args: None):
        expected = experts._apply_gate(inputs)
    assert len(calls) == 1
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    assert torch.equal(torch.autograd.grad(got.sum(), inputs)[0], torch.autograd.grad(expected.sum(), inputs)[0])


def test_an_activation_the_kernel_does_not_compute_is_refused():
    """The sigmoid on the capped gate is the trap the kernel must not fall into, and a combine at other caps differs."""

    def sigmoid_of_capped_gate(gate, up):
        capped_gate = torch.tanh(gate / 4.0) * 4.0
        return (capped_gate * torch.sigmoid(capped_gate) * (torch.tanh(up / 25.0) * 25.0)).to(gate.dtype)

    with pytest.raises(ValueError, match="softcapped_silu GLU combine differs from function"):
        verify_glu_combine(sigmoid_of_capped_gate, GluCombine.softcapped_silu(4.0, 25.0))
    with pytest.raises(ValueError, match="differs from Inkling2SoftcappedSwiGLU"):
        verify_glu_combine(_activation("inkling2", 4.0, 25.0), GluCombine.softcapped_silu(4.0, 24.0))
    verify_glu_combine(_activation("inkling2", 4.0, 25.0), GluCombine.softcapped_silu(4.0, 25.0))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
