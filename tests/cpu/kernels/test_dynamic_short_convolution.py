#!/usr/bin/env python
"""Inkling 2's fused dynamic short convolution: under Triton's interpreter in a fresh process, the kernel against the
transformers module (on a packed row, the family's patched module) in its output and every gradient, on padded, plain
and packed rows of both families; the patched forward's dispatch; and the load's warm-up of every shape the model's
convolutions take. ``tests/gpu/kernels/test_dynamic_short_convolution.py`` runs the compiled kernel."""

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.models.families import inkling2 as inkling2_family
from halo.models.families.inkling2 import apply_inkling2_patches, warm_inkling2_short_convolution_kernels
from tests.common.fake_cuda import CudaLike
from tests.common.inkling2 import excite_messages
from tests.common.repo import probe_findings
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_MARKER = "DYNAMIC_SHORT_CONVOLUTION_MISMATCHES:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from halo.kernels.dynamic_short_convolution import dynamic_short_convolution
from halo.models.families.inkling2 import apply_inkling2_patches

apply_inkling2_patches()
DROP_LIMITS = {drop_limits}
CASES = [
    # name, module class, batch, length, heads, head_dim, padded, packed documents
    ("padded", inkling2_modeling.Inkling2DynamicShortConvolution, 3, 37, 3, 8, True, None),
    ("frozen", inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution, 2, 7, 2, 7, False, None),
    ("plain", inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution, 2, 70, 2, 12, False, None),
    ("packed", inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution, 1, 50, 3, 8, False, (20, 2, 28)),
]
findings = []
for name, module_class, batch, length, heads, head_dim, padded, documents in CASES:
    torch.manual_seed(0)
    channels, kernel_size, inputs = heads * head_dim, 4, 16
    module = module_class(channels, inputs, heads, kernel_size, layer_idx=0, conv_idx=0)
    module.static_weight.requires_grad_(name != "frozen")
    with torch.no_grad():
        module.static_weight.normal_()
        module.weight_proj.weight.normal_(std=0.3)
    hidden = torch.randn(batch, length, channels)
    dynamic_input = torch.randn(batch, length, inputs)
    mask = None
    if padded:
        mask = torch.ones(batch, length, dtype=torch.long)
        mask[0, :5] = 0
        mask[-1, -7:] = 0
    positions = None
    if documents is not None:
        positions = torch.cat([torch.arange(n) for n in documents]).unsqueeze(0)
    cotangent = torch.randn(batch, length, channels)
    results = []
    for fused in (False, True):
        module.zero_grad(set_to_none=True)
        leaves = [hidden.clone().requires_grad_(), dynamic_input.clone().requires_grad_()]
        module.document_positions = positions
        if fused:
            weights = module.weight_proj(leaves[1]).float().view(batch, length, heads, kernel_size)
            limits = None if positions is None or DROP_LIMITS else positions[0].to(torch.int32)
            out = dynamic_short_convolution(leaves[0], module.static_weight, weights, padding_mask=mask, limits=limits)
        else:
            out = module(leaves[0], leaves[1], conv_mask=mask)
        out.backward(cotangent)
        results.append([out.detach(), *(t.grad for t in leaves), module.static_weight.grad, module.weight_proj.weight.grad])
    labels = ("out", "d_hidden", "d_dynamic_input", "d_static", "d_weight_proj")
    for label, got, want in zip(labels, results[1], results[0]):
        if label == "d_static" and name == "frozen":
            assert got is None and want is None
            continue
        gap = ((got - want).abs().max() / want.abs().max()).item()
        if not gap <= 1e-5:
            findings.append(f"{{name}} {{label}}: {{gap:.2e}}")
print({marker!r} + "|".join(findings))
"""


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


def test_the_kernel_is_the_module_in_its_output_and_every_gradient():
    """Padded rows zero their padding tokens' inputs but keep their residual; a packed row's taps stop at each
    document's start; heads of 8 and of 12 channels, the latter off a power of two."""
    assert probe_findings(_PROBE.format(drop_limits=False, marker=_MARKER), _MARKER) == []


def test_the_kernel_check_fails_its_negative_control():
    """Without the packed row's limits the taps read across its documents: the packed case alone is off."""
    findings = probe_findings(_PROBE.format(drop_limits=True, marker=_MARKER), _MARKER)
    assert findings and all(finding.startswith("packed ") for finding in findings), findings


class _Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, hidden_states, static_weight, dynamic_weights, *, padding_mask, limits):
        self.calls.append((static_weight, tuple(dynamic_weights.shape), padding_mask, limits))
        return hidden_states


def _module():
    torch.manual_seed(0)
    return inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution(16, 8, 2, 4, layer_idx=0, conv_idx=0)


def test_a_full_sequence_forward_on_cuda_runs_the_kernel_with_the_rows_limits(monkeypatch):
    recorder = _Recorder()
    monkeypatch.setattr(inkling2_family, "dynamic_short_convolution", recorder)
    module = _module()
    hidden = torch.randn(1, 10, 16).as_subclass(CudaLike)
    dynamic_input = torch.randn(1, 10, 8).as_subclass(CudaLike)
    mask = torch.ones(1, 10, dtype=torch.long)

    module.document_positions = torch.arange(10).unsqueeze(0)
    module(hidden, dynamic_input, conv_mask=mask)
    module.document_positions = torch.cat([torch.arange(6), torch.arange(4)]).unsqueeze(0)
    module(hidden, dynamic_input)
    (static, shape, padding_mask, limits), (_, _, packed_mask, packed_limits) = recorder.calls
    assert static is module.static_weight and shape == (1, 10, 2, 4)
    assert padding_mask is mask and limits is None
    assert packed_mask is None and torch.equal(packed_limits, torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 2, 3]))
    assert packed_limits.dtype == torch.int32


def test_cpu_and_upstreams_seq_idx_keep_the_eager_forward(monkeypatch):
    recorder = _Recorder()
    monkeypatch.setattr(inkling2_family, "dynamic_short_convolution", recorder)
    module = _module()
    module(torch.randn(1, 10, 16), torch.randn(1, 10, 8))
    seq_idx = torch.zeros(1, 10, dtype=torch.int32)
    module(torch.randn(1, 10, 16).as_subclass(CudaLike), torch.randn(1, 10, 8).as_subclass(CudaLike), seq_idx=seq_idx)
    assert recorder.calls == []


@pytest.mark.parametrize("family", ["inkling2_text", "inkling2_loop_text"])
def test_the_warm_up_compiles_every_shape_the_models_convolutions_take(family, monkeypatch):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    excite_messages(model)
    warmed = []
    monkeypatch.setattr(
        inkling2_family,
        "warm_dynamic_short_convolution_kernels",
        lambda signatures, *, dtype, device: warmed.append((signatures, dtype, device)),
    )
    classes = (
        inkling2_modeling.Inkling2DynamicShortConvolution,
        inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution,
    )
    expected = {
        (module.static_weight.shape[1], module.num_heads, module.conv_kernel_size)
        for module in model.modules()
        if isinstance(module, classes)
    }
    warm_inkling2_short_convolution_kernels(model, dtype=torch.bfloat16, device=torch.device("cpu"))
    assert expected and warmed == [(expected, dt, torch.device("cpu")) for dt in (torch.bfloat16, torch.float32)]
    warm_inkling2_short_convolution_kernels(torch.nn.Linear(2, 2), dtype=torch.bfloat16)
    assert len(warmed) == 2, "a model without the convolution warms nothing"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
