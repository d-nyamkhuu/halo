"""The grouped gated RMSNorm kernel's oracle: against Nemotron-H's eager module, values and gradients, and each launch's
Triton specialization against the warm-up's. Under ``TRITON_INTERPRET=1``."""

from __future__ import annotations

from typing import NamedTuple

import torch
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHRMSNormGated

from halo.kernels import gated_rms_norm as kernels
from halo.kernels.gated_rms_norm import gated_rms_norm, warm_gated_rms_norm_kernels
from tests.common.triton_launch_keys import moved_arguments, recorded_launch_keys

_SEED = 11
_EPS = 1e-5
# Max error over max magnitude, by the compared tensor's dtype. fp32: rounding of the statistics alone. bf16: one ulp
# of the statistics can flip an element across a bf16 rounding boundary.
TOLERANCES = {torch.float32: 1e-5, torch.bfloat16: 1e-2}


class Case(NamedTuple):
    width: int
    group: int
    rows: int
    x_dtype: torch.dtype
    gate_dtype: torch.dtype


# Lightning's shape in miniature (the scan's fp32 output, a bf16 gate) and the all-bf16 one; a group short of a power of
# two; one row, and more rows than one backward program sums.
CASES = (
    Case(64, 16, 5, torch.float32, torch.bfloat16),
    Case(64, 16, 130, torch.float32, torch.bfloat16),
    Case(48, 12, 1, torch.float32, torch.float32),
    Case(64, 32, 70, torch.bfloat16, torch.bfloat16),
)
# The gate is a slice of a projection this wide, as the mixer splits it.
_GATE_ROW_STRIDE = 160


def _rel(value: torch.Tensor, reference: torch.Tensor) -> float:
    value, reference = value.float(), reference.float()
    return ((value - reference).abs().max() / reference.abs().max().clamp_min(1e-12)).item()


def _inputs(case: Case) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(_SEED + case.rows)
    x = (torch.randn(1, case.rows, case.width, generator=generator) * 3.0).to(case.x_dtype)
    projected = torch.randn(1, case.rows, _GATE_ROW_STRIDE, generator=generator).to(case.gate_dtype)
    weight = (1.0 + 0.5 * torch.randn(case.width, generator=generator)).to(torch.bfloat16)
    return x, projected, weight


def _run(norm, case: Case) -> dict[str, torch.Tensor]:
    x, projected, weight = (tensor.clone().requires_grad_(True) for tensor in _inputs(case))
    out = norm(x, projected[..., : case.width], weight, case.group)
    grad = torch.randn(out.shape, generator=torch.Generator().manual_seed(_SEED)).to(out.dtype)
    grads = torch.autograd.grad(out, (x, projected, weight), grad)
    return {"out": out.detach(), **dict(zip(("grad_x", "grad_gate", "grad_weight"), grads, strict=True))}


def _eager(x, gate, weight, group):
    module = NemotronHRMSNormGated(x.shape[-1], group_size=group, eps=_EPS)
    # The leaf itself, so its gradient reaches the caller: a Parameter would wrap a detached copy.
    del module.weight
    module.weight = weight
    return NemotronHRMSNormGated.forward(module, x, gate)


def _kernel(x, gate, weight, group):
    return gated_rms_norm(x, gate, weight, _EPS, group)


def norm_findings(norm=_kernel) -> list[str]:
    """Each output or gradient of ``norm`` off the eager module's by more than its dtype's tolerance."""
    findings = []
    for case in CASES:
        got, expected = _run(norm, case), _run(_eager, case)
        for name, reference in expected.items():
            if got[name].dtype != reference.dtype:
                findings.append(f"{case}: {name} is {got[name].dtype}, the eager module's {reference.dtype}")
            error = _rel(got[name], reference)
            if not error <= TOLERANCES[reference.dtype]:
                findings.append(f"{case}: {name} rel error {error:.2e}")
    return findings


def norm_control_findings() -> list[str]:
    """Empty when the comparison catches a norm over the whole row in place of each group."""

    def whole_row(x, gate, weight, group):
        return gated_rms_norm(x, gate, weight, _EPS, x.shape[-1])

    return [] if norm_findings(whole_row) else ["a norm over the whole row passed"]


def launch_key_findings() -> list[str]:
    """Each launch whose Triton specialization differs from the warm-up's at the same layout."""
    kernel_list = [kernels._gated_norm_fwd_kernel, kernels._gated_norm_bwd_kernel]
    case = CASES[0]
    findings = []
    with recorded_launch_keys(kernel_list) as launches:
        warm_gated_rms_norm_kernels(
            case.width, case.group, _EPS, case.x_dtype, case.gate_dtype, torch.bfloat16, _GATE_ROW_STRIDE,
            torch.device("cpu"),
        )  # fmt: skip
        warm = {name: key for name, _, key in launches}
        for rows in (1, 16, 33, 64, 130):
            launches.clear()
            _run(_kernel, case._replace(rows=rows))
            for name, names, key in launches:
                moved = moved_arguments(names, key, warm[name])
                if moved:
                    findings.append(f"{name} at {rows} rows: specialized apart from the warm-up on {', '.join(moved)}")
    return findings
