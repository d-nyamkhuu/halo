#!/usr/bin/env python
"""The grouped gated RMSNorm kernel (``halo/kernels/gated_rms_norm.py``) against Nemotron-H's eager module, values and
gradients, under Triton's interpreter in a fresh process."""

import pytest
import torch
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels.gated_rms_norm import gated_rms_norm
from halo.models.families import nemotron_h
from tests.common.repo import probe_findings

_MARKER = "GATED_RMS_NORM_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from halo.kernels import gated_rms_norm
{setup}from tests.common.gated_rms_norm_reference import {check}
print({marker!r} + "|".join({check}()))
"""
# Two rows per backward program, so a weight gradient sums partials from many programs.
_TILINGS = {"launch": "", "short_programs": "gated_rms_norm._ROWS_PER_PROGRAM = 2\n"}


def _probe(check: str, setup: str = "") -> list[str]:
    return probe_findings(_PROBE.format(setup=setup, check=check, marker=_MARKER), _MARKER)


@pytest.mark.parametrize("tiling", _TILINGS)
def test_the_kernel_matches_the_eager_module(tiling):
    assert _probe("norm_findings", _TILINGS[tiling]) == []


def test_the_comparison_catches_a_norm_over_the_whole_row():
    assert _probe("norm_control_findings") == []


def test_every_row_count_launches_the_binaries_the_warm_up_compiled():
    assert _probe("launch_key_findings") == []


def test_a_gate_of_another_shape_raises():
    with pytest.raises(ValueError, match="x and gate of one shape"):
        gated_rms_norm(torch.zeros(2, 8), torch.zeros(2, 4), torch.ones(8), 1e-5, 4)


class _ReportsCuda(torch.Tensor):
    """Takes the norm's CUDA branch without a GPU."""

    @property
    def is_cuda(self) -> bool:
        return True


def test_on_cuda_the_mixers_norm_runs_the_kernel(monkeypatch):
    monkeypatch.setattr(
        nemotron_modeling.NemotronHRMSNormGated, "forward", nemotron_modeling.NemotronHRMSNormGated.forward
    )
    monkeypatch.setattr(nemotron_modeling, "mamba2_chunk_scan", nemotron_modeling.mamba2_chunk_scan)
    calls = []
    monkeypatch.setattr(nemotron_h, "gated_rms_norm", lambda *args: calls.append(args[3:]) or args[0])
    nemotron_h._patch_gated_norm()
    norm = nemotron_modeling.NemotronHRMSNormGated(8, group_size=4, eps=1e-3)
    norm(torch.zeros(1, 8).as_subclass(_ReportsCuda), torch.zeros(1, 8))
    norm(torch.zeros(1, 8), torch.zeros(1, 8))
    assert calls == [(1e-3, 4)]


def test_gated_rms_norm_reports_backend_on_cuda(monkeypatch):
    reported: list[tuple[str, str]] = []
    monkeypatch.setattr("halo.kernels.gated_rms_norm.report_backend", lambda c, ch, **_k: reported.append((c, ch)))
    monkeypatch.setattr("halo.kernels.gated_rms_norm._GatedRMSNorm.apply", lambda x, *_a: x)
    gated_rms_norm(torch.zeros(1, 8).as_subclass(_ReportsCuda), torch.zeros(1, 8), torch.ones(8), 1e-5, 4)
    gated_rms_norm(torch.zeros(1, 8), torch.zeros(1, 8), torch.ones(8), 1e-5, 4)
    assert reported == [("gated_rms_norm", "triton")]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
