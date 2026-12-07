#!/usr/bin/env python
"""The Mamba-2 scan kernels (``halo/kernels/mamba2_chunk_scan.py``) against the torch construction Nemotron-H runs off
CUDA, values and gradients, under Triton's interpreter in a fresh process."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from halo.kernels import mamba2_chunk_scan as scan_mod
from halo.kernels.mamba2_chunk_scan import _Layout
from halo.models.families import nemotron_h
from tests.common.repo import probe_findings

_MARKER = "MAMBA2_SCAN_FINDINGS:"
# 16-lane state blocks: a head's state spans several, so the log decay's gradient sums partials across blocks. 16-row
# score tiles: a chunk spans several, so the scan crosses tiles below the diagonal and skips those above.
_TILINGS = {
    "launch": "",
    "small_blocks": (
        "mamba2_chunk_scan._STATE_BLOCK = 16\n"
        "mamba2_chunk_scan._ROW_BLOCK = 16\n"
        "mamba2_chunk_scan._DIAG_TILE_BYTES = 1\n"
    ),
}
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from halo.kernels import mamba2_chunk_scan
{setup}from tests.common.mamba2_scan_reference import {check}
print({marker!r} + "|".join({check}()))
"""


def _probe(check: str, setup: str = "") -> list[str]:
    return probe_findings(_PROBE.format(setup=setup, check=check, marker=_MARKER), _MARKER)


@pytest.mark.parametrize("tiling", _TILINGS)
def test_the_state_recurrence_matches_the_decay_matrix(tiling):
    assert _probe("state_passing_findings", _TILINGS[tiling]) == []


@pytest.mark.parametrize("tiling", _TILINGS)
def test_the_scan_matches_the_torch_construction(tiling):
    assert _probe("scan_findings", _TILINGS[tiling]) == []


@pytest.mark.parametrize("tiling", _TILINGS)
def test_a_packed_scan_matches_each_documents_own_scan(tiling):
    assert _probe("packed_scan_findings", _TILINGS[tiling]) == []


def test_the_packed_comparison_catches_state_crossing_documents():
    assert _probe("packed_scan_control_findings") == []


def test_the_scan_comparison_catches_drifted_decay_rates():
    assert _probe("scan_control_findings") == []


def test_every_length_launches_the_binaries_the_warm_up_compiled():
    assert _probe("launch_key_findings") == []


def test_the_launch_key_check_fails_its_negative_control():
    """The length specialized: 1 and the multiples of 16 class apart from the warm-up's."""
    kernel = "mamba2_chunk_scan._chunk_scan_fwd_kernel"
    rebuild = f"import triton\n{kernel} = triton.jit({kernel}.fn)\n"
    findings = _probe("launch_key_findings", rebuild)
    assert findings and all(finding.startswith("_chunk_scan_fwd_kernel") for finding in findings), findings
    assert any("seqlen" in finding for finding in findings), findings


class _ReportsCuda(torch.Tensor):
    """Takes the scan's CUDA branch without a GPU."""

    @property
    def is_cuda(self) -> bool:
        return True


def test_on_cuda_the_scan_runs_the_kernels(monkeypatch):
    calls = []
    for name in ("mamba2_chunk_scan", "_chunk_scan_by_einsum"):
        monkeypatch.setattr(nemotron_h, name, lambda *args, _name=name: calls.append(_name))
    x, dt, b = torch.zeros(1, 2, 1, 1), torch.zeros(1, 2, 1), torch.zeros(1, 2, 1, 1)
    arguments = {"A": torch.zeros(1), "chunk_size": 2, "D": torch.zeros(1), "dt_bias": torch.zeros(1)}
    arguments |= {"initial_states": None, "dt_softplus": True, "dt_limit": (0.0, float("inf"))}
    nemotron_h._grouped_chunk_scan(x.as_subclass(_ReportsCuda), dt, B=b, C=b, **arguments)
    nemotron_h._grouped_chunk_scan(x, dt, B=b, C=b, **arguments)
    assert calls == ["mamba2_chunk_scan", "_chunk_scan_by_einsum"]


def _document_scan_arguments(x, seq_idx, **overrides):
    dt, b = torch.zeros(x.shape[:3]), torch.zeros(*x.shape[:2], 1, 1)
    arguments = {"hidden_states": x, "dt": dt, "A": torch.zeros(1), "B": b, "C": b, "chunk_size": 2}
    arguments |= {"D": torch.zeros(1), "dt_bias": torch.zeros(1), "initial_states": None, "dt_softplus": True}
    return arguments | {"dt_limit": (0.0, float("inf")), "return_final_states": False, "seq_idx": seq_idx} | overrides


def test_on_cuda_a_packed_training_row_reaches_the_kernels_with_no_host_read(monkeypatch):
    calls = []
    monkeypatch.setattr(nemotron_h, "mamba2_chunk_scan", lambda *args: calls.append(args[-1]) or (args[0], None))

    def host_read(seq_idx):
        raise AssertionError("a CUDA training row read its document boundaries on the host")

    monkeypatch.setattr(nemotron_h, "_row_layout", host_read)
    seq_idx = torch.tensor([[0, 0, 1, 1, 1]])
    nemotron_h._document_chunk_scan(
        **_document_scan_arguments(torch.zeros(1, 5, 1, 1).as_subclass(_ReportsCuda), seq_idx)
    )
    assert len(calls) == 1 and calls[0].tolist() == [[0, 0, 2, 2, 2]]
    assert calls[0] is nemotron_h._row_starts(seq_idx.detach())


def test_a_short_seq_idx_cannot_extend_the_last_document_over_unmarked_tokens():
    seq_idx = torch.tensor([[0, 1]])
    x = torch.zeros(1, 5, 1, 1).as_subclass(_ReportsCuda)
    with pytest.raises(ValueError, match="batch and sequence dimensions"):
        nemotron_h._document_chunk_scan(**_document_scan_arguments(x, seq_idx))


def test_off_cuda_a_packed_row_splits_by_document(monkeypatch):
    calls = []
    monkeypatch.setattr(nemotron_h, "_scan_documents", lambda *args, **kwargs: calls.append(args[0]))
    seq_idx = torch.tensor([[0, 0, 1, 1, 1]])
    nemotron_h._document_chunk_scan(**_document_scan_arguments(torch.zeros(1, 5, 1, 1), seq_idx))
    assert [layout.lengths_per_row for layout in calls] == [((2, 3),)]


def test_on_cuda_a_packed_row_with_a_cache_state_is_refused():
    seq_idx = torch.tensor([[0, 0, 1, 1, 1]])
    x = torch.zeros(1, 5, 1, 1).as_subclass(_ReportsCuda)
    with pytest.raises(ValueError, match="no one state"):
        nemotron_h._document_chunk_scan(**_document_scan_arguments(x, seq_idx, return_final_states=True))


def test_mamba_diag_tile_mb_override_scales_tile_chunks(monkeypatch):
    x = torch.empty((1, 4096, 128, 64), dtype=torch.bfloat16)
    b = torch.empty((1, 4096, 8, 128), dtype=torch.bfloat16)
    monkeypatch.delenv("HALO_MAMBA_DIAG_TILE_MB", raising=False)
    assert _Layout(x, b, b, 128).tile_chunks == 4
    monkeypatch.setenv("HALO_MAMBA_DIAG_TILE_MB", "256")
    assert _Layout(x, b, b, 128).tile_chunks == 32
    monkeypatch.delenv("HALO_MAMBA_DIAG_TILE_MB", raising=False)
    monkeypatch.delenv("HALO_MAMBA_DIAG_ADAPTIVE", raising=False)
    cases = (
        # major, minor, mem_gib, l2_mib, expected_chunks
        (10, 3, 288, 126, 32),  # B300: 256 MiB cap
        (10, 0, 180, 126, 32),  # B200: 256 MiB cap
        (10, 0, 64, 64, 16),  # smaller SM100: total_memory // 512 = 128 MiB
        (9, 0, 141, 60, 4),  # H200: Hopper keeps 32 MiB L2 cap
        (9, 0, 80, 50, 4),  # H100: 32 MiB (48 MiB <= 50 MiB L2)
        (12, 0, 96, 128, 4),  # RTX PRO 6000: 32 MiB
        (12, 1, 128, 24, 2),  # SM121 GB10: 24 MiB L2 -> 16 MiB (2 chunks), not 256 MiB
    )
    for major, minor, mem_gib, l2_mib, expected_chunks in cases:
        scan_mod._adaptive_diag_tile_bytes.cache_clear()
        props = SimpleNamespace(
            major=major, minor=minor, total_memory=mem_gib * 1024**3, L2_cache_size=l2_mib * 1024**2
        )
        with (
            patch.object(torch.cuda, "get_device_properties", return_value=props),
            patch.object(_ReportsCuda, "device", new=SimpleNamespace(index=0)),
        ):
            assert _Layout(x.as_subclass(_ReportsCuda), b, b, 128).tile_chunks == expected_chunks
    # Kill-switch disables adaptive 256 MiB tiling even on B300.
    monkeypatch.setenv("HALO_MAMBA_DIAG_ADAPTIVE", "0")
    scan_mod._adaptive_diag_tile_bytes.cache_clear()
    props = SimpleNamespace(major=10, minor=3, total_memory=288 * 1024**3, L2_cache_size=126 * 1024**2)
    with (
        patch.object(torch.cuda, "get_device_properties", return_value=props),
        patch.object(_ReportsCuda, "device", new=SimpleNamespace(index=0)),
    ):
        assert _Layout(x.as_subclass(_ReportsCuda), b, b, 128).tile_chunks == 4
    scan_mod._adaptive_diag_tile_bytes.cache_clear()


def test_fast_host_kill_switch_matches_the_torch_construction():
    assert _probe("scan_findings", 'os.environ["HALO_MAMBA_FAST_HOST"] = "0"\n') == []


def test_chunk_document_starts_memoizes_repeated_calls():
    device = torch.device("cpu")
    a = scan_mod._chunk_document_starts(None, 2, 4, 8, device, use_cache=True)
    b = scan_mod._chunk_document_starts(None, 2, 4, 8, device, use_cache=True)
    assert a is b
    starts = torch.tensor([[0, 0, 2, 2, 2, 5, 5, 5]], dtype=torch.int64)
    c1 = scan_mod._chunk_document_starts(starts, 1, 1, 8, device, use_cache=True)
    c2 = scan_mod._chunk_document_starts(starts, 1, 1, 8, device, use_cache=True)
    assert c1 is c2
    starts[0, 5] = 4
    c3 = scan_mod._chunk_document_starts(starts, 1, 1, 8, device, use_cache=True)
    assert c3 is not c1 and c3[0, 0, 5].item() == 4


def test_direct_launch_cache_and_hook_detection():
    assert not scan_mod._hook_active(None)
    assert not scan_mod._hook_active(SimpleNamespace(calls=[]))
    assert scan_mod._hook_active(SimpleNamespace(calls=[object()]))
    assert scan_mod._hook_active(object())

    c_calls, py_calls = [], []
    c_launcher = SimpleNamespace(
        launch=lambda *a: c_calls.append(a),
        global_scratch_size=0,
        profile_scratch_size=0,
        gsan_enabled=False,
        gsan_profile_enabled=False,
        launch_cooperative_grid=False,
        launch_pdl=False,
        shared=4096,
        arg_annotations=("a",),
        kernel_signature=b"s",
    )
    compiled_c = SimpleNamespace(run=c_launcher, function=77, packed_metadata=(4, 1, 0))
    compiled_py = SimpleNamespace(run=lambda *a: py_calls.append(a), function=88, packed_metadata=(4, 1, 0))
    entry_c = scan_mod._build_launch_entry(compiled_c, (16,))
    entry_py = scan_mod._build_launch_entry(compiled_py, (32,))
    assert entry_c is not None and entry_c[0] is True
    assert entry_py is not None and entry_py[0] is False
    try:
        scan_mod._compiled_launch_cache[("_test_c",)] = entry_c
        scan_mod._compiled_launch_cache[("_test_py",)] = entry_py
        scan_mod._launch_triton(None, (2, 3, 1), 99, ("_test_c",), (16,), "arg0")
        scan_mod._launch_triton(None, (4, 1, 1), 55, ("_test_py",), (32,), "arg1")
    finally:
        scan_mod._compiled_launch_cache.pop(("_test_c",), None)
        scan_mod._compiled_launch_cache.pop(("_test_py",), None)
    assert len(c_calls) == 1 and c_calls[0][:5] == (2, 3, 1, 99, 77) and c_calls[0][7] == (4, 1, 4096)
    assert c_calls[0][-1] == ("arg0", 16)
    assert len(py_calls) == 1 and py_calls[0][:5] == (4, 1, 1, 55, 88) and py_calls[0][-2:] == ("arg1", 32)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
