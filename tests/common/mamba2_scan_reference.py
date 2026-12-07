"""The Mamba-2 scan kernels' oracle: each against the torch construction Nemotron-H runs off CUDA, values and
gradients, and each launch's Triton specialization against the warm-up's. Under ``TRITON_INTERPRET=1``."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F

from halo.kernels import mamba2_chunk_scan
from halo.kernels.mamba2_chunk_scan import _pass_states_backward, _pass_states_forward, warm_chunk_scan_kernels
from halo.models.families.nemotron_h import _chunk_scan_by_einsum, _pass_chunk_states
from halo.models.segment_markers import document_starts
from tests.common.triton_launch_keys import moved_arguments, recorded_launch_keys

# Max error over max magnitude, fp32 both sides. The kernels take a decay as exp(acs_i - acs_j) where the torch form
# sums the steps between, and sum each chunk in another order.
TOLERANCE = 2e-5
_SEED = 7
_HEADS, _HEAD_DIM, _STATE = 3, 4, 8
# One chunk, a few, and more than a state block's lanes ever see in one launch.
CHUNK_COUNTS = (1, 3, 17)


class Case(NamedTuple):
    name: str
    heads: int
    groups: int
    head_dim: int
    state: int
    chunk: int
    lengths: tuple[int, ...]


# Group sizes 1, 2 and every head; a chunk short of a dot tile, a power of two and not one; lengths of one position,
# a chunk short, exactly some chunks and past them.
CASES = (
    Case("two_heads_a_group", 4, 2, 8, 16, 16, (1, 15, 16, 37)),
    Case("one_group", 4, 1, 16, 8, 8, (5, 19)),
    Case("a_head_a_group", 2, 2, 8, 16, 24, (23, 50)),
    Case("lightning_ratios", 8, 1, 16, 32, 32, (70,)),
)
_LAUNCH_LAYOUT = Case("launch", 4, 2, 8, 16, 16, ())


def _rel(value: torch.Tensor, reference: torch.Tensor) -> float:
    return ((value - reference).abs().max() / reference.abs().max().clamp_min(1e-12)).item()


def _state_inputs(chunks: int, batch: int = 2) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(_SEED + chunks)
    return {
        "local": torch.randn(batch, chunks, _HEADS, _HEAD_DIM, _STATE, generator=generator),
        # Chunk log decays from near zero to strong, as A * dt summed over a chunk spans.
        "log_decay": -torch.rand(batch, _HEADS, chunks, generator=generator) * 4.0,
        "initial": torch.randn(batch, _HEADS, _HEAD_DIM, _STATE, generator=generator),
    }


def state_passing_findings() -> list[str]:
    """Each output or gradient of the recurrence's kernels off the decay matrix's by more than :data:`TOLERANCE`."""
    names = ("start", "final", "grad_local", "grad_log_decay", "grad_initial")
    findings = []
    for chunks in CHUNK_COUNTS:
        inputs = _state_inputs(chunks)
        for with_initial in (False, True):
            for final_grad in (False, True):
                leaves = {key: value.clone().requires_grad_(True) for key, value in inputs.items()}
                initial = leaves["initial"] if with_initial else None
                start, final = _pass_chunk_states(leaves["local"], leaves["log_decay"], initial)
                generator = torch.Generator().manual_seed(_SEED)
                grad_start = torch.randn(start.shape, generator=generator)
                grad_final = torch.randn(final.shape, generator=generator) if final_grad else None
                loss = (start * grad_start).sum() + (0 if grad_final is None else (final * grad_final).sum())
                wrt = [leaves["local"], leaves["log_decay"]] + ([initial] if with_initial else [])
                expected = [start, final, *torch.autograd.grad(loss, wrt)]
                kernel_start, kernel_final = _pass_states_forward(
                    inputs["local"], inputs["log_decay"], inputs["initial"] if with_initial else None
                )
                grads = _pass_states_backward(kernel_start, inputs["log_decay"], grad_start, grad_final)
                got = [kernel_start, kernel_final, *grads[: len(wrt)]]
                for name, value, reference in zip(names, got, expected, strict=False):
                    error = _rel(value, reference.detach())
                    if not error <= TOLERANCE:
                        findings.append(
                            f"{name} at {chunks} chunks, initial {with_initial}, final grad {final_grad}: "
                            f"rel error {error:.2e}"
                        )
    return findings


def _scan_inputs(case: Case, batch: int, length: int, views: bool) -> dict[str, torch.Tensor]:
    """Time steps already activated, decays strong enough that a chunk's cumulative log decay reaches the hundreds.
    With ``views``, x, B and C are slices of one convolved row, as the mixer splits it."""
    generator = torch.Generator().manual_seed(_SEED + length)
    inner, width = case.heads * case.head_dim, case.groups * case.state
    convolved = torch.randn(batch, length, inner + 2 * width, generator=generator)
    x, b, c = convolved.split([inner, width, width], dim=-1)
    if not views:
        x, b, c = x.contiguous(), b.contiguous(), c.contiguous()
    return {
        "hidden_states": x.view(batch, length, case.heads, case.head_dim),
        "dt": F.softplus(torch.randn(batch, length, case.heads, generator=generator) - 1.0),
        "A": -torch.linspace(0.5, 8.0, case.heads),
        "B": b.view(batch, length, case.groups, case.state),
        "C": c.view(batch, length, case.groups, case.state),
        "D": torch.linspace(0.5, 1.5, case.heads),
        "initial_states": torch.randn(batch, case.heads, case.head_dim, case.state, generator=generator),
    }


def _einsum_scan(hidden_states, dt, A, B, C, D, initial_states, chunk_size):
    return _chunk_scan_by_einsum(hidden_states, dt, A, B, C, chunk_size, D, initial_states)


def _kernel_scan(hidden_states, dt, A, B, C, D, initial_states, chunk_size):
    return mamba2_chunk_scan.mamba2_chunk_scan(hidden_states, dt, A, B, C, D, chunk_size, initial_states)


def _scan_run(scan, inputs: dict, chunk: int, with_initial: bool, final_grad: bool) -> dict[str, torch.Tensor]:
    """The outputs, and the gradients of every input, the views' through their own leaves."""
    leaves = {key: value.detach().requires_grad_(True) for key, value in inputs.items()}
    if not with_initial:
        leaves["initial_states"] = None
    out, final = scan(**leaves, chunk_size=chunk)
    generator = torch.Generator().manual_seed(_SEED)
    loss = (out * torch.randn(out.shape, generator=generator)).sum()
    if final_grad:
        loss = loss + (final * torch.randn(final.shape, generator=generator)).sum()
    named = {key: value for key, value in leaves.items() if value is not None}
    grads = torch.autograd.grad(loss, tuple(named.values()))
    return {"out": out.detach(), "final": final.detach()} | {
        f"grad_{key}": grad for key, grad in zip(named, grads, strict=True)
    }


def scan_findings(scan=_kernel_scan) -> list[str]:
    """Each output or gradient of ``scan`` off the torch construction's by more than :data:`TOLERANCE`, over
    :data:`CASES`, with and without a start state and a gradient on the final one."""
    findings = []
    for case in CASES:
        for length in case.lengths:
            for views, with_initial, final_grad in ((True, False, False), (False, True, True), (True, True, False)):
                inputs = _scan_inputs(case, 2, length, views)
                got = _scan_run(scan, inputs, case.chunk, with_initial, final_grad)
                expected = _scan_run(_einsum_scan, inputs, case.chunk, with_initial, final_grad)
                for name, reference in expected.items():
                    error = _rel(got[name], reference)
                    if not error <= TOLERANCE:
                        findings.append(
                            f"{case.name} at {length} positions (views {views}, initial {with_initial}, final grad "
                            f"{final_grad}): {name} rel error {error:.2e}"
                        )
    return findings


def scan_control_findings() -> list[str]:
    """Empty when the comparison catches a scan whose decay rates are off by one part in a thousand."""

    def drifted(hidden_states, dt, A, B, C, D, initial_states, chunk_size):
        return _kernel_scan(hidden_states, dt, A * 1.001, B, C, D, initial_states, chunk_size)

    return [] if scan_findings(drifted) else ["a scan with drifted decay rates passed"]


def _document_lengths(chunk: int, length: int, row: int) -> list[int]:
    """Row 0: a one-position document, one closing at the first chunk's end, then documents past a chunk opening
    mid-chunk. Row 1: documents of three positions and of two chunks, alternating. Cut at ``length``."""
    pattern = [1, chunk - 1, chunk + 3, 2] if row == 0 else [3, 2 * chunk]
    lengths: list[int] = []
    while sum(lengths) < length:
        lengths.append(min(pattern[len(lengths) % len(pattern)], length - sum(lengths)))
    return lengths


def _seq_idx(chunk: int, length: int, batch: int) -> torch.Tensor:
    rows = []
    for row in range(batch):
        lengths = torch.tensor(_document_lengths(chunk, length, row % 2))
        rows.append(torch.repeat_interleave(torch.arange(len(lengths)), lengths))
    return torch.stack(rows)


def _kernel_packed_scan(hidden_states, dt, A, B, C, D, chunk_size, seq_idx):
    starts = None if seq_idx is None else document_starts(seq_idx, *seq_idx.shape, seq_idx.device)
    return mamba2_chunk_scan.mamba2_chunk_scan(hidden_states, dt, A, B, C, D, chunk_size, document_starts=starts)


def _einsum_per_document(hidden_states, dt, A, B, C, D, chunk_size, seq_idx):
    """Each document alone through the torch construction, chunks counted from its own first position; the final
    state is each row's last document's."""
    outputs, finals = [], []
    for row in range(hidden_states.shape[0]):
        lengths = torch.unique_consecutive(seq_idx[row], return_counts=True)[1].tolist()
        start, pieces = 0, []
        for length in lengths:
            window = slice(start, start + length)
            out, final = _chunk_scan_by_einsum(
                hidden_states[row : row + 1, window], dt[row : row + 1, window], A, B[row : row + 1, window],
                C[row : row + 1, window], chunk_size, D, None,
            )  # fmt: skip
            pieces.append(out)
            start += length
        outputs.append(torch.cat(pieces, dim=1))
        finals.append(final)
    return torch.cat(outputs), torch.cat(finals)


def _packed_run(scan, inputs: dict, chunk: int, seq_idx: torch.Tensor) -> dict[str, torch.Tensor]:
    leaves = {key: value.detach().requires_grad_(True) for key, value in inputs.items() if key != "initial_states"}
    out, final = scan(**leaves, chunk_size=chunk, seq_idx=seq_idx)
    generator = torch.Generator().manual_seed(_SEED)
    loss = (out * torch.randn(out.shape, generator=generator)).sum()
    loss = loss + (final * torch.randn(final.shape, generator=generator)).sum()
    grads = torch.autograd.grad(loss, tuple(leaves.values()))
    return {"out": out.detach(), "final": final.detach()} | {
        f"grad_{key}": grad for key, grad in zip(leaves, grads, strict=True)
    }


def packed_scan_findings(scan=_kernel_packed_scan) -> list[str]:
    """Each output or gradient of ``scan`` over packed rows off each document's own torch scan by more than
    :data:`TOLERANCE`, over :data:`CASES`."""
    findings = []
    for case in CASES:
        for length in case.lengths:
            for views in (True, False):
                inputs = _scan_inputs(case, 2, length, views)
                seq_idx = _seq_idx(case.chunk, length, 2)
                got = _packed_run(scan, inputs, case.chunk, seq_idx)
                expected = _packed_run(_einsum_per_document, inputs, case.chunk, seq_idx)
                for name, reference in expected.items():
                    error = _rel(got[name], reference)
                    if not error <= TOLERANCE:
                        findings.append(
                            f"{case.name} packed at {length} positions (views {views}): {name} rel error {error:.2e}"
                        )
    return findings


def packed_scan_control_findings() -> list[str]:
    """Empty when the comparison catches a scan that carries state across documents."""

    def unpacked(hidden_states, dt, A, B, C, D, chunk_size, seq_idx):
        return _kernel_packed_scan(hidden_states, dt, A, B, C, D, chunk_size, None)

    return [] if packed_scan_findings(unpacked) else ["a scan carrying state across documents passed"]


def launch_key_findings() -> list[str]:
    """Each launch whose Triton specialization differs from the warm-up's at the same layout, which would compile
    mid-step."""
    kernels = [getattr(mamba2_chunk_scan, name) for name in dir(mamba2_chunk_scan) if name.endswith("_kernel")]
    case = _LAUNCH_LAYOUT
    findings = []
    with recorded_launch_keys(kernels) as launches:
        warm_chunk_scan_kernels(
            case.heads, case.head_dim, case.groups, case.state, case.chunk, torch.float32, torch.device("cpu")
        )
        warm: dict[str, list[tuple]] = {}
        for name, _, key in launches:
            warm.setdefault(name, []).append(key)
        for length in (1, 16, 33, 64, 100):
            for batch in (1, 3):
                for views in (True, False):
                    launches.clear()
                    inputs = _scan_inputs(case, batch, length, views)
                    _scan_run(_kernel_scan, inputs, case.chunk, False, False)
                    _packed_run(_kernel_packed_scan, inputs, case.chunk, _seq_idx(case.chunk, length, batch))
                    for name, names, key in launches:
                        if key in warm.get(name, []):
                            continue
                        references = warm.get(name)
                        moved = (
                            min((moved_arguments(names, key, ref) for ref in references), key=len)
                            if references
                            else ["a kernel the warm-up never launched"]
                        )
                        findings.append(
                            f"{name} at {length} positions, batch {batch}, views {views}: specialized apart from "
                            f"the warm-up on {', '.join(moved)}"
                        )
    return findings
