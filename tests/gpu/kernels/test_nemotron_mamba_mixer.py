#!/usr/bin/env python
"""Nemotron-H's Mamba block at the release's shape on the CUDA conv kernel, whose packed path and recompute only run
here: documents equal themselves alone, each GC mode equals no GC, the scan kernels equal upstream's body, and the
recompute stays under its per-token memory bar."""

import functools
import os
import statistics
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels import mamba2_chunk_scan as scan_mod
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import NEMOTRON_H_RELEASE_TEXT_CONFIG
from tests.common.numerics import fro_rel_err, max_abs_rel_err
from tests.common.rank_log import log

_LAYER = 0
_SEED = 1234
_DOCUMENTS = {
    "even": (512,) * 16,
    "skewed": (4096, 2048, 1024, 512, 256, 128, 64, 64),
    "short": (128,) * 64,
}
_ROW_TOKENS = 8192
_LONG_ROW_TOKENS = 32768
# Stock init hides a crossed boundary below rounding.
_IN_PROJ_SCALE = 50.0
# bf16 at the block's output, a document against itself alone.
_ISOLATED = 2e-2
_CROSSED = 1e-1
_FP32_SCAN = 1e-5
_GC_GRAD_REL = 5e-3
# Peak net of the block's gradients, reentrant recompute, with the per-group scan.
_RECOMPUTE_MB_PER_TOKEN = 0.85
_TIMED_PASSES = 5


def _block(device: torch.device) -> nemotron_modeling.NemotronHBlock:
    torch.manual_seed(_SEED)
    config = NemotronHConfig(**NEMOTRON_H_RELEASE_TEXT_CONFIG)
    config._attn_implementation = "sdpa"
    block = nemotron_modeling.NemotronHBlock(config, layer_idx=_LAYER)
    assert isinstance(block.mixer, nemotron_modeling.NemotronHMamba2Mixer), "the release's layer 0 is Mamba"
    with torch.no_grad():
        block.mixer.in_proj.weight.mul_(_IN_PROJ_SCALE)
    return block.to(device=device, dtype=torch.bfloat16).train()


def _hidden(tokens: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(_SEED)
    hidden_size = NEMOTRON_H_RELEASE_TEXT_CONFIG["hidden_size"]
    return torch.randn(1, tokens, hidden_size, generator=generator, device=device, dtype=torch.bfloat16)


def _seq_idx(lengths: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return (
        torch.cat([torch.full((length,), index, device=device) for index, length in enumerate(lengths)])
        .int()
        .unsqueeze(0)
    )


def _spans(lengths: tuple[int, ...]) -> list[tuple[int, int]]:
    edges = torch.tensor([0, *lengths]).cumsum(0).tolist()
    return list(zip(edges[:-1], edges[1:], strict=True))


def _graph_names(output: torch.Tensor) -> set[str]:
    seen, stack, names = set(), [output.grad_fn], set()
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        names.add(type(node).__name__)
        stack.extend(next_node for next_node, _ in node.next_functions)
    return names


def test_the_conv_kernel_runs(device: torch.device) -> None:
    """Training runs the fused convolution and scan inputs. Evaluation still dispatches the causal-conv kernel."""
    block = _block(device)
    hidden = _hidden(2048, device)
    names = _graph_names(block(hidden))
    assert "_ConvStepBackward" in names, sorted(names)
    assert "_ChunkScanBackward" in names, sorted(names)
    assert "_GatedRMSNormBackward" in names, sorted(names)
    eval_names = _graph_names(block.eval()(hidden))
    assert any("CausalConv1d" in name for name in eval_names), sorted(eval_names)


def test_a_document_equals_itself_alone(device: torch.device, lengths: tuple[int, ...]) -> None:
    block = _block(device)
    hidden = _hidden(sum(lengths), device)
    with torch.no_grad():
        row = block(hidden, seq_idx=_seq_idx(lengths, device)).float()
        whole = block(hidden).float()
        alone = torch.cat([block(hidden[:, start:stop]).float() for start, stop in _spans(lengths)], dim=1)
    isolated, crossed = max_abs_rel_err(row, alone), max_abs_rel_err(whole, alone)
    log(f"  {len(lengths)} documents: isolated {isolated:.2e}, whole-row control {crossed:.2e}")
    assert isolated <= _ISOLATED, f"a document moved by {isolated}"
    assert crossed >= _CROSSED, f"the whole row moved only {crossed}, so the row tests nothing"


def test_upstreams_scan_refuses_the_marker(device: torch.device, stock_scan, stock_fused, stock_mixer) -> None:
    """Upstream's dispatch raises on ``seq_idx`` without ``mamba-ssm``, so a packed row needs both replacements."""
    lengths = _DOCUMENTS["even"]
    with (
        patch.object(nemotron_modeling, "mamba2_chunk_scan", stock_scan),
        patch.object(nemotron_modeling, "mamba2_split_conv1d_scan_combined", stock_fused),
        patch.object(nemotron_modeling.NemotronHMamba2Mixer, "forward", stock_mixer),
        torch.no_grad(),
    ):
        block = _block(device)
        try:
            block(_hidden(sum(lengths), device), seq_idx=_seq_idx(lengths, device))
        except ValueError as error:
            assert "keep packed sequences apart" in str(error), error
        else:
            raise AssertionError("upstream took a packed row, so its dispatch no longer refuses and the pin is moot")


def test_the_grouped_body_equals_upstreams(device: torch.device, stock_scan) -> None:
    """On CUDA, where the scan runs its Triton kernels and the CPU suite runs them only interpreted at small widths:
    output and gradients at the release's widths."""
    block = _block(device)
    captured: dict[str, torch.Tensor] = {}
    scan = nemotron_modeling.mamba2_chunk_scan

    def capture(hidden_states, dt, A, B, C, **kwargs):
        captured.update(hidden_states=hidden_states.detach(), dt=dt.detach(), B=B.detach(), C=C.detach())
        captured.update(arguments=(A.detach(), kwargs))
        return scan(hidden_states, dt, A, B, C, **kwargs)

    # The BF16 training convolution enters the readout directly. Capture the standalone scan's inputs from evaluation.
    with patch.object(nemotron_modeling, "mamba2_chunk_scan", capture), torch.no_grad():
        block.eval()(_hidden(_ROW_TOKENS, device))
    A, kwargs = captured.pop("arguments")
    results = []
    for function in (stock_scan, nemotron_h._document_chunk_scan):
        # At fp32, where a leaf's stored gradient keeps what the body computed.
        inputs = {key: value.float().requires_grad_(True) for key, value in captured.items()}
        output = function(**inputs, A=A, **kwargs)
        output.float().pow(2).sum().backward()
        results.append((output.detach(), {key: value.grad for key, value in inputs.items()}))
    (upstream, upstream_grads), (ours, grads) = results
    assert max_abs_rel_err(ours, upstream) <= _FP32_SCAN
    for key, upstream_grad in upstream_grads.items():
        assert fro_rel_err(grads[key], upstream_grad) <= _FP32_SCAN, key


def _checkpointed(block, use_reentrant: bool | None):
    """The layer's own checkpoint path, as a trainer enables it."""
    block.gradient_checkpointing = use_reentrant is not None
    if use_reentrant is not None:
        block._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=use_reentrant)
    return block


def _loss_and_grads(
    block, hidden, use_reentrant: bool | None, **kwargs
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    block.zero_grad(set_to_none=True)
    loss = _checkpointed(block, use_reentrant)(hidden, **kwargs).float().pow(2).mean()
    loss.backward()
    return loss.detach(), {name: param.grad.clone() for name, param in block.named_parameters()}


def test_every_gc_mode_equals_no_gc(
    device: torch.device, use_reentrant: bool, lengths: tuple[int, ...] | None
) -> None:
    block = _block(device)
    tokens = _ROW_TOKENS if lengths is None else sum(lengths)
    hidden = _hidden(tokens, device).requires_grad_(True)
    kwargs = {} if lengths is None else {"seq_idx": _seq_idx(lengths, device)}
    plain_loss, plain_grads = _loss_and_grads(block, hidden, None, **kwargs)
    loss, grads = _loss_and_grads(block, hidden, use_reentrant, **kwargs)
    assert loss.isfinite() and max_abs_rel_err(loss, plain_loss) <= _GC_GRAD_REL
    for name, plain in plain_grads.items():
        assert fro_rel_err(grads[name], plain) <= _GC_GRAD_REL, name


def test_the_recompute_stays_under_its_bar(device: torch.device, tokens: int) -> None:
    """Fails the fit table this row's bar underwrites: the recompute is the family's peak layer per token."""
    block = _block(device)
    hidden = _hidden(tokens, device).requires_grad_(True)
    grads_bytes = sum(parameter.numel() * parameter.element_size() for parameter in block.parameters())
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    _loss_and_grads(block, hidden, True)
    peak = torch.cuda.max_memory_allocated(device) - base - grads_bytes
    per_token = peak / tokens / 2**20
    log(f"  recompute peak at S={tokens}: {per_token:.3f} MB/token")
    assert per_token <= _RECOMPUTE_MB_PER_TOKEN, f"{per_token} MB/token"


_CACHE_ORDER_TOL = 2e-5


def _run_cache_order_case(device: torch.device, spec: tuple) -> tuple[torch.Tensor, ...]:
    batch, seqlen, dtype, packed, unaligned_starts, use_initial, unaligned_init, use_grad_final = spec
    heads, head_dim, groups, state, chunk_size = 64, 64, 8, 128, 128
    g = torch.Generator(device=device).manual_seed(_SEED + seqlen * 7 + batch)
    inner, gw = heads * head_dim, groups * state
    conv = (torch.randn(batch, seqlen, inner + 2 * gw, generator=g, device=device, dtype=dtype) * 0.2).requires_grad_(
        True
    )
    x, b, c = conv.split((inner, gw, gw), dim=-1)
    dt = F.softplus(
        torch.randn(batch, seqlen, heads, generator=g, device=device, dtype=torch.float32) - 1.0
    ).requires_grad_(True)
    a = (-torch.linspace(0.5, 4.0, heads, device=device, dtype=torch.float32)).requires_grad_(True)
    d = torch.linspace(0.5, 1.5, heads, device=device, dtype=torch.float32).requires_grad_(True)
    starts = None
    if packed:
        base_starts = (torch.arange(seqlen, device=device, dtype=torch.int64) // max(1, seqlen // 4)) * max(
            1, seqlen // 4
        )
        if unaligned_starts:
            buf = torch.zeros(batch, seqlen + 1, device=device, dtype=torch.int64)
            buf[:, 1:] = base_starts
            starts = buf[:, 1:]
        else:
            buf = torch.zeros(batch, seqlen + 4, device=device, dtype=torch.int64)
            buf[:, :seqlen] = base_starts
            starts = buf[:, :seqlen]
    initial = None
    if use_initial:
        if unaligned_init:
            ibuf = (
                torch.randn(batch * heads * head_dim * state + 1, generator=g, device=device, dtype=torch.float32)
                * 0.1
            )
            initial = ibuf[1:].view(batch, heads, head_dim, state).detach().requires_grad_(True)
        else:
            initial = (
                torch.randn(batch, heads, head_dim, state, generator=g, device=device, dtype=torch.float32) * 0.1
            ).requires_grad_(True)
    out, final = scan_mod.mamba2_chunk_scan(
        x.view(batch, seqlen, heads, head_dim),
        dt,
        a,
        b.view(batch, seqlen, groups, state),
        c.view(batch, seqlen, groups, state),
        d,
        chunk_size,
        initial_states=initial,
        document_starts=starts,
    )
    g_out = torch.randn(out.shape, generator=g, device=device, dtype=torch.float32)
    loss = (out * g_out).sum()
    if use_grad_final:
        g_fin = torch.randn(final.shape, generator=g, device=device, dtype=torch.float32)
        loss = loss + (final * g_fin).sum()
    wrt = [conv, dt, a, d] + ([initial] if initial is not None else [])
    grads = torch.autograd.grad(loss, wrt)
    return (out.detach(), final.detach(), *(t.detach() for t in grads))


def test_launch_cache_is_order_independent(device: torch.device) -> None:
    """Fast-host launch cache gives order-independent outputs matching ``HALO_MAMBA_FAST_HOST=0`` across lengths,
    packing, alignment, and ``initial`` / ``grad_final`` combinations."""
    cases = (
        ("t1_unpacked", (1, 1, torch.bfloat16, False, False, False, False, False)),
        ("t100_packed_unaligned_starts", (1, 100, torch.bfloat16, True, True, False, False, False)),
        ("t1000x2_packed_noncontig_pad", (2, 1000, torch.bfloat16, True, False, False, False, False)),
        ("t256_bf16_init_aligned", (1, 256, torch.bfloat16, False, False, True, False, True)),
        ("t256_fp32_init_unaligned", (1, 256, torch.float32, False, False, True, True, True)),
    )
    with patch.dict(os.environ, {"HALO_MAMBA_FAST_HOST": "0"}):
        refs = {name: _run_cache_order_case(device, spec) for name, spec in cases}
    scan_mod._compiled_launch_cache.clear()
    with patch.dict(os.environ, {"HALO_MAMBA_FAST_HOST": "1"}):
        # Exercise inference_mode before training backward to ensure cached doc-starts are never inference tensors.
        with torch.inference_mode():
            x0 = torch.randn(1, 256, 64, 64, device=device, dtype=torch.bfloat16)
            dt0 = torch.ones(1, 256, 64, device=device, dtype=torch.float32)
            a0 = -torch.ones(64, device=device, dtype=torch.float32)
            bc0 = torch.randn(1, 256, 8, 128, device=device, dtype=torch.bfloat16)
            scan_mod.mamba2_chunk_scan(x0, dt0, a0, bc0, bc0, torch.ones(64, device=device), 128)
        fwd = {name: _run_cache_order_case(device, spec) for name, spec in cases}
        assert len(scan_mod._compiled_launch_cache) > 0, "launch cache remained empty"
        rev = {name: _run_cache_order_case(device, spec) for name, spec in reversed(cases)}
    for name, ref_tensors in refs.items():
        for idx, (ref, got_f, got_r) in enumerate(zip(ref_tensors, fwd[name], rev[name], strict=True)):
            assert torch.equal(got_f, got_r), f"{name}[{idx}] differed between forward and reverse arrival order"
            if ref.abs().max().item() == 0.0:
                assert got_f.abs().max().item() == 0.0, f"{name}[{idx}] non-zero against zero reference"
            else:
                err = fro_rel_err(got_f, ref)
                assert err <= _CACHE_ORDER_TOL, f"{name}[{idx}] fro_rel_err={err:.2e} > {_CACHE_ORDER_TOL}"


def _layer_milliseconds(device: torch.device, lengths: tuple[int, ...] | None) -> float:
    """One layer's reentrant forward and backward, median over a few passes after the first."""
    block = _block(device)
    tokens = _ROW_TOKENS if lengths is None else sum(lengths)
    hidden = _hidden(tokens, device).requires_grad_(True)
    kwargs = {} if lengths is None else {"seq_idx": _seq_idx(lengths, device)}
    times = []
    for _ in range(_TIMED_PASSES + 1):
        torch.cuda.synchronize()
        start = time.perf_counter()
        _loss_and_grads(block, hidden, True, **kwargs)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times[1:])


@gpu_test_main(exact_world_size=1, prefix="nemotron_mamba_mixer")
def run(ctx):
    stock_scan = nemotron_modeling.mamba2_chunk_scan
    stock_fused = nemotron_modeling.mamba2_split_conv1d_scan_combined
    stock_mixer = nemotron_modeling.NemotronHMamba2Mixer.forward
    apply_nemotron_h_patches()
    device = ctx.device
    checks: dict[str, bool] = {}
    record_check(checks, "the_conv_kernel_runs", lambda: test_the_conv_kernel_runs(device))
    for name, lengths in _DOCUMENTS.items():
        record_check(
            checks,
            f"a_document_equals_itself_alone[{name}]",
            functools.partial(test_a_document_equals_itself_alone, device, lengths),
        )
    record_check(
        checks,
        "upstreams_scan_refuses_the_marker",
        lambda: test_upstreams_scan_refuses_the_marker(device, stock_scan, stock_fused, stock_mixer),
    )
    record_check(
        checks, "the_grouped_body_equals_upstreams", lambda: test_the_grouped_body_equals_upstreams(device, stock_scan)
    )
    for use_reentrant in (True, False):
        for name, lengths in (("whole_row", None), ("documents", _DOCUMENTS["even"])):
            record_check(
                checks,
                f"every_gc_mode_equals_no_gc[reentrant={use_reentrant}-{name}]",
                functools.partial(test_every_gc_mode_equals_no_gc, device, use_reentrant, lengths),
            )
    for tokens in (_ROW_TOKENS, _LONG_ROW_TOKENS):
        record_check(
            checks,
            f"the_recompute_stays_under_its_bar[{tokens}]",
            functools.partial(test_the_recompute_stays_under_its_bar, device, tokens),
        )
    record_check(checks, "launch_cache_is_order_independent", lambda: test_launch_cache_is_order_independent(device))
    metrics = {"layer_ms[whole_row]": _layer_milliseconds(device, None)}
    metrics.update({f"layer_ms[{name}]": _layer_milliseconds(device, lengths) for name, lengths in _DOCUMENTS.items()})
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
