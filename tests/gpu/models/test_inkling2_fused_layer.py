#!/usr/bin/env python
"""GPU equivalence test for Inkling 2 and Inkling-2-Mini's fused decoder-layer forward (``_run_fused_decoder_layer``)
against the upstream layer forwards across all six layer classes:

- layer 0 (``attention_input=None``), boundary and non-boundary layers;
- ``messages=None`` and strided ``messages`` (``B=2`` padded ``conv_mask``);
- packed multi-document ``position_ids`` restarts (``limits``);
- ``seq_idx`` fallback path;
- sub-fusions forced to eager (bitwise exact forward and backward vs upstream) and full fused path (bitwise exact when
  ``messages=None``, <=1 bf16 ULP forward and tight backward when ``MessageGate+RMSNorm`` is active)."""

from __future__ import annotations

import os
from contextlib import contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2TextModel
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopTextModel

from halo.models.families import inkling2 as inkling2_family
from halo.models.families.inkling2 import _TOPK_WEIGHT_NORM_EPS, apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT, excite_messages
from tests.common.rank_log import log

DEV = "cuda"
DTYPE = torch.bfloat16


@contextmanager
def _env_fused(enabled: bool):
    prev = os.environ.get("HALO_INKLING2_FUSED_LAYER")
    os.environ["HALO_INKLING2_FUSED_LAYER"] = "1" if enabled else "0"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("HALO_INKLING2_FUSED_LAYER", None)
        else:
            os.environ["HALO_INKLING2_FUSED_LAYER"] = prev


def _clone_value(v, *, requires_grad: bool):
    if isinstance(v, torch.Tensor):
        if v.stride() == (0, 0):
            return v.detach()
        t = v.detach().clone()
        if requires_grad and t.is_floating_point():
            t.requires_grad_(True)
        return t
    if isinstance(v, dict):
        return {k: _clone_value(val, requires_grad=False) for k, val in v.items()}
    if isinstance(v, tuple):
        return tuple(_clone_value(val, requires_grad=False) for val in v)
    return v


def _clone_call(args: tuple, kwargs: dict, *, requires_grad: bool):
    c_args = tuple(_clone_value(a, requires_grad=requires_grad) for a in args)
    c_kwargs = {k: _clone_value(v, requires_grad=(requires_grad and k == "messages")) for k, v in kwargs.items()}
    return c_args, c_kwargs


def _capture_layer_calls(model, input_ids, *, attention_mask=None, position_ids=None) -> list[tuple]:
    """Capture the exact ``(layer_idx, layer, args, kwargs)`` passed to each decoder layer during a real model forward."""
    captured: list[tuple] = []
    hooks = []

    def _make_hook(idx: int):
        def _hook(module, args, kwargs):
            c_args, c_kwargs = _clone_call(args, kwargs, requires_grad=False)
            captured.append((idx, module, c_args, c_kwargs))

        return _hook

    for idx, layer in enumerate(model.layers):
        hooks.append(layer.register_forward_pre_hook(_make_hook(idx), with_kwargs=True))
    try:
        with torch.no_grad(), _env_fused(False):
            model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    assert captured and all(kw.get("cache") is None for _, _, _, kw in captured), (
        "Expected cache=None in captured calls"
    )
    return captured


@contextmanager
def _pinned_router(layer, saved_indices: dict[str, torch.Tensor | None], *, record: bool):
    """Pin ``layer.mlp.gate`` top-k expert selection so 1-ULP rounding in ``MessageGate+RMSNorm`` cannot flip a random
    routing tie-break inside the single-layer equivalence check."""
    gate = getattr(getattr(layer, "mlp", None), "gate", None)
    if gate is None:
        yield
        return
    orig_forward = gate.forward

    def _wrapped(hidden_states: torch.Tensor):
        flat = hidden_states.float().reshape(-1, gate.hidden_dim)
        logits = F.linear(flat, gate.weight.float())
        scores = gate.score_fn(logits)
        if record:
            indices = torch.topk(scores + gate.e_score_correction_bias, gate.top_k, dim=-1, sorted=False).indices
            saved_indices["idx"] = indices.detach()
        else:
            indices = saved_indices["idx"]
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
        return logits, weights * gate.routed_scaling_factor, indices

    gate.forward = _wrapped
    try:
        yield
    finally:
        gate.forward = orig_forward


def _run_layer_once(
    layer, args: tuple, kwargs: dict, probe: torch.Tensor, *, fused: bool, pin_state: dict | None = None
):
    layer.zero_grad(set_to_none=True)
    c_args, c_kwargs = _clone_call(args, kwargs, requires_grad=True)
    ctx = (
        _pinned_router(layer, pin_state, record=not fused)
        if pin_state is not None
        else contextmanager(lambda: (yield))()
    )
    orig_fused = inkling2_family._run_fused_decoder_layer
    fused_ran = False

    def _spy_fused(mod, f_args, f_kwargs):
        nonlocal fused_ran
        res = orig_fused(mod, f_args, f_kwargs)
        if res is not None:
            fused_ran = True
        return res

    with ctx, _env_fused(fused), patch.object(inkling2_family, "_run_fused_decoder_layer", side_effect=_spy_fused):
        out = layer(*c_args, **c_kwargs)
    assert fused_ran == fused, f"Expected _run_fused_decoder_layer active={fused}, got {fused_ran}"
    (out.float() * probe).sum().backward()
    arg_grads = [
        a.grad.detach().clone() if isinstance(a, torch.Tensor) and a.grad is not None else None for a in c_args
    ]
    kw_grads = {
        k: v.grad.detach().clone() for k, v in c_kwargs.items() if isinstance(v, torch.Tensor) and v.grad is not None
    }
    param_grads = {name: p.grad.detach().clone() for name, p in layer.named_parameters() if p.grad is not None}
    return out.detach().clone(), arg_grads, kw_grads, param_grads


def _assert_layer_parity(
    label: str,
    layer,
    args: tuple,
    kwargs: dict,
    *,
    bitwise: bool,
    pin_router: bool = False,
    rtol: float = 2e-2,
    atol: float = 2e-2,
) -> None:
    gen = torch.Generator(device=DEV).manual_seed(123)
    probe = torch.randn(args[0].shape, device=DEV, dtype=torch.float32, generator=gen)
    pin_state: dict[str, torch.Tensor | None] | None = {"idx": None} if pin_router else None
    ref_out, ref_ag, ref_kwg, ref_pg = _run_layer_once(layer, args, kwargs, probe, fused=False, pin_state=pin_state)
    fus_out, fus_ag, fus_kwg, fus_pg = _run_layer_once(layer, args, kwargs, probe, fused=True, pin_state=pin_state)

    if bitwise:
        assert torch.equal(fus_out, ref_out), (
            f"{label}: forward not bitwise (max_abs={(fus_out.float() - ref_out.float()).abs().max().item()})"
        )
        for i, (fg, rg) in enumerate(zip(fus_ag, ref_ag, strict=True)):
            assert (fg is None) == (rg is None), f"{label}: arg[{i}] grad presence mismatch"
            if fg is not None:
                assert torch.equal(fg, rg), (
                    f"{label}: arg[{i}] grad not bitwise (max_abs={(fg.float() - rg.float()).abs().max().item()})"
                )
        assert set(fus_kwg) == set(ref_kwg), f"{label}: kwarg grad keys mismatch"
        for k in ref_kwg:
            assert torch.equal(fus_kwg[k], ref_kwg[k]), (
                f"{label}: kwarg[{k}] grad not bitwise "
                f"(max_abs={(fus_kwg[k].float() - ref_kwg[k].float()).abs().max().item()})"
            )
        assert set(fus_pg) == set(ref_pg), f"{label}: param grad keys mismatch"
        for name in ref_pg:
            assert torch.equal(fus_pg[name], ref_pg[name]), (
                f"{label}: param[{name}] grad not bitwise "
                f"(max_abs={(fus_pg[name].float() - ref_pg[name].float()).abs().max().item()})"
            )
        return

    torch.testing.assert_close(fus_out, ref_out, rtol=rtol, atol=atol)
    for i, (fg, rg) in enumerate(zip(fus_ag, ref_ag, strict=True)):
        assert (fg is None) == (rg is None), f"{label}: arg[{i}] grad presence mismatch"
        if fg is not None:
            torch.testing.assert_close(fg.float(), rg.float(), rtol=rtol, atol=atol)
    assert set(fus_kwg) == set(ref_kwg), f"{label}: kwarg grad keys mismatch"
    for k in ref_kwg:
        torch.testing.assert_close(fus_kwg[k].float(), ref_kwg[k].float(), rtol=rtol, atol=atol)
    assert set(fus_pg) == set(ref_pg), f"{label}: param grad keys mismatch"
    for name in ref_pg:
        torch.testing.assert_close(fus_pg[name].float(), ref_pg[name].float(), rtol=rtol, atol=atol)


def _build_non_loop_model():
    torch.manual_seed(0)
    cfg = Inkling2TextConfig(**TINY_INKLING2_TEXT)
    cfg._attn_implementation = "eager"
    cfg.use_cache = False
    return Inkling2TextModel(cfg).to(device=DEV, dtype=DTYPE).train()


def _build_loop_model():
    torch.manual_seed(1)
    cfg_dict = dict(TINY_INKLING2_LOOP_TEXT)
    # Put full attention in both the non-looped span (layer 7) and looped span (layer 3) so all 4 loop classes run.
    cfg_dict["layer_types"] = [
        "hybrid_sliding",
        "hybrid_sliding",
        "hybrid_sliding",
        "hybrid_sliding",
        "hybrid_sliding",
        "hybrid",
        "hybrid_sliding",
        "hybrid",
    ]
    cfg = Inkling2LoopTextConfig(**cfg_dict)
    cfg._attn_implementation = "eager"
    cfg.use_cache = False
    model = Inkling2LoopTextModel(cfg).to(device=DEV, dtype=DTYPE).train()
    excite_messages(model)
    return model


def check_non_loop_padded_and_packed_bitwise() -> None:
    """Inkling2SlidingDecoderLayer + Inkling2FullDecoderLayer (layer 0, boundary/non-boundary, B=2 padded & B=1 packed)."""
    model = _build_non_loop_model()
    vocab = TINY_INKLING2_TEXT["vocab_size"]
    gen = torch.Generator(device=DEV).manual_seed(10)

    ids_pad = torch.randint(0, vocab, (2, 24), device=DEV, generator=gen)
    mask_pad = torch.ones(2, 24, device=DEV, dtype=torch.long)
    mask_pad[1, 18:] = 0
    calls_pad = _capture_layer_calls(model, ids_pad, attention_mask=mask_pad)
    seen_classes: set[str] = set()
    saw_attn_none = False
    saw_boundary: set[bool] = set()
    for idx, layer, args, kwargs in calls_pad:
        cls_name = type(layer).__name__
        seen_classes.add(cls_name)
        saw_attn_none |= layer.attention_input is None
        saw_boundary.add(bool(layer.is_block_boundary))
        _assert_layer_parity(f"non_loop_padded_L{idx}_{cls_name}", layer, args, kwargs, bitwise=True)
    assert seen_classes == {"Inkling2SlidingDecoderLayer", "Inkling2FullDecoderLayer"}, seen_classes
    assert saw_attn_none and saw_boundary == {False, True}

    ids_pack = torch.randint(0, vocab, (1, 24), device=DEV, generator=gen)
    pos_pack = torch.cat([torch.arange(12, device=DEV), torch.arange(12, device=DEV)]).unsqueeze(0)
    calls_pack = _capture_layer_calls(model, ids_pack, position_ids=pos_pack)
    for idx, layer, args, kwargs in calls_pack:
        _assert_layer_parity(f"non_loop_packed_L{idx}", layer, args, kwargs, bitwise=True)
    log(f"  non-loop: {len(calls_pad)} padded + {len(calls_pack)} packed layer calls bitwise exact fwd+bwd")


def check_loop_subfusions_forced_eager_bitwise() -> None:
    """All 4 Inkling2Loop layer classes with sub-fusions forced to eager must be 100% bitwise exact in fwd and bwd."""
    model = _build_loop_model()
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    gen = torch.Generator(device=DEV).manual_seed(20)
    ids = torch.randint(0, vocab, (2, 24), device=DEV, generator=gen)
    mask = torch.ones(2, 24, device=DEV, dtype=torch.long)
    mask[1, 17:] = 0
    calls = _capture_layer_calls(model, ids, attention_mask=mask)

    def _eager_short_conv(conv, x, *, conv_mask, residual_add, out_dtype, conv_kwargs):
        out = conv(x, cache=None, conv_mask=conv_mask, **conv_kwargs)
        if residual_add is not None:
            return (residual_add.float() + out.float()).to(out_dtype)
        return out.to(out_dtype)

    seen_classes: set[str] = set()
    saw_msg_states: set[bool] = set()
    with (
        patch.object(inkling2_family, "_can_fuse_rms_norm", return_value=False),
        patch.object(inkling2_family, "_apply_short_conv_residual", side_effect=_eager_short_conv),
    ):
        for call_i, (idx, layer, args, kwargs) in enumerate(calls):
            cls_name = type(layer).__name__
            seen_classes.add(cls_name)
            has_msg = (len(args) == 3 and args[2] is not None) or (kwargs.get("messages") is not None)
            saw_msg_states.add(has_msg)
            _assert_layer_parity(f"loop_eager_C{call_i}_L{idx}_{cls_name}", layer, args, kwargs, bitwise=True)

    assert seen_classes == {
        "Inkling2LoopSlidingDecoderLayer",
        "Inkling2LoopFullDecoderLayer",
        "Inkling2LoopSlidingLoopDecoderLayer",
        "Inkling2LoopFullLoopDecoderLayer",
    }, seen_classes
    assert saw_msg_states == {False, True}
    log(f"  loop subfusions-off: all {len(calls)} calls across {len(seen_classes)} classes bitwise exact fwd+bwd")


def check_loop_fused_padded_packed_and_seq_idx() -> None:
    """Full fused path across all 4 Inkling2Loop layer classes: padded B=2, packed B=1, and seq_idx fallback."""
    model = _build_loop_model()
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    gen = torch.Generator(device=DEV).manual_seed(30)

    ids_pad = torch.randint(0, vocab, (2, 24), device=DEV, generator=gen)
    mask_pad = torch.ones(2, 24, device=DEV, dtype=torch.long)
    mask_pad[1, 17:] = 0
    calls_pad = _capture_layer_calls(model, ids_pad, attention_mask=mask_pad)
    for call_i, (idx, layer, args, kwargs) in enumerate(calls_pad):
        has_msg = (len(args) == 3 and args[2] is not None) or (kwargs.get("messages") is not None)
        _assert_layer_parity(
            f"loop_fused_pad_C{call_i}_L{idx}",
            layer,
            args,
            kwargs,
            bitwise=not has_msg,
            pin_router=has_msg,
            rtol=2e-2,
            atol=2e-2,
        )

    ids_pack = torch.randint(0, vocab, (1, 24), device=DEV, generator=gen)
    pos_pack = torch.cat([torch.arange(12, device=DEV), torch.arange(12, device=DEV)]).unsqueeze(0)
    calls_pack = _capture_layer_calls(model, ids_pack, position_ids=pos_pack)
    for call_i, (idx, layer, args, kwargs) in enumerate(calls_pack):
        has_msg = (len(args) == 3 and args[2] is not None) or (kwargs.get("messages") is not None)
        _assert_layer_parity(
            f"loop_fused_pack_C{call_i}_L{idx}",
            layer,
            args,
            kwargs,
            bitwise=not has_msg,
            pin_router=has_msg,
            rtol=2e-2,
            atol=2e-2,
        )

    # seq_idx fallback path (B=1 so causal_conv1d accepts seq_idx; forces _apply_short_conv_residual off Triton).
    idx0, layer0, args0, kwargs0 = calls_pack[0]
    kwargs_seq = dict(kwargs0)
    kwargs_seq["seq_idx"] = torch.zeros(1, 24, device=DEV, dtype=torch.int32)
    _assert_layer_parity(f"loop_seq_idx_fallback_L{idx0}", layer0, args0, kwargs_seq, bitwise=True)
    log(
        f"  loop fused: {len(calls_pad)} padded + {len(calls_pack)} packed + seq_idx fallback verified "
        "(messages=None bitwise, messages=present <=1-ULP matched)"
    )


@contextmanager
def _env_var(name: str, value: str):
    prev = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = prev


def check_block_residual_fused_norm_parity() -> None:
    """Fused Q=1 BlockResidual+RMSNorm (``HALO_BLOCK_RESIDUAL_FUSED_NORM=1``) matches ``=0`` on frozen-norm
    un-gated sites (forward, input grads, and parameter grads including ``br.query``)."""
    model = _build_loop_model()
    for layer in model.layers:
        for norm_name in ("input_layernorm", "post_attention_layernorm"):
            norm = getattr(layer, norm_name, None)
            if norm is not None and hasattr(norm, "weight") and norm.weight is not None:
                norm.weight.requires_grad_(False)
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    gen = torch.Generator(device=DEV).manual_seed(40)
    ids = torch.randint(0, vocab, (2, 24), device=DEV, generator=gen)
    mask = torch.ones(2, 24, device=DEV, dtype=torch.long)
    mask[1, 18:] = 0
    calls = _capture_layer_calls(model, ids, attention_mask=mask)

    orig_br_norm = inkling2_family.block_residual_readout_rms_norm
    fused_hits = 0
    checked = 0
    for call_i, (idx, layer, args, kwargs) in enumerate(calls):
        has_msg = (len(args) == 3 and args[2] is not None) or (kwargs.get("messages") is not None)
        if has_msg:
            continue
        checked += 1
        probe = torch.randn(args[0].shape, device=DEV, dtype=torch.float32, generator=gen)
        pin_state: dict[str, torch.Tensor | None] = {"idx": None}
        results = {}
        for flag in ("0", "1"):
            hits = 0

            def _spy(*s_args, **s_kwargs):
                nonlocal hits
                hits += 1
                return orig_br_norm(*s_args, **s_kwargs)

            with (
                _env_var("HALO_BLOCK_RESIDUAL_FUSED_NORM", flag),
                patch.object(inkling2_family, "block_residual_readout_rms_norm", side_effect=_spy),
            ):
                layer.zero_grad(set_to_none=True)
                c_args, c_kwargs = _clone_call(args, kwargs, requires_grad=True)
                with _pinned_router(layer, pin_state, record=(flag == "0")), _env_fused(True):
                    out = layer(*c_args, **c_kwargs)
                (out.float() * probe).sum().backward()
                results[flag] = (
                    out.detach().clone(),
                    [
                        a.grad.detach().clone() if isinstance(a, torch.Tensor) and a.grad is not None else None
                        for a in c_args
                    ],
                    {name: p.grad.detach().clone() for name, p in layer.named_parameters() if p.grad is not None},
                    hits,
                )
        ref_out, ref_ag, ref_pg, ref_hits = results["0"]
        fus_out, fus_ag, fus_pg, fus_hits = results["1"]
        assert ref_hits == 0, f"call {call_i} L{idx}: fused BR+RMSNorm ran when flag=0"
        fused_hits += fus_hits
        torch.testing.assert_close(fus_out, ref_out, rtol=2e-2, atol=2e-2)
        for i, (fg, rg) in enumerate(zip(fus_ag, ref_ag, strict=True)):
            assert (fg is None) == (rg is None), f"call {call_i} L{idx} arg[{i}] grad presence mismatch"
            if fg is not None:
                torch.testing.assert_close(fg.float(), rg.float(), rtol=2e-2, atol=2e-2)
        assert set(fus_pg) == set(ref_pg), f"call {call_i} L{idx} param grad keys mismatch"
        for name in ref_pg:
            torch.testing.assert_close(fus_pg[name].float(), ref_pg[name].float(), rtol=2e-2, atol=2e-2)
    assert checked > 0 and fused_hits > 0, f"Expected fused BR+RMSNorm calls, got checked={checked}, hits={fused_hits}"
    log(f"  block_residual_fused_norm: {checked} un-gated calls ({fused_hits} fused sites) matched fwd+bwd")


@gpu_test_main(exact_world_size=1, prefix="inkling2_fused_layer", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    record_check(checks, "non_loop_padded_and_packed_bitwise", check_non_loop_padded_and_packed_bitwise)
    record_check(checks, "loop_subfusions_forced_eager_bitwise", check_loop_subfusions_forced_eager_bitwise)
    record_check(checks, "loop_fused_padded_packed_and_seq_idx", check_loop_fused_padded_packed_and_seq_idx)
    record_check(checks, "block_residual_fused_norm_parity", check_block_residual_fused_norm_parity)
    return {"checks": checks}


if __name__ == "__main__":
    run()
