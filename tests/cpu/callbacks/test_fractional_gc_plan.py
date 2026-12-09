"""CPU tests for fractional auto gradient-checkpointing relaxation (HALO_AUTO_GC_FRACTIONAL)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.callbacks import gradient_checkpointing_plan as gcp_cb
from halo.callbacks.gradient_checkpointing_plan import MemoryReader, StepMemoryProbe
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.gradient_checkpointing_plan import (
    CHECKPOINTING_OFF,
    RUN_PLAN_VERSION,
    GradientCheckpointingPlan,
    PlanContext,
    StepMemory,
    apply_checkpointing_policy,
    auto_gc_fractional_enabled,
    plan_budget_bytes,
    predict_peak,
    resolve_fractional_unchecked_layers,
    resolve_per_pass_unchecked,
    resolve_plan_policy,
    resolve_plan_policy_per_pass,
)


class _DummyLayer(GradientCheckpointingLayer):
    def __init__(self):
        super().__init__()
        self.gradient_checkpointing = True

    def forward(self, x):
        return x


class _DummyModel(torch.nn.Module):
    def __init__(self, n: int):
        super().__init__()
        self.layers = torch.nn.ModuleList([_DummyLayer() for _ in range(n)])


def test_fractional_gc_uniform_and_looped_layers():
    gib = 1024**3
    # Inkling-2-Mini-like 24 layers, 48 passes (outer 1-pass, middle 3-pass), 23.6 GiB headroom, 1.185 GiB/pass.
    layer_passes = (1,) * 6 + (3,) * 12 + (1,) * 6
    assert sum(layer_passes) == 48
    step = StepMemory(
        peak=int(56.0 * gib),
        head_phase_peak=int(56.0 * gib),
        backward_peak=int(55.0 * gib),
        layer_recompute_bytes=int(1.20 * gib),
        layer_input_bytes=int(0.015 * gib),
        reserved_peak=int(56.1 * gib),
        non_torch_bytes=int(1.0 * gib),
    )
    budget = int(79.6 * gib)
    unchecked, predicted = resolve_fractional_unchecked_layers(step, 24, budget, layer_passes)
    assert len(unchecked) > 0
    assert len(unchecked) < 24
    assert predicted <= budget
    unchecked_passes = sum(layer_passes[i] for i in unchecked)
    assert 17 <= unchecked_passes <= 19

    model = _DummyModel(24)
    kept = apply_checkpointing_policy(model, 1, unchecked_layers=unchecked)
    assert kept == 24 - len(unchecked)
    for idx, layer in enumerate(model.layers):
        assert layer.gradient_checkpointing == (idx not in unchecked)


def test_fractional_gc_uniform_and_zero_headroom():
    step = StepMemory(
        peak=1000,
        head_phase_peak=1000,
        backward_peak=900,
        layer_recompute_bytes=110,
        layer_input_bytes=10,
        reserved_peak=1000,
        non_torch_bytes=0,
    )
    # Fits 3 layers (300 extra <= 350 headroom) out of 10.
    unchecked, pred = resolve_fractional_unchecked_layers(step, 10, 1350)
    assert len(unchecked) == 3
    assert len(set(unchecked)) == 3
    assert pred == 1300
    # Zero headroom returns empty.
    assert resolve_fractional_unchecked_layers(step, 10, 1050) == ((), 1000)


def test_fractional_gc_ep_above_2_defaults_deterministic_only_and_kill_switch_restores_legacy(monkeypatch, tmp_path):
    gib = 1024**3
    # 24 heterogeneous layers: even = deterministic (1.2 GiB), odd = MoE (2.4 GiB).
    layer_is_moe = tuple(i % 2 == 1 for i in range(24))
    per_layer = tuple(int((2.4 if is_moe else 1.2) * gib) for is_moe in layer_is_moe)
    reading = StepMemory(
        peak=int(65 * gib),
        head_phase_peak=int(65 * gib),
        backward_peak=int(64 * gib),
        layer_recompute_bytes=int(2.4 * gib),
        layer_input_bytes=int(0.02 * gib),
        reserved_peak=int(65 * gib),
        non_torch_bytes=int(1 * gib),
        layer_recompute_bytes_per_layer=per_layer,
    )

    class _FakeProbe:
        def close(self):
            return reading

    def _run(
        ep_group_size: int,
        frac_env: str | None,
        per_layer_env: str | None = None,
        moe_mask: tuple[bool, ...] = layer_is_moe,
    ) -> tuple[int, ...]:
        if frac_env is None:
            monkeypatch.delenv("HALO_AUTO_GC_FRACTIONAL", raising=False)
        else:
            monkeypatch.setenv("HALO_AUTO_GC_FRACTIONAL", frac_env)
        if per_layer_env is None:
            monkeypatch.delenv("HALO_AUTO_GC_PER_LAYER", raising=False)
        else:
            monkeypatch.setenv("HALO_AUTO_GC_PER_LAYER", per_layer_env)
        ctx = PlanContext(
            num_layers=24,
            gradient_checkpointing=True,
            every_n_layers_configured=False,
            offload=False,
            pp_size=1,
            torch_compile=False,
            trains_on_generated_rollouts=False,
            auto_find_batch_size=False,
            packed_rows=True,
            multimodal_rows=False,
            ep_group_size=ep_group_size,
            looped_layers=False,
            layer_is_moe=moe_mask,
            fingerprint={"ep": ep_group_size},
        )
        cb = gcp_cb.GradientCheckpointingPlanCallback(ctx, total_device_bytes=96 * gib)
        cb._probe = _FakeProbe()
        model = _DummyModel(24)
        cb.on_step_end(
            SimpleNamespace(output_dir=str(tmp_path / f"ep{ep_group_size}")),
            SimpleNamespace(global_step=2),
            None,
            model=model,
        )
        assert cb.plan is not None
        assert cb.plan.every_n_layers == 1
        return cb.plan.unchecked_layers

    # EP2: default-on fractional GC unchecks deterministic layers first.
    ep2_unchecked = _run(2, None)
    assert len(ep2_unchecked) > 0
    assert all(not layer_is_moe[i] for i in ep2_unchecked)
    # EP8: default-on fractional GC unchecks deterministic layers and NEVER MoE layers.
    ep8_unchecked = _run(8, None)
    assert len(ep8_unchecked) > 0
    assert all(not layer_is_moe[i] for i in ep8_unchecked)
    # EP8 homogeneous all-MoE model: never unchecks any MoE layer in fractional mode.
    assert _run(8, None, moe_mask=(True,) * 24) == ()
    # Explicit HALO_AUTO_GC_FRACTIONAL=0 disables fractional GC at EP8.
    assert _run(8, "0") == ()
    # Kill-switch HALO_AUTO_GC_PER_LAYER=0 restores legacy default (off for EP > 2, explicit opt-in works).
    assert _run(8, None, per_layer_env="0") == ()
    assert len(_run(8, "1", per_layer_env="0")) > 0
    monkeypatch.delenv("HALO_AUTO_GC_FRACTIONAL", raising=False)
    monkeypatch.setenv("HALO_AUTO_GC_PER_LAYER", "0")
    assert auto_gc_fractional_enabled(8) is False
    monkeypatch.delenv("HALO_AUTO_GC_PER_LAYER", raising=False)
    assert auto_gc_fractional_enabled(8) is True


def _nemotron_52l_layout() -> tuple[tuple[str, ...], tuple[bool, ...]]:
    """52-layer Nemotron-3.5-Lightning layout: 23 Mamba-2 (M), 23 MoE (E), 6 Attention (*)."""
    types: list[str] = []
    for block in range(6):
        types.extend(["M", "E"] * (4 if block < 5 else 3) + ["*"])
    assert len(types) == 52 and types.count("M") == 23 and types.count("E") == 23 and types.count("*") == 6
    return tuple(types), tuple(t == "E" for t in types)


def _inkling_24l_profile() -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Inkling-2-Mini 24 physical layers / 48 passes with PROF 4096x7 memsnap per-layer GiB."""
    passes = (1,) * 6 + (3,) * 12 + (1,) * 6
    # Recorded from profiles/b200-1gpu/inkling/4096x7/head/memsnap/mem_snapshot.pickle.gz:
    # outer sliding 4.1735 GiB, outer full 5.029 GiB, looped sliding 17.200 GiB, looped full 19.027 GiB.
    per_layer_28k = tuple(
        (5.029 if i % 6 == 5 else 4.1735) if passes[i] == 1 else (19.027 if i % 6 == 5 else 17.200) for i in range(24)
    )
    return passes, per_layer_28k


def _simulate_plan_decision(
    step: StepMemory,
    total_bytes: int,
    ep_group_size: int,
    *,
    num_layers: int,
    layer_passes: tuple[int, ...] = (),
    layer_is_moe: tuple[bool, ...] = (),
) -> tuple[int, tuple[int, ...], int, int]:
    """Run the production planner decision sequence."""
    budget = plan_budget_bytes(step, total_bytes, ep_group_size)
    every_n, unchecked, predicted = resolve_plan_policy(
        step,
        num_layers,
        budget,
        layer_passes=layer_passes,
        layer_is_moe=layer_is_moe,
        ep_group_size=ep_group_size,
    )
    return every_n, unchecked, predicted, budget


@pytest.mark.parametrize("total_gib", [178.35, 94.5, 79.2], ids=["B200_180GB", "SM120_96GB", "H100_80GB"])
def test_offline_nemotron_52l_ep8_memsnap_plans_and_margins(monkeypatch, total_gib):
    """Feed recorded PROF memsnap per-layer bytes for Nemotron 52L EP8 across 4096xN (N=1..12)."""
    monkeypatch.delenv("HALO_AUTO_GC_PER_LAYER", raising=False)
    monkeypatch.delenv("HALO_AUTO_GC_FRACTIONAL", raising=False)
    gib = 1024**3
    types, is_moe = _nemotron_52l_layout()
    total_bytes = int(total_gib * gib)
    non_torch_gib = 10.0  # CUDA ctx + 8-rank NCCL + DeepEP NVLink arena + FSDP2 conservative
    res_ratio = 1.12

    for batch in (1, 2, 3, 4, 6, 8, 10, 12):
        scale = batch / 12.0  # 4096x12 = 49,152 tokens recorded in PROF memsnap
        inp_gib = 0.246 * scale
        per_layer_gib = [{"E": 6.174, "M": 4.121, "*": 1.295}[t] * scale for t in types]
        head_pk_gib = 22.1 + (0.5 + 2.0 * scale) + 52 * inp_gib
        bwd_pk_gib = head_pk_gib + 6.67 * scale
        step = StepMemory(
            peak=int(bwd_pk_gib * gib),
            head_phase_peak=int(head_pk_gib * gib),
            backward_peak=int(bwd_pk_gib * gib),
            layer_recompute_bytes=int(max(per_layer_gib) * gib),
            layer_input_bytes=int(inp_gib * gib),
            reserved_peak=int(bwd_pk_gib * res_ratio * gib),
            non_torch_bytes=int(non_torch_gib * gib),
            layer_recompute_bytes_per_layer=tuple(int(x * gib) for x in per_layer_gib),
        )
        every_n, unchecked, predicted, budget = _simulate_plan_decision(
            step, total_bytes, ep_group_size=8, num_layers=52, layer_is_moe=is_moe
        )
        # Never uncheckpoint MoE layers in fractional mode on EP8.
        assert all(not is_moe[i] for i in unchecked), (total_gib, batch, unchecked)
        # Physical margin must remain >= 10 GiB whenever fully-checkpointed base fits with >= 10 GiB.
        phys_used_gib = (predicted / gib) * res_ratio + non_torch_gib
        margin_gib = total_gib - phys_used_gib
        assert margin_gib >= 10.0, f"{total_gib}GiB 4096x{batch}: margin={margin_gib:.2f} GiB"
        # Explicit integer-policy check on B200: 4096x1..4 fit every_0 (all 23 MoE unchecked, as before);
        # 4096x6..12 do not fit every_0 and switch to deterministic-only fractional (0 MoE unchecked).
        if total_gib == 178.35:
            if batch in (1, 2, 3, 4):
                assert every_n == CHECKPOINTING_OFF and unchecked == ()
            else:
                assert every_n == 1 and len(unchecked) > 0
                assert all(not is_moe[i] for i in unchecked)
        # Check key 4096x12 behavior on B200: uncheckpoints all 6 Attn + >=14 Mamba, 0 MoE, >=40 GiB margin.
        if total_gib == 178.35 and batch == 12:
            assert every_n == 1
            n_attn = sum(1 for i in unchecked if types[i] == "*")
            n_mamba = sum(1 for i in unchecked if types[i] == "M")
            assert n_attn == 6 and n_mamba >= 14 and len(unchecked) == n_attn + n_mamba
            assert margin_gib >= 40.0
        # At 4096x6 (24k) on B200, mixed-MoE rule avoids every_3 (which would expose 15 MoE layers) and picks 29 deterministic.
        if total_gib == 178.35 and batch == 6:
            assert every_n == 1 and len(unchecked) == 29
            assert all(not is_moe[i] for i in unchecked)


@pytest.mark.parametrize(
    "total_gib",
    [268.0, 178.35, 139.7, 94.5, 79.2],
    ids=["B300_288GB", "B200_180GB", "H200_141GB", "SM120_96GB", "H100_80GB"],
)
def test_offline_inkling_mini_all_9_kit_points_plans_and_margins(monkeypatch, total_gib):
    """Feed recorded PROF memsnap per-layer bytes for Inkling-2-Mini across all 9 scored kit points + 18k hidden point."""
    monkeypatch.delenv("HALO_AUTO_GC_PER_LAYER", raising=False)
    monkeypatch.delenv("HALO_AUTO_GC_FRACTIONAL", raising=False)
    gib = 1024**3
    passes, per_layer_28k = _inkling_24l_profile()
    total_bytes = int(total_gib * gib)
    non_torch_gib = 2.2
    res_ratio = 1.005
    kit_points = [
        ("1024x1", 1),
        ("2048x1", 2),
        ("4096x1", 4),
        ("8192x1", 8),
        ("1024x16", 16),
        ("16384x1", 16),
        ("2048x9", 18),  # hidden worst-margin point identified in C2 review (~18k tokens)
        ("2048x12", 24),
        ("8192x3", 24),
        ("4096x7", 28),
    ]

    for point, tok_k in kit_points:
        scale = tok_k / 28.0
        fc_peak_gib = 50.21 + 1.4863 * tok_k
        if fc_peak_gib * res_ratio + non_torch_gib > total_gib:
            continue  # Base itself OOMs at this point on smaller GPU (skipped by kit).
        inp_gib = 0.12305 * scale
        per_layer_gib = [c * scale for c in per_layer_28k]
        step = StepMemory(
            peak=int(fc_peak_gib * gib),
            head_phase_peak=int(fc_peak_gib * gib),
            backward_peak=int(fc_peak_gib * gib),
            layer_recompute_bytes=int(6.999 * scale * gib),
            layer_input_bytes=int(inp_gib * gib),
            reserved_peak=int(fc_peak_gib * res_ratio * gib),
            non_torch_bytes=int(non_torch_gib * gib),
            layer_recompute_bytes_per_layer=tuple(int(x * gib) for x in per_layer_gib),
        )
        every_n, unchecked, predicted, budget = _simulate_plan_decision(
            step, total_bytes, ep_group_size=1, num_layers=24, layer_passes=passes, layer_is_moe=(True,) * 24
        )
        unchecked_set = (
            set(unchecked) if unchecked else {i for i in range(24) if every_n == CHECKPOINTING_OFF or i % every_n != 0}
        )
        # Verify >= 10 GiB physical margin even under +7% prediction drift (exceeding the +4.5% PROF 4096x7 calibration).
        extra_gib = sum(max(0.0, per_layer_gib[i] - passes[i] * inp_gib) for i in unchecked_set)
        for drift in (0.045, 0.07):
            true_alloc_gib = fc_peak_gib + extra_gib * (1.0 + drift)
            phys_used_gib = true_alloc_gib * res_ratio + non_torch_gib
            margin_gib = total_gib - phys_used_gib
            if unchecked_set:
                assert margin_gib >= 10.0, f"{total_gib}GiB {point} (drift={drift:.1%}): margin={margin_gib:.2f} GiB"
                assert predicted <= budget
        # Verify concrete improvements on B200 vs old scalar 85% planner under the 0.90 / 16 GiB dense budget.
        if total_gib == 178.35:
            unchecked_passes = sum(passes[i] for i in unchecked_set)
            if point == "8192x1":
                assert every_n == CHECKPOINTING_OFF and unchecked_passes == 48
            elif point in ("1024x16", "16384x1"):
                assert unchecked_passes >= 24  # old was 19/48
            elif point == "2048x9":
                assert unchecked_passes >= 21
            elif point in ("2048x12", "8192x3"):
                assert unchecked_passes >= 15  # old was 10/48
            elif point == "4096x7":
                assert unchecked_passes >= 12  # old was 8/48


def test_ep_moe_equalization_and_ep8_integer_policy(monkeypatch):
    """On EP > 1, MoE layers equalize to the max MoE cost (no lightest-first skew bias), while EP8 integer every_0
    still runs when it fits and EP8 fractional never picks MoE."""
    monkeypatch.delenv("HALO_AUTO_GC_PER_LAYER", raising=False)
    monkeypatch.delenv("HALO_AUTO_GC_FRACTIONAL", raising=False)
    # 8-layer homogeneous all-MoE model with skewed step-2 per-layer readings (layer 0 light, layer 7 heavy).
    per_layer = (100, 110, 120, 130, 140, 150, 160, 200)
    step = StepMemory(
        peak=1000,
        head_phase_peak=1000,
        backward_peak=1000,
        layer_recompute_bytes=200,
        layer_input_bytes=10,
        reserved_peak=1000,
        non_torch_bytes=0,
        layer_recompute_bytes_per_layer=per_layer,
    )
    # EP2: all MoE layers equalize to 200 (extra=190); budget 1600 -> headroom 600 -> 3 evenly spaced layers (0, 2, 5),
    # NOT the 4 lightest layers (0, 1, 2, 3) that would regress under next-step routing skew.
    ep2_n, ep2_unchk, ep2_pred = resolve_plan_policy(step, 8, 1600, layer_is_moe=(True,) * 8, ep_group_size=2)
    assert ep2_n == 1 and ep2_unchk == (0, 2, 5) and ep2_pred == 1570
    # EP8: same tight budget -> fractional excludes MoE, returning pure every_1 (no MoE unchecked).
    ep8_tight_n, ep8_tight_unchk, _ = resolve_plan_policy(step, 8, 1600, layer_is_moe=(True,) * 8, ep_group_size=8)
    assert ep8_tight_n == 1 and ep8_tight_unchk == ()
    # EP8 mid budget: integer every_2 fits (1000 + 4*190 = 1760 <= 1800); fractional yields no non-MoE layers,
    # so integer every_2 is kept (as before C2).
    ep8_mid_n, ep8_mid_unchk, ep8_mid_pred = resolve_plan_policy(
        step, 8, 1800, layer_is_moe=(True,) * 8, ep_group_size=8
    )
    assert ep8_mid_n == 2 and ep8_mid_unchk == () and ep8_mid_pred == 1760
    # EP8 roomy budget: integer every_0 fits (1000 + 8*190 = 2520 <= 2600) and IS selected.
    ep8_roomy_n, ep8_roomy_unchk, ep8_roomy_pred = resolve_plan_policy(
        step, 8, 2600, layer_is_moe=(True,) * 8, ep_group_size=8
    )
    assert ep8_roomy_n == CHECKPOINTING_OFF and ep8_roomy_unchk == () and ep8_roomy_pred == 2520


def test_kill_switch_matches_golden_pre_c2_plans(monkeypatch):
    """HALO_AUTO_GC_PER_LAYER=0 pins exact pre-C2 budgets, policies and fractional layer picks across diverse inputs."""
    monkeypatch.setenv("HALO_AUTO_GC_PER_LAYER", "0")
    monkeypatch.delenv("HALO_AUTO_GC_FRACTIONAL", raising=False)
    gib = 1024**3

    # Case 1: Inkling 24L/48p at 4096x7 on 178.35 GiB B200 -> pre-C2 85% budget, scalar max 6.999 GiB, Halton 4 layers (0,6,12,18).
    passes, per_layer_28k = _inkling_24l_profile()
    ink_step = StepMemory(
        peak=int(91.83 * gib),
        head_phase_peak=int(91.83 * gib),
        backward_peak=int(91.83 * gib),
        layer_recompute_bytes=int(6.999 * gib),
        layer_input_bytes=int(0.12305 * gib),
        reserved_peak=int(92.22 * gib),
        non_torch_bytes=int(2.2 * gib),
        layer_recompute_bytes_per_layer=tuple(int(c * gib) for c in per_layer_28k),
    )
    ink_budget = plan_budget_bytes(ink_step, int(178.35 * gib), ep_group_size=1)
    assert ink_budget == (int(int(178.35 * gib) * 0.85) - int(2.2 * gib)) * ink_step.peak // ink_step.reserved_peak
    ink_n, ink_unchk, _ = resolve_plan_policy(ink_step, 24, ink_budget, layer_passes=passes, ep_group_size=1)
    assert ink_n == 1 and ink_unchk == (0, 6, 12, 18)

    # Case 2: Nemotron 52L EP8 at 4096x12 on 178.35 GiB B200 -> pre-C2 rejects every_2 and disables fractional at EP8 -> every_1 ().
    types, is_moe = _nemotron_52l_layout()
    nem_per_layer = tuple(int({"E": 6.174, "M": 4.121, "*": 1.295}[t] * gib) for t in types)
    nem_step = StepMemory(
        peak=int(44.0 * gib),
        head_phase_peak=int(37.4 * gib),
        backward_peak=int(44.0 * gib),
        layer_recompute_bytes=int(6.174 * gib),
        layer_input_bytes=int(0.246 * gib),
        reserved_peak=int(49.28 * gib),
        non_torch_bytes=int(10.0 * gib),
        layer_recompute_bytes_per_layer=nem_per_layer,
    )
    nem_budget = plan_budget_bytes(nem_step, int(178.35 * gib), ep_group_size=8)
    assert nem_budget == (int(int(178.35 * gib) * 0.75) - int(10.0 * gib)) * nem_step.peak // nem_step.reserved_peak
    nem_n, nem_unchk, nem_pred = resolve_plan_policy(nem_step, 52, nem_budget, layer_is_moe=is_moe, ep_group_size=8)
    assert nem_n == 1 and nem_unchk == () and nem_pred == nem_step.peak

    # Case 3: Uniform EP2 fractional -> pre-C2 evenly spaced layers (0, 2, 5) out of 8.
    uni_step = StepMemory(
        peak=1000,
        head_phase_peak=1000,
        backward_peak=950,
        layer_recompute_bytes=210,
        layer_input_bytes=10,
        reserved_peak=1000,
        non_torch_bytes=0,
        layer_recompute_bytes_per_layer=(100, 120, 140, 160, 180, 190, 200, 210),
    )
    uni_n, uni_unchk, uni_pred = resolve_plan_policy(uni_step, 8, 1650, layer_is_moe=(True,) * 8, ep_group_size=2)
    assert uni_n == 1 and uni_unchk == (0, 2, 5) and uni_pred == 1600


def test_step_memory_probe_records_per_layer_bytes_across_heterogeneous_layers_and_grad_accum():
    """StepMemoryProbe captures distinct per-layer deltas and takes max across grad-accum microbatches."""
    cur_bytes = [0]
    peak_bytes = [0]

    def alloc(n: int) -> None:
        cur_bytes[0] += n
        peak_bytes[0] = max(peak_bytes[0], cur_bytes[0])

    def reset_peak() -> None:
        peak_bytes[0] = cur_bytes[0]

    class _HetLayer(GradientCheckpointingLayer):
        def __init__(self, cost: int):
            super().__init__()
            self.cost = cost
            self.gradient_checkpointing = True
            self._gradient_checkpointing_func = lambda fn, *a, **kw: fn(*a, **kw)

        def forward(self, x):
            alloc(self.cost)
            return x

    class _HetModel(torch.nn.Module):
        def __init__(self, costs: list[int]):
            super().__init__()
            self.layers = torch.nn.ModuleList([_HetLayer(c) for c in costs])

    model = _HetModel([1000, 4000, 6000, 1000])
    reader = MemoryReader(lambda: cur_bytes[0], lambda: peak_bytes[0], lambda: peak_bytes[0], reset_peak, lambda: 0)
    probe = StepMemoryProbe(model, reader)
    x = torch.zeros(16, dtype=torch.float32)  # 64 B input

    # Simulate 2 microbatches: second microbatch has a heavier MoE spike on layer 2.
    in_bwd = [False]
    orig_in_bwd = gcp_cb.in_backward_pass
    gcp_cb.in_backward_pass = lambda: in_bwd[0]
    try:
        for _micro, extra_l2 in ((0, 0), (1, 500)):
            in_bwd[0] = False
            for layer in model.layers:
                layer(x)
            in_bwd[0] = True
            model.layers[2].cost = 6000 + extra_l2
            for layer in reversed(model.layers):
                layer(x)
        probe.mark_backward_end()
        reading = probe.close()
    finally:
        gcp_cb.in_backward_pass = orig_in_bwd

    assert reading is not None
    assert reading.layer_recompute_bytes == 6500
    assert reading.layer_recompute_bytes_per_layer == (1000, 4000, 6500, 1000)
    assert reading.layer_input_bytes == 64
    # Per-layer predict_peak adds exact per-layer extras (1000+4000+6500+1000 - 4*64 = 12244) minus min recompute (1000),
    # far tighter than legacy scalar 4 * (6500 - 64) - 6500 = 19244.
    assert predict_peak(reading, 4, CHECKPOINTING_OFF) - reading.backward_peak == 12244 - 1000


def test_step_memory_probe_view_and_negative_per_pass_clamp():
    # F-19: sliced view into a large backing buffer must report the slice size, not the full storage.
    backing = torch.empty(1024 * 1024, dtype=torch.float32)  # 4 MiB storage
    view = backing[:16]  # 64 B view
    model = _DummyModel(1)
    model.layers[0]._gradient_checkpointing_func = lambda fn, *a, **kw: fn(*a, **kw)
    reader = MemoryReader(lambda: 0, lambda: 0, lambda: 0, lambda: None, lambda: 0)
    probe = StepMemoryProbe(model, reader)
    try:
        model.layers[0](view)
        assert probe._layer_input == 64
    finally:
        probe.close()

    # Negative (layer_recompute_bytes - layer_input_bytes) must clamp to 0 rather than reducing predicted peak.
    step = StepMemory(
        peak=1000,
        head_phase_peak=1000,
        backward_peak=900,
        layer_recompute_bytes=50,
        layer_input_bytes=200,
        reserved_peak=1000,
        non_torch_bytes=0,
    )
    assert predict_peak(step, 8, 2) >= step.peak


def test_auto_gc_plan_runs_below_75_gib(monkeypatch, tmp_path):
    model = _DummyModel(4)
    model.config = SimpleNamespace(
        get_text_config=lambda: SimpleNamespace(model_type="qwen3", hidden_size=128, vocab_size=1024),
        _attn_implementation="sdpa",
    )
    training_config = SimpleNamespace(
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={},
        torch_compile=False,
        auto_find_batch_size=False,
        max_length=512,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        output_dir=str(tmp_path),
    )
    trainer_cls = SimpleNamespace(SYNCS_TO_EXTERNAL_GENERATOR=False)
    monkeypatch.setenv("HALO_AUTO_GC_PLAN", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx: SimpleNamespace(total_memory=32 * 1024**3))
    monkeypatch.setattr(gcp_cb, "detect_gpu_model", lambda: "RTX 5090")
    cb = gcp_cb.maybe_build_auto_gradient_checkpointing_plan_callback(
        training_config, model, ParallelismConfig(), trainer_cls, packed_rows=True, multimodal_rows=False
    )
    assert cb is not None
    assert cb.total_device_bytes == 32 * 1024**3


def test_per_pass_unchecked_selection_policy_and_apply(monkeypatch):
    gib = 1024**3
    monkeypatch.setenv("HALO_AUTO_GC_PER_LAYER", "1")
    monkeypatch.setenv("HALO_AUTO_GC_PER_PASS", "1")
    monkeypatch.setenv("HALO_AUTO_GC_FRACTIONAL", "1")
    # 8-layer looped model (2 outer + 4x3-pass loop + 2 outer = 16 passes): Pass-0 is ~2 GiB, Pass-1/2 ~3.5 GiB.
    layer_passes = (1, 1, 3, 3, 3, 3, 1, 1)
    pass_costs = (
        int(2.1 * gib),
        int(2.1 * gib),
        int(2.0 * gib),
        int(3.5 * gib),
        int(3.5 * gib),
        int(2.0 * gib),
        int(3.5 * gib),
        int(3.5 * gib),
        int(2.0 * gib),
        int(3.5 * gib),
        int(3.5 * gib),
        int(2.0 * gib),
        int(3.5 * gib),
        int(3.5 * gib),
        int(2.1 * gib),
        int(2.1 * gib),
    )
    per_layer = (
        int(2.1 * gib),
        int(2.1 * gib),
        int(9.0 * gib),
        int(9.0 * gib),
        int(9.0 * gib),
        int(9.0 * gib),
        int(2.1 * gib),
        int(2.1 * gib),
    )
    step = StepMemory(
        peak=int(12.0 * gib),
        head_phase_peak=int(12.0 * gib),
        backward_peak=int(11.5 * gib),
        layer_recompute_bytes=int(3.5 * gib),
        layer_input_bytes=int(0.1 * gib),
        reserved_peak=int(12.2 * gib),
        non_torch_bytes=int(1.0 * gib),
        layer_recompute_bytes_per_layer=per_layer,
        pass_recompute_bytes=pass_costs,
    )
    # +14 GiB headroom: physical-layer can only uncheck the 4 outer layers (4 passes = 8 GiB, can't afford a 9 GiB
    # 3-pass looped layer), whereas per-pass can uncheck 4 Pass-0s + 3 outer layers = 7 passes (~13.6 GiB).
    budget = int(26.0 * gib)
    pp_unchecked, pp_pred = resolve_per_pass_unchecked(step, 8, budget, layer_passes)
    assert len(pp_unchecked) == 7
    assert pp_pred <= budget
    assert all(pass_idx == 0 for _, pass_idx in pp_unchecked)

    every_n, unchecked_layers, unchecked_passes, pred = resolve_plan_policy_per_pass(
        step, 8, budget, layer_passes=layer_passes
    )
    assert every_n == 1
    assert unchecked_layers == ()
    assert unchecked_passes == pp_unchecked
    assert pred == pp_pred

    # Applying unchecked_passes clears checkpointing on 1-pass unchecked layers and annotates looped layers.
    model = _DummyModel(8)
    ckpt_count = apply_checkpointing_policy(model, 1, unchecked_passes=unchecked_passes, layer_passes=layer_passes)
    assert ckpt_count == 5  # 4 looped layers (partially unchecked) + 1 remaining outer layer
    for li in (2, 3, 4, 5):
        assert model.layers[li].gradient_checkpointing is True
        assert getattr(model.layers[li], "_halo_unchecked_passes", None) == frozenset({0})

    # Kill-switch disables per-pass relaxation and falls back to physical-layer selection (4 outer layers).
    monkeypatch.setenv("HALO_AUTO_GC_PER_PASS", "0")
    _, ul_off, up_off, _ = resolve_plan_policy_per_pass(step, 8, budget, layer_passes=layer_passes)
    assert up_off == ()
    assert len(ul_off) == 4


def test_per_pass_moe_equalization_and_ep_gt_2(monkeypatch):
    gib = 1024**3
    monkeypatch.setenv("HALO_AUTO_GC_PER_LAYER", "1")
    monkeypatch.setenv("HALO_AUTO_GC_PER_PASS", "1")
    monkeypatch.setenv("HALO_AUTO_GC_FRACTIONAL", "1")
    # 4 layers: layer 0 dense (1 pass), layers 1..2 looped MoE (2 passes each), layer 3 dense (1 pass).
    layer_passes = (1, 2, 2, 1)
    layer_is_moe = (False, True, True, False)
    # Layer 1 Pass-0 looks cheap (1.0 GiB), Layer 2 Pass-0 is heavy (2.5 GiB) -> EP=2 must equalize both to 2.5 GiB.
    pass_costs = (
        int(1.2 * gib),
        int(1.0 * gib),
        int(4.0 * gib),
        int(2.5 * gib),
        int(4.0 * gib),
        int(1.2 * gib),
    )
    per_layer = (int(1.2 * gib), int(5.0 * gib), int(6.5 * gib), int(1.2 * gib))
    step = StepMemory(
        peak=int(10.0 * gib),
        head_phase_peak=int(10.0 * gib),
        backward_peak=int(9.5 * gib),
        layer_recompute_bytes=int(4.0 * gib),
        layer_input_bytes=0,
        reserved_peak=int(10.0 * gib),
        non_torch_bytes=0,
        layer_recompute_bytes_per_layer=per_layer,
        pass_recompute_bytes=pass_costs,
    )
    # Budget +4.9 GiB: both dense layers (2.4 GiB) + one equalized MoE Pass-0 (2.5 GiB) = 4.9 GiB; NOT two MoE Pass-0s.
    chosen_ep2, pred_ep2 = resolve_per_pass_unchecked(
        step, 4, int(14.9 * gib), layer_passes, layer_is_moe=layer_is_moe, ep_group_size=2
    )
    assert (0, 0) in chosen_ep2 and (3, 0) in chosen_ep2
    assert sum(1 for li, _ in chosen_ep2 if layer_is_moe[li]) == 1
    assert pred_ep2 == step.peak + 2 * int(1.2 * gib) + int(2.5 * gib)

    # EP=4 excludes MoE passes completely, leaving only the 2 dense outer passes.
    chosen_ep4, pred_ep4 = resolve_per_pass_unchecked(
        step, 4, int(20.0 * gib), layer_passes, layer_is_moe=layer_is_moe, ep_group_size=4
    )
    assert chosen_ep4 == ((0, 0), (3, 0))
    assert pred_ep4 == step.peak + 2 * int(1.2 * gib)


def test_per_pass_length_mismatch_fallback_and_version(monkeypatch, tmp_path):
    gib = 1024**3
    monkeypatch.setenv("HALO_AUTO_GC_PER_LAYER", "1")
    monkeypatch.setenv("HALO_AUTO_GC_PER_PASS", "1")
    monkeypatch.setenv("HALO_AUTO_GC_FRACTIONAL", "1")
    layer_passes = (1, 3, 3, 1)
    # Deliberately wrong pass_recompute_bytes length (16 instead of 8).
    step = StepMemory(
        peak=int(10.0 * gib),
        head_phase_peak=int(10.0 * gib),
        backward_peak=int(9.5 * gib),
        layer_recompute_bytes=int(2.0 * gib),
        layer_input_bytes=0,
        reserved_peak=int(10.0 * gib),
        non_torch_bytes=0,
        layer_recompute_bytes_per_layer=(int(1.0 * gib), int(6.0 * gib), int(6.0 * gib), int(1.0 * gib)),
        pass_recompute_bytes=(int(1.0 * gib),) * 16,
    )
    pp_unchecked, pp_pred = resolve_per_pass_unchecked(step, 4, int(14.0 * gib), layer_passes)
    assert pp_unchecked == ()
    assert pp_pred == step.peak

    # Callback must log per_pass="fallback" on length mismatch instead of failing silently.
    model = _DummyModel(4)
    ctx = PlanContext(
        num_layers=4,
        gradient_checkpointing=True,
        every_n_layers_configured=False,
        offload=False,
        pp_size=1,
        torch_compile=False,
        trains_on_generated_rollouts=False,
        auto_find_batch_size=False,
        packed_rows=True,
        multimodal_rows=False,
        ep_group_size=1,
        looped_layers=True,
        layer_passes=layer_passes,
        layer_is_moe=(False, False, False, False),
        fingerprint={"num_layers": 4},
    )
    cb = gcp_cb.GradientCheckpointingPlanCallback(ctx, total_device_bytes=int(32.0 * gib))
    cb._probe = SimpleNamespace(close=lambda: step)
    reported = []
    monkeypatch.setattr(gcp_cb, "report_backend", lambda *a, **kw: reported.append((a, kw)))
    cb.on_step_end(SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=2), None, model=model)
    assert len(reported) == 1
    assert reported[0][1]["per_pass"] == "fallback"

    # m3: RUN_PLAN_VERSION bumped to 2 so v1 records with no unchecked_passes schema set floor 0.
    assert RUN_PLAN_VERSION == 2
    assert GradientCheckpointingPlan(every_n_layers=1, fingerprint={}).version == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
