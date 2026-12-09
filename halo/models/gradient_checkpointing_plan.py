"""The gradient-checkpointing plan: which text decoder layers a run checkpoints, chosen from one fully checkpointed
step. Policies replay the same forward, so losses and gradients match full checkpointing on deterministic kernels."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag, env_str
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 2
CHECKPOINTING_OFF = 0
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed.
DENSE_BUDGET_FRACTION = 0.85
DENSE_PER_LAYER_BUDGET_FRACTION = 0.90
# Keep at least 16 GiB raw headroom on dense runs so physical margin stays >=10 GiB even under >=7% prediction drift.
DENSE_MIN_FREE_BYTES = 16 * 2**30
EP_BUDGET_FRACTION = 0.75
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off (with gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)


def auto_gc_plan_enabled() -> bool:
    """Whether eligible CUDA runs auto-plan gradient checkpointing when ``gradient_checkpointing_plan`` is unset."""
    return env_flag("HALO_AUTO_GC_PLAN", True)


def auto_gc_per_layer_enabled() -> bool:
    """Whether per-layer activation sizing, dense headroom scaling and EP>2 deterministic fractional GC are enabled."""
    return env_flag("HALO_AUTO_GC_PER_LAYER", True)


def auto_gc_per_pass_enabled() -> bool:
    """Whether looped models (Inkling-2-Mini) size and relax gradient checkpointing at per-pass granularity."""
    return env_flag("HALO_AUTO_GC_PER_PASS", True)


def auto_gc_fractional_setting() -> bool | None:
    """Resolved ``HALO_AUTO_GC_FRACTIONAL`` override for rank-uniform checks, or ``None`` when using the default."""
    raw = env_str("HALO_AUTO_GC_FRACTIONAL")
    if raw is None or not raw.strip():
        return None
    return env_flag("HALO_AUTO_GC_FRACTIONAL")


def auto_gc_fractional_enabled(ep_group_size: int) -> bool:
    """Whether fractional checkpoint relaxation is enabled for ``ep_group_size`` (default on for all EP sizes under
    per-layer planning, or ``<= 2`` under legacy ``HALO_AUTO_GC_PER_LAYER=0``)."""
    default = True if auto_gc_per_layer_enabled() else ep_group_size <= 2
    return env_flag("HALO_AUTO_GC_FRACTIONAL", default)


@dataclass(frozen=True)
class StepMemory:
    """Bytes. ``head_phase_peak`` is the peak before the first backward recompute, ``backward_peak`` before the
    optimizer step; ``layer_recompute_bytes`` is the max single-call recompute delta, ``layer_recompute_bytes_per_layer``
    is each physical layer's total recompute delta across its passes in one microbatch, and ``non_torch_bytes`` the
    memory outside the allocator (CUDA context, DeepEP and NCCL buffers)."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    layer_recompute_bytes: int
    layer_input_bytes: int
    reserved_peak: int
    non_torch_bytes: int
    layer_recompute_bytes_per_layer: tuple[int, ...] = ()
    pass_recompute_bytes: tuple[int, ...] = ()


@dataclass(frozen=True)
class PlanContext:
    """The rank-uniform facts the refusal rules read, and the fingerprint a recorded plan is valid for."""

    num_layers: int
    gradient_checkpointing: bool
    every_n_layers_configured: bool
    offload: bool
    pp_size: int
    torch_compile: bool
    trains_on_generated_rollouts: bool
    auto_find_batch_size: bool
    packed_rows: bool
    multimodal_rows: bool
    ep_group_size: int
    looped_layers: bool
    layer_passes: tuple[int, ...] = ()
    layer_is_moe: tuple[bool, ...] = ()
    fingerprint: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GradientCheckpointingPlan:
    every_n_layers: int
    fingerprint: dict[str, Any]
    finished: bool = False
    version: int = RUN_PLAN_VERSION
    unchecked_layers: tuple[int, ...] = ()
    unchecked_passes: tuple[tuple[int, int], ...] = ()


def refusal_reasons(ctx: PlanContext) -> list[str]:
    reasons = []
    if not ctx.gradient_checkpointing:
        reasons.append("gradient_checkpointing is off: there is no recompute to relax")
    if ctx.num_layers == 0:
        reasons.append(
            "the text decoder layers are not GradientCheckpointingLayer (the model checkpoints at the model level), "
            "so no per-layer policy applies"
        )
    if ctx.every_n_layers_configured:
        reasons.append("gradient_checkpointing_kwargs sets every_n_layers: an explicit policy is never overridden")
    if ctx.offload:
        reasons.append("activation offload holds the checkpoints on the host, so device readings do not price them")
    if ctx.pp_size > 1:
        reasons.append(
            "pipeline parallelism: a stage holds one activation set per in-flight microbatch, so one step's "
            "reading prices no schedule position, and the stage builder owns its checkpointing"
        )
    if ctx.torch_compile:
        reasons.append("torch_compile: flipping a layer's checkpointing retraces its graph on every rank")
    if ctx.trains_on_generated_rollouts:
        reasons.append(
            "the trainer re-enables checkpointing around each generation (TRL), which resets every layer's flag"
        )
    if ctx.auto_find_batch_size:
        reasons.append(
            "auto_find_batch_size answers an OOM by halving the batch mid-run, under a plan measured for the full one"
        )
    if not ctx.packed_rows:
        reasons.append(
            "the collator does not pack the rows, so micro-batches vary in token count and the measured step need "
            "not be the largest (SFT packs them under packing: true or from a corpus pre-processed packed)"
        )
    if ctx.multimodal_rows:
        reasons.append("multimodal rows: vision activations do not scale with the measured text shape")
    if ctx.looped_layers and len(ctx.layer_passes) != ctx.num_layers:
        reasons.append(
            "the model loops some of its layers (Inkling-2-Mini): an unchecked looped layer keeps one activation set "
            "per pass, where the plan prices one per layer"
        )
    return reasons


def reject_unplannable_run(ctx: PlanContext) -> None:
    reasons = refusal_reasons(ctx)
    if reasons:
        raise ValueError(
            f"gradient_checkpointing_plan: auto is refused for this run: {'; '.join(reasons)}. {PLAN_OFF_REMEDY}, "
            "or change what a reason names."
        )


def checkpointed_layer_count(num_layers: int, every_n_layers: int) -> int:
    """Under transformers' ``index % k == 0`` rule; 0 for off."""
    if every_n_layers == CHECKPOINTING_OFF:
        return 0
    return -(-num_layers // every_n_layers)


def _layer_extra_bytes(step: StepMemory, num_layers: int, layer_passes: tuple[int, ...] = ()) -> tuple[int, ...]:
    """Extra activation bytes kept when each physical layer ``i`` is uncheckpointed."""
    passes = layer_passes if len(layer_passes) == num_layers else (1,) * num_layers
    if auto_gc_per_layer_enabled() and len(step.layer_recompute_bytes_per_layer) == num_layers:
        return tuple(
            max(0, step.layer_recompute_bytes_per_layer[i] - passes[i] * step.layer_input_bytes)
            for i in range(num_layers)
        )
    per_pass = max(0, step.layer_recompute_bytes - step.layer_input_bytes)
    return tuple(passes[i] * per_pass for i in range(num_layers))


def predict_peak(step: StepMemory, num_layers: int, every_n_layers: int, layer_passes: tuple[int, ...] = ()) -> int:
    """A layer that stops being checkpointed holds its recompute delta minus checkpoint inputs through the forward and
    the backward, and with no layer checkpointed the backward loses its recompute; the optimizer phase, after the
    activations are freed, is the same under every policy."""
    checkpointed = checkpointed_layer_count(num_layers, every_n_layers)
    extras = _layer_extra_bytes(step, num_layers, layer_passes)
    extra = sum(extras[i] for i in range(num_layers) if every_n_layers == CHECKPOINTING_OFF or i % every_n_layers != 0)
    head_phase = step.head_phase_peak + extra
    recompute_drop = 0
    if checkpointed == 0:
        if auto_gc_per_layer_enabled() and len(step.layer_recompute_bytes_per_layer) == num_layers:
            passes = layer_passes if len(layer_passes) == num_layers else (1,) * num_layers
            per_pass_recompute = [
                step.layer_recompute_bytes_per_layer[i] // max(passes[i], 1)
                for i in range(num_layers)
                if step.layer_recompute_bytes_per_layer[i] > 0
            ]
            recompute_drop = min(per_pass_recompute) if per_pass_recompute else step.layer_recompute_bytes
        else:
            recompute_drop = step.layer_recompute_bytes
    backward = step.backward_peak + extra - recompute_drop
    return max(head_phase, backward, step.peak)


def candidate_policies(num_layers: int) -> list[int]:
    """From least to most recompute. Every step checkpoints more layers than the last, so a restart whose floor rises
    one step (:func:`recompute_floor_index`) always moves activations into recompute."""
    policies, checkpointed = [CHECKPOINTING_OFF], 0
    for k in (8, 4, 3, 2):
        count = checkpointed_layer_count(num_layers, k)
        if k <= num_layers and count > checkpointed:
            policies.append(k)
            checkpointed = count
    return [*policies, 1]


def plan_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """The budget fraction net of the memory outside the allocator, scaled by the measured allocated-to-reserved ratio,
    since the device holds what the allocator reserves, fragmentation included."""
    if ep_group_size > 1:
        target_bytes = int(total_device_bytes * EP_BUDGET_FRACTION)
    elif auto_gc_per_layer_enabled():
        # Scale up to 90% on large-HBM GPUs while reserving at least DENSE_MIN_FREE_BYTES (16 GiB) raw headroom,
        # falling back to 85% on smaller GPUs where 15% < 16 GiB.
        target_bytes = min(
            int(total_device_bytes * DENSE_PER_LAYER_BUDGET_FRACTION),
            max(int(total_device_bytes * DENSE_BUDGET_FRACTION), total_device_bytes - DENSE_MIN_FREE_BYTES),
        )
    else:
        target_bytes = int(total_device_bytes * DENSE_BUDGET_FRACTION)
    device_share = target_bytes - step.non_torch_bytes
    return device_share * step.peak // max(step.reserved_peak, step.peak)


def resolve_policy(
    step: StepMemory,
    num_layers: int,
    budget_bytes: int,
    floor_index: int = 0,
    layer_passes: tuple[int, ...] = (),
) -> tuple[int, int]:
    """The least-recompute policy from ``floor_index`` on whose predicted peak fits, with that prediction."""
    for k in candidate_policies(num_layers)[floor_index:]:
        predicted = predict_peak(step, num_layers, k, layer_passes)
        if predicted <= budget_bytes or k == 1:
            return k, predicted
    raise AssertionError("unreachable: full checkpointing is always a candidate")


def fingerprint_mismatches(saved: dict[str, Any], live: dict[str, Any]) -> list[str]:
    return [
        f"{key}: saved={saved.get(key, '<absent>')!r} live={live.get(key, '<absent>')!r}"
        for key in sorted(set(saved) | set(live))
        if saved.get(key) != live.get(key)
    ]


def recompute_floor_index(
    record: GradientCheckpointingPlan | None, fingerprint: dict[str, Any], num_layers: int
) -> int:
    """One step more recompute than a plan the previous run ended before finishing on (an OOM, a crash or a
    preemption), so a plan never replays into the same OOM. 0 without a record for these inputs or a finished run."""
    if record is None or record.finished or fingerprint_mismatches(record.fingerprint, fingerprint):
        return 0
    policies = candidate_policies(num_layers)
    if record.every_n_layers not in policies:
        raise ValueError(
            f"The checkpointing plan record names every_n_layers={record.every_n_layers}, not one of the policies "
            f"{policies} the plan chooses from for {num_layers} layers."
        )
    return min(policies.index(record.every_n_layers) + 1, len(policies) - 1)


def plan_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    """The text decoder list, or none when its layers are not all ``GradientCheckpointingLayer``. A multimodal
    checkpoint's vision blocks keep their flags, as a text run never calls them."""
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    return layers if all(isinstance(layer, GradientCheckpointingLayer) for layer in layers) else []


def _spread_order(num_layers: int) -> list[int]:
    order: list[int] = []
    visited: set[int] = set()
    step_size = max(1, num_layers // 2)
    while len(order) < num_layers:
        for idx in range(0, num_layers, step_size):
            if idx not in visited:
                visited.add(idx)
                order.append(idx)
        step_size = max(1, step_size // 2)
    return order


def _equalize_ep_moe_recompute(
    step: StepMemory,
    num_layers: int,
    layer_is_moe: tuple[bool, ...],
    ep_group_size: int,
    layer_passes: tuple[int, ...] = (),
) -> StepMemory:
    """On EP > 1, charge every MoE layer (and pass) at the max MoE cost so step-2 routing skew never biases selection."""
    if ep_group_size <= 1 or len(layer_is_moe) != num_layers:
        return step
    passes = layer_passes if len(layer_passes) == num_layers else (1,) * num_layers
    updates: dict[str, tuple[int, ...]] = {}
    if len(step.layer_recompute_bytes_per_layer) == num_layers:
        moe_per_pass = [
            -(-step.layer_recompute_bytes_per_layer[i] // max(passes[i], 1))
            for i in range(num_layers)
            if layer_is_moe[i]
        ]
        if moe_per_pass:
            max_moe = max(moe_per_pass)
            updates["layer_recompute_bytes_per_layer"] = tuple(
                max_moe * passes[i] if layer_is_moe[i] else step.layer_recompute_bytes_per_layer[i]
                for i in range(num_layers)
            )
    if len(step.pass_recompute_bytes) == sum(passes):
        pass_meta = [(li, pi) for li, count in enumerate(passes) for pi in range(count)]
        max_by_pass: dict[int, int] = {}
        for (li, pi), val in zip(pass_meta, step.pass_recompute_bytes, strict=True):
            if layer_is_moe[li]:
                max_by_pass[pi] = max(max_by_pass.get(pi, 0), val)
        if max_by_pass:
            updates["pass_recompute_bytes"] = tuple(
                max_by_pass[pi] if layer_is_moe[li] else val
                for (li, pi), val in zip(pass_meta, step.pass_recompute_bytes, strict=True)
            )
    return replace(step, **updates) if updates else step


def _select_unchecked_slots(
    step: StepMemory,
    total_slots: int,
    budget_bytes: int,
    slots: list[tuple[Any, int, int, bool, tuple[int, ...]]],
    *,
    spread_evenly: bool = False,
    spread_order: list[int] | None = None,
) -> tuple[tuple[Any, ...], int]:
    """Select a strict subset of ``slots`` ``(slot_id, extra, passes, is_moe, tie)`` within ``budget_bytes``."""
    base_peak = max(step.head_phase_peak, step.backward_peak, step.peak)
    headroom = budget_bytes - base_peak
    if total_slots <= 1 or headroom <= 0 or not slots:
        return (), base_peak
    if (
        spread_evenly
        and len({s[1] for s in slots}) == 1
        and len({s[2] for s in slots}) == 1
        and len({s[3] for s in slots}) == 1
    ):
        unit = slots[0][1]
        k = min(len(slots), total_slots - 1, headroom // unit)
        if k <= 0:
            return (), base_peak
        chosen = tuple(sorted(slots[(j * len(slots)) // k][0] for j in range(k)))
        used_extra = k * unit
    else:
        if spread_order is not None:
            by_id = {s[0]: s for s in slots}
            ordered = [by_id[idx] for idx in spread_order if idx in by_id]
        else:
            ordered = sorted(slots, key=lambda s: (s[3], s[1] / s[2], s[1], s[4]))
        chosen_list: list[Any] = []
        used_extra = 0
        for slot_id, extra, *_ in ordered:
            if len(chosen_list) + 1 < total_slots and used_extra + extra <= headroom:
                chosen_list.append(slot_id)
                used_extra += extra
        if not chosen_list:
            return (), base_peak
        chosen = tuple(sorted(chosen_list))
    predicted = max(step.head_phase_peak + used_extra, step.backward_peak + used_extra, step.peak)
    return chosen, predicted


def resolve_fractional_unchecked_layers(
    step: StepMemory,
    num_layers: int,
    budget_bytes: int,
    layer_passes: tuple[int, ...] = (),
    *,
    layer_is_moe: tuple[bool, ...] = (),
    ep_group_size: int = 1,
) -> tuple[tuple[int, ...], int]:
    """Select a subset of layers to uncheckpoint within ``budget_bytes``, keeping at least one layer checkpointed.

    Under per-layer planning (``HALO_AUTO_GC_PER_LAYER=1``), excludes MoE layers at ``ep_group_size > 2`` and orders
    deterministic layers and lower bytes-per-pass first. Returns ``(unchecked_indices, predicted_peak)``."""
    passes = layer_passes if len(layer_passes) == num_layers else (1,) * num_layers
    per_layer = auto_gc_per_layer_enabled()
    if per_layer:
        step = _equalize_ep_moe_recompute(step, num_layers, layer_is_moe, ep_group_size, layer_passes)
    extras = _layer_extra_bytes(step, num_layers, layer_passes)
    has_moe_mask = per_layer and len(layer_is_moe) == num_layers
    slots = [
        (i, extras[i], passes[i], layer_is_moe[i] if has_moe_mask else False, (-i,))
        for i in range(num_layers)
        if passes[i] > 0 and extras[i] > 0 and not (ep_group_size > 2 and has_moe_mask and layer_is_moe[i])
    ]
    return _select_unchecked_slots(
        step,
        num_layers,
        budget_bytes,
        slots,
        spread_evenly=True,
        spread_order=None if per_layer else _spread_order(num_layers),
    )


def resolve_plan_policy(
    step: StepMemory,
    num_layers: int,
    budget_bytes: int,
    *,
    floor_index: int = 0,
    layer_passes: tuple[int, ...] = (),
    layer_is_moe: tuple[bool, ...] = (),
    ep_group_size: int = 1,
) -> tuple[int, tuple[int, ...], int]:
    """Resolve ``(every_n_layers, unchecked_layers, predicted_peak)`` including fractional relaxation.

    Fractional selection never picks MoE layers at ``ep_group_size > 2``; integer ``every_0``/``every_n`` still may
    when ``every_0`` fits or fractional relaxation yields no eligible layers."""
    per_layer = auto_gc_per_layer_enabled()
    if per_layer:
        step = _equalize_ep_moe_recompute(step, num_layers, layer_is_moe, ep_group_size, layer_passes)
    every_n, predicted = resolve_policy(step, num_layers, budget_bytes, floor_index, layer_passes)
    has_mixed_moe = (
        per_layer
        and ep_group_size > 2
        and len(layer_is_moe) == num_layers
        and any(layer_is_moe)
        and not all(layer_is_moe)
    )
    is_looped = per_layer and len(layer_passes) == num_layers and any(p > 1 for p in layer_passes)
    if (
        floor_index == 0
        and auto_gc_fractional_enabled(ep_group_size)
        and (every_n == 1 or ((has_mixed_moe or is_looped) and every_n != CHECKPOINTING_OFF))
    ):
        frac_layers, frac_predicted = resolve_fractional_unchecked_layers(
            step, num_layers, budget_bytes, layer_passes, layer_is_moe=layer_is_moe, ep_group_size=ep_group_size
        )
        if frac_layers and (
            every_n == 1
            or has_mixed_moe
            or (
                is_looped
                and sum(layer_passes[i] for i in frac_layers)
                > sum(layer_passes[i] for i in range(num_layers) if i % every_n != 0)
            )
        ):
            return 1, frac_layers, frac_predicted
    return every_n, (), predicted


def resolve_per_pass_unchecked(
    step: StepMemory,
    num_layers: int,
    budget_bytes: int,
    layer_passes: tuple[int, ...],
    *,
    layer_is_moe: tuple[bool, ...] = (),
    ep_group_size: int = 1,
) -> tuple[tuple[tuple[int, int], ...], int]:
    """Select individual ``(layer_idx, pass_idx)`` passes to uncheckpoint within ``budget_bytes`` on looped models."""
    base_peak = max(step.head_phase_peak, step.backward_peak, step.peak)
    total_passes = sum(layer_passes)
    if (
        not (auto_gc_per_pass_enabled() and auto_gc_per_layer_enabled())
        or len(layer_passes) != num_layers
        or not any(p > 1 for p in layer_passes)
        or len(step.pass_recompute_bytes) != total_passes
    ):
        return (), base_peak
    step = _equalize_ep_moe_recompute(step, num_layers, layer_is_moe, ep_group_size, layer_passes)
    has_moe_mask = len(layer_is_moe) == num_layers
    slots: list[tuple[tuple[int, int], int, int, bool, tuple[int, ...]]] = []
    offset = 0
    for layer_idx, count in enumerate(layer_passes):
        is_moe = layer_is_moe[layer_idx] if has_moe_mask else False
        for pass_idx in range(count):
            extra = max(0, step.pass_recompute_bytes[offset] - step.layer_input_bytes)
            offset += 1
            if extra > 0 and not (ep_group_size > 2 and is_moe):
                slots.append(((layer_idx, pass_idx), extra, 1, is_moe, (-layer_idx, pass_idx)))
    return _select_unchecked_slots(step, total_passes, budget_bytes, slots)


def resolve_plan_policy_per_pass(
    step: StepMemory,
    num_layers: int,
    budget_bytes: int,
    *,
    floor_index: int = 0,
    layer_passes: tuple[int, ...] = (),
    layer_is_moe: tuple[bool, ...] = (),
    ep_group_size: int = 1,
) -> tuple[int, tuple[int, ...], tuple[tuple[int, int], ...], int]:
    """Like :func:`resolve_plan_policy`, also considering per-pass relaxation on looped models when it uncheckpoints
    strictly more passes than physical-layer selection within the same ``budget_bytes``."""
    every_n, unchecked_layers, predicted = resolve_plan_policy(
        step,
        num_layers,
        budget_bytes,
        floor_index=floor_index,
        layer_passes=layer_passes,
        layer_is_moe=layer_is_moe,
        ep_group_size=ep_group_size,
    )
    if floor_index == 0 and every_n != CHECKPOINTING_OFF and auto_gc_fractional_enabled(ep_group_size):
        pp_unchecked, pp_predicted = resolve_per_pass_unchecked(
            step, num_layers, budget_bytes, layer_passes, layer_is_moe=layer_is_moe, ep_group_size=ep_group_size
        )
        if pp_unchecked:
            passes = layer_passes if len(layer_passes) == num_layers else (1,) * num_layers
            base_unchecked_passes = (
                sum(passes[i] for i in unchecked_layers)
                if unchecked_layers
                else sum(passes[i] for i in range(num_layers) if i % every_n != 0)
            )
            if len(pp_unchecked) > base_unchecked_passes:
                return 1, (), pp_unchecked, pp_predicted
    return every_n, unchecked_layers, (), predicted


def apply_checkpointing_policy(
    model: torch.nn.Module,
    every_n_layers: int,
    unchecked_layers: tuple[int, ...] = (),
    *,
    unchecked_passes: tuple[tuple[int, int], ...] = (),
    layer_passes: tuple[int, ...] = (),
) -> int:
    """Only the flags move, as ``gradient_checkpointing_disable``/``enable`` would replace the installed scoped
    checkpoint function. Returns the count checkpointed."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    for layer in layers:
        if hasattr(layer, "_halo_unchecked_passes"):
            delattr(layer, "_halo_unchecked_passes")
    if unchecked_passes:
        by_layer: dict[int, set[int]] = {}
        for layer_idx, pass_idx in unchecked_passes:
            by_layer.setdefault(layer_idx, set()).add(pass_idx)
        passes = layer_passes if len(layer_passes) == len(layers) else (1,) * len(layers)
        for index, layer in enumerate(layers):
            chosen = by_layer.get(index)
            if not chosen:
                layer.gradient_checkpointing = True
            elif len(chosen) >= passes[index]:
                layer.gradient_checkpointing = False
            else:
                layer.gradient_checkpointing = True
                layer._halo_unchecked_passes = frozenset(chosen)
    elif unchecked_layers:
        unchecked = set(unchecked_layers)
        for index, layer in enumerate(layers):
            layer.gradient_checkpointing = index not in unchecked
    else:
        for index, layer in enumerate(layers):
            layer.gradient_checkpointing = every_n_layers != CHECKPOINTING_OFF and index % every_n_layers == 0
    return sum(layer.gradient_checkpointing for layer in layers)
