"""``gradient_checkpointing_plan: auto``: measure one fully checkpointed step, agree a lighter policy across the world,
apply it from the next step, and record it in ``output_dir``, whose unfinished plan floors the next run's."""

from __future__ import annotations

import functools
import json
import logging
import os
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import torch
import torch.utils.checkpoint
import transformers
from transformers import TrainerCallback

from halo.checkpoint.atomic import staged_file
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.distributed.parallelism_config import ParallelismConfig
from halo.hardware import detect_gpu_model
from halo.log import report_backend
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import (
    PLAN_OFF_REMEDY,
    RUN_PLAN_VERSION,
    GradientCheckpointingPlan,
    PlanContext,
    StepMemory,
    apply_checkpointing_policy,
    auto_gc_fractional_setting,
    auto_gc_per_layer_enabled,
    auto_gc_per_pass_enabled,
    auto_gc_plan_enabled,
    candidate_policies,
    fingerprint_mismatches,
    plan_budget_bytes,
    plan_layers,
    recompute_floor_index,
    refusal_reasons,
    reject_unplannable_run,
    resolve_plan_policy_per_pass,
)
from halo.models.introspection.loops import is_looped, layer_passes
from halo.runtime.consensus import (
    DeferredRankFailure,
    barrier_on_exit,
    rank_max,
    rank_min,
    reject_across_ranks,
    reject_divergent_settings,
)
from halo.runtime.filesystem import is_fs_save_rank
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

# The process step measured: the first allocates optimizer moments lazily and runs every JIT warm-up, so the second is
# the first at the steady-state footprint (a resume counts from its own start).
MEASURE_STEP = 2
# Fixed-point scale of a rank's reserved-to-allocated ratio in the int64 world reduction.
RESERVED_RATIO_SCALE = 10**6


@dataclass(frozen=True)
class MemoryReader:
    """The probe's readings: host-side allocator stats on CUDA (no device sync), and once per plan the device
    bytes outside the allocator."""

    allocated: Callable[[], int]
    peak: Callable[[], int]
    reserved_peak: Callable[[], int]
    reset_peak: Callable[[], None]
    non_torch: Callable[[], int]


def _cuda_non_torch_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return (total - free) - torch.cuda.memory_reserved()


CUDA_MEMORY = MemoryReader(
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.cuda.max_memory_reserved,
    torch.cuda.reset_peak_memory_stats,
    _cuda_non_torch_bytes,
)


class StepMemoryProbe:
    """One step's :class:`~halo.models.gradient_checkpointing_plan.StepMemory`, from a wrapper on every plan layer's
    checkpoint function, inside the recompute scope it installs: the peak at each micro-step's first backward
    recompute, each recompute's allocation delta, a checkpoint's input size and the peak before the optimizer step.
    transformers checkpoints a layer's ``forward``, inside its module hooks, so only the checkpointed function runs again
    in the recompute. Early stop is off for the step, so a non-reentrant recompute runs to its layer's end."""

    def __init__(self, model, reader: MemoryReader):
        self._reader = reader
        self._head_phase_peak = 0
        self._backward_peak: int | None = None
        self._recompute: list[int] = []
        self._layer_input = 0
        self._in_backward_recompute = False
        layers = plan_layers(model)
        self._layer_recompute_best: list[int] = [0] * len(layers)
        self._layer_recompute_cur: list[int] = [0] * len(layers)
        self._layer_pass_best: list[list[int]] = [[] for _ in layers]
        self._layer_pass_cur: list[list[int]] = [[] for _ in layers]
        self._checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in layers}
        for idx, (layer, checkpoint) in enumerate(self._checkpoint_funcs.items()):
            layer._gradient_checkpointing_func = self._measuring(checkpoint, idx)
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        reader.reset_peak()

    def _commit_microbatch(self) -> None:
        for idx, cur in enumerate(self._layer_recompute_cur):
            if cur > self._layer_recompute_best[idx]:
                self._layer_recompute_best[idx] = cur
            self._layer_recompute_cur[idx] = 0
            # Backward replays a looped layer's passes in reverse order; flip back to forward pass order (0, 1, ...).
            pass_cur = self._layer_pass_cur[idx]
            if pass_cur:
                fwd_order = list(reversed(pass_cur))
                best = self._layer_pass_best[idx]
                if len(best) < len(fwd_order):
                    best.extend([0] * (len(fwd_order) - len(best)))
                for p_i, val in enumerate(fwd_order):
                    if val > best[p_i]:
                        best[p_i] = val
                pass_cur.clear()

    def mark_backward_end(self) -> None:
        """Take the peak of the step's forwards and backwards, before the optimizer step allocates its own."""
        self._backward_peak = self._reader.peak()

    def close(self) -> StepMemory | None:
        """Restore the checkpoint functions; the step's reading, or None when no layer recomputed (nothing
        checkpointed)."""
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = checkpoint
        self._early_stop.__exit__(None, None, None)
        self._commit_microbatch()
        if not self._recompute:
            return None
        peak = self._reader.peak()
        per_layer = tuple(self._layer_recompute_best) if auto_gc_per_layer_enabled() else ()
        per_pass = (
            tuple(b for layer_passes in self._layer_pass_best for b in layer_passes)
            if (auto_gc_per_layer_enabled() and auto_gc_per_pass_enabled())
            else ()
        )
        return StepMemory(
            peak=peak,
            head_phase_peak=self._head_phase_peak,
            backward_peak=peak if self._backward_peak is None else self._backward_peak,
            layer_recompute_bytes=max(self._recompute),
            layer_input_bytes=self._layer_input,
            reserved_peak=self._reader.reserved_peak(),
            non_torch_bytes=self._reader.non_torch(),
            layer_recompute_bytes_per_layer=per_layer,
            pass_recompute_bytes=per_pass,
        )

    def _measuring(self, checkpoint: Callable, layer_index: int) -> Callable:
        """``functools.wraps`` keeps the scoped marker and the ``__wrapped__`` chain to the installed ``partial``."""

        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure_layer, layer_index, function), *args, **kwargs)

        return measuring

    def _measure_layer(self, layer_index: int, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            if self._in_backward_recompute:
                self._commit_microbatch()
                self._in_backward_recompute = False
            if args and isinstance(args[0], torch.Tensor):
                self._layer_input = min(args[0].numel() * args[0].element_size(), args[0].untyped_storage().nbytes())
            return function(*args, **kwargs)
        if not self._in_backward_recompute:
            self._head_phase_peak = max(self._head_phase_peak, self._reader.peak())
            self._in_backward_recompute = True
        start = self._reader.allocated()
        output = function(*args, **kwargs)
        delta = self._reader.allocated() - start
        self._recompute.append(delta)
        pos_delta = max(0, delta)
        self._layer_recompute_cur[layer_index] += pos_delta
        self._layer_pass_cur[layer_index].append(pos_delta)
        return output


def step_memory_across_ranks(local: StepMemory) -> StepMemory:
    """COLLECTIVE, one all-reduce: the input takes the world MIN and the rest the MAX, since the prediction shrinks
    with the input and grows with the peaks and recompute bytes, and the budget shrinks with non-torch bytes and the
    reserved ratio. The ratio is each rank's own; the world's reserved peak is the world peak at the largest."""
    ratio = -(-local.reserved_peak * RESERVED_RATIO_SCALE // max(local.peak, 1))
    n_layers = len(local.layer_recompute_bytes_per_layer)
    reduced = rank_max(
        [
            local.peak,
            local.head_phase_peak,
            local.backward_peak,
            local.layer_recompute_bytes,
            -local.layer_input_bytes,
            ratio,
            local.non_torch_bytes,
            *local.layer_recompute_bytes_per_layer,
            *local.pass_recompute_bytes,
        ]
    )
    peak, head, backward, recompute, neg_input, world_ratio, non_torch = reduced[:7]
    reserved = -(-peak * world_ratio // RESERVED_RATIO_SCALE)
    return StepMemory(
        peak,
        head,
        backward,
        recompute,
        -neg_input,
        reserved,
        non_torch,
        layer_recompute_bytes_per_layer=tuple(reduced[7 : 7 + n_layers]),
        pass_recompute_bytes=tuple(reduced[7 + n_layers :]),
    )


def agree_plan(plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: raise on every rank when any rank resolved a different plan: inputs are world-reduced, so it is a
    resolver bug, and under FSDP it would hang, as checkpointed and plain layers gather at different times."""
    reject_divergent_settings(
        asdict(plan), "The resolved gradient-checkpointing plan", f"{PLAN_OFF_REMEDY} to bypass the plan."
    )


def save_gradient_checkpointing_plan(directory: str, plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: publish ``plan`` as ``directory/RUN_PLAN_FILE`` from the FS-aware save rank(s); a write failure
    raises on every rank."""
    with barrier_on_exit(f"Writing {RUN_PLAN_FILE} to {directory}"):
        if is_fs_save_rank():
            os.makedirs(directory, exist_ok=True)
            with staged_file(directory, RUN_PLAN_FILE) as staged:
                staged.write_text(json.dumps(asdict(plan), indent=1, sort_keys=True))


def _read_gradient_checkpointing_plan(path: str) -> GradientCheckpointingPlan | None:
    """The record at ``path``, or None when there is none or another record version wrote it (no floor)."""
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        raw = json.load(handle)
    if raw.get("version") != RUN_PLAN_VERSION:
        if is_global_main_process():
            logger.warning(
                f"{path} has record version {raw.get('version')!r}, not {RUN_PLAN_VERSION}: it sets no floor here."
            )
        return None
    if "unchecked_layers" in raw and isinstance(raw["unchecked_layers"], list):
        raw = {**raw, "unchecked_layers": tuple(raw["unchecked_layers"])}
    if "unchecked_passes" in raw and isinstance(raw["unchecked_passes"], list):
        raw = {**raw, "unchecked_passes": tuple((int(pair[0]), int(pair[1])) for pair in raw["unchecked_passes"])}
    return GradientCheckpointingPlan(**raw)


def restore_recompute_floor(output_dir: str, fingerprint: dict, num_layers: int) -> int:
    """COLLECTIVE: the floor index a previous run's record sets on this run's plan. Each rank reads its own node's copy
    and the world takes the highest floor; an unreadable copy raises on every rank."""
    path = os.path.join(output_dir, RUN_PLAN_FILE)
    guard = DeferredRankFailure(f"Reading {path} (delete it on every node to plan without its floor)", ValueError)
    record = guard.run(lambda: _read_gradient_checkpointing_plan(path))
    floor = guard.run(lambda: recompute_floor_index(record, fingerprint, num_layers))
    guard.reject()
    world_floor = rank_max([floor])[0]
    if is_global_main_process():
        mismatches = fingerprint_mismatches(record.fingerprint, fingerprint) if record is not None else []
        if world_floor:
            logger.warning(
                f"A run that left {path} ended before it finished training on its checkpointing plan (an OOM, a "
                f"crash or a preemption), so this run checkpoints at least one step more: every_n_layers="
                f"{candidate_policies(num_layers)[world_floor]} or tighter (0 = off, 1 = every layer). Delete the "
                f"file on every node to plan without that floor."
            )
        elif mismatches:
            logger.warning(f"{path} was made for other inputs ({'; '.join(mismatches)}): it sets no floor here.")
    return world_floor


def _layer_is_moe(layer: torch.nn.Module) -> bool:
    """Whether ``layer`` contains a routed MoE block (subject to EP routing skew)."""
    if getattr(layer, "block_type", None) == "moe":
        return True
    from halo.distributed.expert_parallel.families.roster import MOE_LAYER_MAP  # noqa: PLC0415 — lazy EP roster import
    from halo.distributed.expert_parallel.moe_layer.layer import (  # noqa: PLC0415 — lazy EP base import
        EPMoELayerBase,
    )

    return any(isinstance(m, EPMoELayerBase) or type(m).__name__ in MOE_LAYER_MAP for m in layer.modules())


def build_plan_context(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
) -> PlanContext:
    """The refusal facts of this run, ``packed_rows`` and ``multimodal_rows`` as its collator builds them."""
    gc_kwargs = training_config.gradient_checkpointing_kwargs or {}
    layers = plan_layers(model)
    return PlanContext(
        num_layers=len(layers),
        gradient_checkpointing=bool(training_config.gradient_checkpointing),
        every_n_layers_configured="every_n_layers" in gc_kwargs,
        offload=bool(gc_kwargs.get("offload", False)),
        pp_size=parallelism_config.pp_size,
        torch_compile=bool(training_config.torch_compile),
        trains_on_generated_rollouts=trainer_cls.SYNCS_TO_EXTERNAL_GENERATOR,
        auto_find_batch_size=bool(training_config.auto_find_batch_size),
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
        ep_group_size=parallelism_config.ep_group_size,
        looped_layers=is_looped(model.config),
        layer_passes=layer_passes(model.config),
        layer_is_moe=tuple(_layer_is_moe(layer) for layer in layers),
    )


def build_plan_fingerprint(
    training_config, model, parallelism_config: ParallelismConfig, *, num_layers: int, total_device_bytes: int
) -> dict:
    """The run inputs an unfinished plan's record must match to floor this run's: model shape, row shape, parallel
    layout, device, attention backend, and the torch and transformers versions."""
    text_config = model.config.get_text_config()
    return {
        "model_type": text_config.model_type,
        "num_layers": num_layers,
        "hidden_size": text_config.hidden_size,
        "vocab_size": text_config.vocab_size,
        "attn_implementation": model.config._attn_implementation,
        "max_length": getattr(training_config, "max_length", None),
        "per_device_train_batch_size": training_config.per_device_train_batch_size,
        "gradient_accumulation_steps": training_config.gradient_accumulation_steps,
        "world_size": get_global_world_size(),
        "parallel_mode": parallelism_config.mode_string or "standard",
        "ep_size": parallelism_config.ep_size,
        "cp_size": parallelism_config.cp_size,
        "tp_size": parallelism_config.tp_size,
        "expert_tp_size": parallelism_config.expert_tp_size,
        "gpu_model": detect_gpu_model(),
        "total_device_bytes": total_device_bytes,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


class GradientCheckpointingPlanCallback(TrainerCallback):
    """Measure this process's step :data:`MEASURE_STEP` fully checkpointed and checkpoint only what the budget needs
    from the next step on, never below ``floor_index``. The record is written unfinished and train end marks it
    finished, so the next run knows whether this one survived its plan."""

    def __init__(
        self,
        context: PlanContext,
        *,
        total_device_bytes: int,
        floor_index: int = 0,
        reader: MemoryReader = CUDA_MEMORY,
    ):
        self.context = context
        self.total_device_bytes = total_device_bytes
        self.floor_index = floor_index
        self.reader = reader
        self.plan: GradientCheckpointingPlan | None = None
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self.plan is None and self._steps_begun == MEASURE_STEP:
            self._probe = StepMemoryProbe(model, self.reader)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            return
        reading, self._probe = self._probe.close(), None
        # Joined before the reduce: a rank raising alone would strand its peers in it.
        reject_across_ranks(
            None if reading is not None else "no checkpointed layer recomputed in the measured step",
            "The checkpointing plan's measurement",
        )
        world = step_memory_across_ranks(reading)
        budget = plan_budget_bytes(world, self.total_device_bytes, self.context.ep_group_size)
        every_n, unchecked_layers, unchecked_passes, predicted = resolve_plan_policy_per_pass(
            world,
            self.context.num_layers,
            budget,
            floor_index=self.floor_index,
            layer_passes=self.context.layer_passes,
            layer_is_moe=self.context.layer_is_moe,
            ep_group_size=self.context.ep_group_size,
        )
        self.plan = GradientCheckpointingPlan(
            every_n_layers=every_n,
            fingerprint=self.context.fingerprint,
            unchecked_layers=unchecked_layers,
            unchecked_passes=unchecked_passes,
        )
        agree_plan(self.plan)
        apply_checkpointing_policy(
            model,
            every_n,
            unchecked_layers=unchecked_layers,
            unchecked_passes=unchecked_passes,
            layer_passes=self.context.layer_passes,
        )
        save_gradient_checkpointing_plan(args.output_dir, self.plan)
        layers = plan_layers(model)
        unchecked_idx = [i for i, layer in enumerate(layers) if not layer.gradient_checkpointing]
        moe_total = sum(self.context.layer_is_moe)
        moe_unchecked = sum(
            1 for i in unchecked_idx if i < len(self.context.layer_is_moe) and self.context.layer_is_moe[i]
        )
        per_layer_on = auto_gc_per_layer_enabled()
        is_looped_plan = len(self.context.layer_passes) == self.context.num_layers and any(
            p > 1 for p in self.context.layer_passes
        )
        per_pass_state = None
        if is_looped_plan:
            if not (per_layer_on and auto_gc_per_pass_enabled()):
                per_pass_state = "off"
            elif len(world.pass_recompute_bytes) != sum(self.context.layer_passes):
                per_pass_state = "fallback"
            else:
                per_pass_state = "on"
        if unchecked_passes:
            choice = "per_pass"
            unchecked_count: int | None = len(unchecked_passes)
            frac = f", per_pass unchecked={len(unchecked_passes)}/{sum(self.context.layer_passes)}"
        elif unchecked_layers:
            choice = "fractional"
            unchecked_count = len(unchecked_layers)
            frac = f", fractional unchecked={len(unchecked_layers)}/{self.context.num_layers}"
        else:
            choice = f"every_{every_n}"
            unchecked_count = None
            frac = ""
        report_backend(
            "gc_plan",
            choice,
            fractional="on" if unchecked_count is not None else "off",
            per_layer="on" if per_layer_on else "off",
            per_pass=per_pass_state,
            unchecked=unchecked_count,
            moe_layers=moe_total,
            moe_unchecked=moe_unchecked,
        )
        if is_global_main_process():
            if per_pass_state == "fallback":
                logger.warning(
                    f"Per-pass GC probe recorded {len(world.pass_recompute_bytes)} pass deltas against "
                    f"{sum(self.context.layer_passes)} expected passes; falling back to physical-layer GC planning."
                )
            gib = 2**30
            floor = (
                f", floored at every_n_layers={candidate_policies(self.context.num_layers)[self.floor_index]}"
                if self.floor_index
                else ""
            )
            by_type_counts = Counter(
                str(getattr(layers[i], "block_type", None))
                for i in unchecked_idx
                if getattr(layers[i], "block_type", None) is not None
            )
            by_type_str = f", unchecked_by_type={dict(sorted(by_type_counts.items()))}" if by_type_counts else ""
            logger.info(
                f"Checkpointing plan at step {state.global_step}: every_n_layers={every_n} (0 = off{floor}{frac}, "
                f"per_layer={'on' if per_layer_on else 'off'}, moe={moe_unchecked}/{moe_total}{by_type_str}), "
                f"predicted peak {predicted / gib:.2f} GiB allocated against a {budget / gib:.2f} GiB budget (fully "
                f"checkpointed: peak {world.peak / gib:.2f} GiB, reserved {world.reserved_peak / gib:.2f} GiB, one "
                f"layer's activations {world.layer_recompute_bytes / gib:.3f} GiB)."
            )

    def on_train_end(self, args, state, control, **kwargs):
        if self.plan is not None:
            save_gradient_checkpointing_plan(args.output_dir, replace(self.plan, finished=True))


def _finalize_plan_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    context: PlanContext,
    *,
    divergence_remedy: str,
) -> GradientCheckpointingPlanCallback:
    # The world MIN: one GPU model can report different totals (ECC mode, driver reservations).
    total_device_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    fingerprint = build_plan_fingerprint(
        training_config,
        model,
        parallelism_config,
        num_layers=context.num_layers,
        total_device_bytes=total_device_bytes,
    )
    context = replace(context, fingerprint=fingerprint)
    reject_divergent_settings(
        fingerprint,
        "The gradient-checkpointing plan's inputs",
        divergence_remedy,
    )
    floor_index = restore_recompute_floor(training_config.output_dir, fingerprint, context.num_layers)
    return GradientCheckpointingPlanCallback(context, total_device_bytes=total_device_bytes, floor_index=floor_index)


def build_gradient_checkpointing_plan_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
) -> GradientCheckpointingPlanCallback:
    """COLLECTIVE: the callback, floored by the record in ``output_dir`` and budgeted on the world's smallest device.
    Raises ``ValueError`` with every reason the run cannot take a plan, and on every rank when fingerprints differ."""
    if not torch.cuda.is_available():
        raise ValueError("gradient_checkpointing_plan: auto measures CUDA allocator readings and needs a GPU.")
    context = build_plan_context(
        training_config,
        model,
        parallelism_config,
        trainer_cls,
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
    )
    reject_unplannable_run(context)
    return _finalize_plan_callback(
        training_config,
        model,
        parallelism_config,
        context,
        divergence_remedy="gradient_checkpointing_plan: auto plans one policy for every rank; set it to off on a mixed cluster.",
    )


def maybe_build_auto_gradient_checkpointing_plan_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
) -> GradientCheckpointingPlanCallback | None:
    """COLLECTIVE: agree the auto-plan flags across ranks before any early return, then build the checkpointing plan
    callback if the run is eligible on CUDA, or return ``None`` without refusing ineligible runs."""
    plan_enabled = auto_gc_plan_enabled()
    reject_divergent_settings(
        {
            "HALO_AUTO_GC_PLAN": plan_enabled,
            "HALO_AUTO_GC_PER_LAYER": auto_gc_per_layer_enabled(),
            "HALO_AUTO_GC_PER_PASS": auto_gc_per_pass_enabled(),
            "HALO_AUTO_GC_FRACTIONAL": auto_gc_fractional_setting(),
        },
        "The auto gradient-checkpointing plan's environment",
        "Every rank must agree on HALO_AUTO_GC_PLAN, HALO_AUTO_GC_PER_LAYER, HALO_AUTO_GC_PER_PASS and HALO_AUTO_GC_FRACTIONAL before planning.",
    )
    if not plan_enabled or not torch.cuda.is_available():
        return None
    world_packed = bool(rank_min([int(packed_rows)])[0])
    context = build_plan_context(
        training_config,
        model,
        parallelism_config,
        trainer_cls,
        packed_rows=world_packed,
        multimodal_rows=multimodal_rows,
    )
    if refusal_reasons(context):
        return None
    return _finalize_plan_callback(
        training_config,
        model,
        parallelism_config,
        context,
        divergence_remedy="Set HALO_AUTO_GC_PLAN=0 or gradient_checkpointing_plan: off on a mixed cluster.",
    )
