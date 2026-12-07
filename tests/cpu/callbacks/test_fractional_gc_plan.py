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
    PlanContext,
    StepMemory,
    apply_checkpointing_policy,
    predict_peak,
    resolve_fractional_unchecked_layers,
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


def test_fractional_gc_default_off_for_ep_above_2(monkeypatch, tmp_path):
    gib = 1024**3
    reading = StepMemory(
        peak=int(65 * gib),
        head_phase_peak=int(65 * gib),
        backward_peak=int(64 * gib),
        layer_recompute_bytes=int(1.2 * gib),
        layer_input_bytes=int(0.02 * gib),
        reserved_peak=int(65 * gib),
        non_torch_bytes=int(1 * gib),
    )

    class _FakeProbe:
        def close(self):
            return reading

    def _run(ep_group_size: int, env_val: str | None) -> tuple[int, ...]:
        if env_val is None:
            monkeypatch.delenv("HALO_AUTO_GC_FRACTIONAL", raising=False)
        else:
            monkeypatch.setenv("HALO_AUTO_GC_FRACTIONAL", env_val)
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

    # EP2: default-on fractional GC unchecks layers within the 75% budget (72 GiB - 1 GiB = 71 GiB -> 12 layers).
    assert len(_run(2, None)) > 0
    # EP8: default-off until measured on EP8 (avoids packing right up to 75% budget under higher dropless skew).
    assert _run(8, None) == ()
    # Explicit opt-in still enables fractional GC at EP8.
    assert len(_run(8, "1")) > 0


def test_step_memory_probe_view_and_negative_per_pass_clamp():
    # F-19: sliced view into a large backing buffer must report the slice size, not the full storage.
    backing = torch.empty(1024 * 1024, dtype=torch.float32)  # 4 MiB storage
    view = backing[:16]  # 64 B view
    model = _DummyModel(1)
    model.layers[0]._gradient_checkpointing_func = lambda fn, *a, **kw: fn(*a, **kw)
    reader = MemoryReader(lambda: 0, lambda: 0, lambda: 0, lambda: None, lambda: 0)
    probe = StepMemoryProbe(model, reader)
    try:
        probe._measure(lambda x: x, view)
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
