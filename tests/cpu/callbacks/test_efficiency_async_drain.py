"""CPU regression tests for deferred step-work draining and single-rank scalar world_sums."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from halo.callbacks.efficiency import EfficiencyCallback
from halo.trainers.metrics.token_metrics import TokenMetricsMixin
from halo.trainers.metrics.world_metrics import world_sums
from tests.common.parallelism import make_parallelism_config


class _DummyTrainer(TokenMetricsMixin):
    def __init__(self, include_tokens: str = "no"):
        self.args = SimpleNamespace(include_num_input_tokens_seen=include_tokens)
        self.state = SimpleNamespace(num_input_tokens_seen=0)
        self._data_wait_seconds = 0.0
        self._unsummed_input_tokens = 0


def test_world_sums_single_rank_scalars_avoids_tensor_allocation(monkeypatch):
    monkeypatch.setattr("halo.trainers.metrics.world_metrics.is_multi_rank_run", lambda: False)
    assert world_sums([4096, 0.25]) == [4096.0, 0.25]


def test_drain_step_work_async_discards_warmup_and_reads_cpu_accumulator():
    trainer = _DummyTrainer()
    trainer._local_attention_work_accum = torch.tensor([1.5e9, 3.0], dtype=torch.float64)
    trainer._data_wait_seconds = 0.125

    reader, wait = trainer.drain_step_work_async(discard_attention=True)
    assert reader is None
    assert wait == pytest.approx(0.125)
    assert trainer._local_attention_work_accum is None

    trainer._local_attention_work_accum = torch.tensor([2.5e9, 4.0], dtype=torch.float64)
    reader, wait = trainer.drain_step_work_async(discard_attention=False)
    assert reader is not None
    assert wait == 0.0
    assert reader() == (2.5e9, 4)


def test_efficiency_callback_resolves_deferred_attention_on_record():
    cb = EfficiencyCallback(make_parallelism_config(world_size=1, gpus_per_node=1), n_warmup_steps=0)
    cb.flops_model = SimpleNamespace(
        attention_share=2.0,
        attention_layout=None,
        model_flops_per_token=100.0,
        active_model_flops_per_token=100.0,
        attention_flops_per_token=10.0,
        params_ratio=1.0,
        full_active_params=10.0,
        local_active_params=10.0,
        sparsity_factor=1.0,
    )
    cb.gpu_peak_flops = 1e12
    cb.training_args = SimpleNamespace(per_device_train_batch_size=1, gradient_accumulation_steps=1)

    resolved_calls = 0

    class _AsyncSource:
        def drain_step_work_async(self, *, discard_attention: bool = False):
            def _read():
                nonlocal resolved_calls
                resolved_calls += 1
                return 500.0, 2

            return (None if discard_attention else _read), 0.01

    source = _AsyncSource()
    cb.bind_attention_work_source(source)
    state = SimpleNamespace(global_step=1, num_input_tokens_seen=100)
    cb.on_step_begin(cb.training_args, SimpleNamespace(global_step=0, num_input_tokens_seen=0), None)
    cb.on_step_end(cb.training_args, state, None)
    # Not resolved yet at step 1's end (deferred until step 2 or log/read)
    assert resolved_calls == 0
    times = cb.measured_step_times
    assert len(times) == 1
    assert resolved_calls == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
