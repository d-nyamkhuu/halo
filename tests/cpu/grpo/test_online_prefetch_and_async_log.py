#!/usr/bin/env python
"""Unit tests for 1-step online GRPO rollout prefetch and async completion artifact logging."""

from __future__ import annotations

import os
import threading
from types import SimpleNamespace
from unittest import mock

import pandas as pd
import pytest

from halo.diagnostics.phase_timers import PhaseTimers
from halo.trainers.grpo import online_prefetch
from halo.trainers.grpo.online_prefetch import OnlineRolloutPrefetchMixin, _PeekableDataLoader, _PeekableIterator
from halo.trainers.grpo.rollout import completions_logging as cl
from halo.trainers.grpo.rollout.completions_logging import DecoupledCompletionsLogMixin


def test_peekable_iterator_preserves_exact_order_and_handles_end():
    it = _PeekableIterator(iter([10, 20, 30]))
    assert it.peek() == 10
    assert it.peek() == 10
    assert next(it) == 10
    assert it.peek() == 20
    assert next(it) == 20
    assert next(it) == 30
    assert it.peek() is None


def test_peekable_dataloader_captures_live_iterator_and_forwards_attrs():
    captured = []

    class _FakeLoader:
        batch_size = 4

        def __iter__(self):
            return iter([[{"prompt": "a"}], [{"prompt": "b"}]])

        def __len__(self):
            return 2

    loader = _PeekableDataLoader(_FakeLoader(), captured.append)
    assert len(loader) == 2 and loader.batch_size == 4
    it = iter(loader)
    assert captured == [it]
    assert it.peek() == [{"prompt": "a"}]
    assert list(it) == [[{"prompt": "a"}], [{"prompt": "b"}]]


class _FakeOnlineHost(OnlineRolloutPrefetchMixin):
    def __init__(self, batches, *, max_steps=3):
        self.use_vllm = True
        self.vllm_mode = "server"
        self.vllm_importance_sampling_correction = True
        self.rollout_func = None
        self.environment_factories = None
        self.tools = None
        self.num_iterations = 1
        self.args = SimpleNamespace(steps_per_generation=1, gradient_accumulation_steps=1, max_steps=max_steps)
        self.state = SimpleNamespace(global_step=0)
        self.model = SimpleNamespace(training=True)
        self.accelerator = SimpleNamespace(is_main_process=True, process_index=0)
        self._phase_timers = PhaseTimers(enabled=False)
        self._peekable_train_iter = _PeekableIterator(iter(batches))
        self.calls: list[list[list[int]]] = []
        self._gate = threading.Event()

        def _fake_generate(prompts, features=None, **kwargs):
            self.calls.append(prompts)
            self._gate.wait(timeout=2.0)
            n = kwargs["n"]
            return {
                "prompt_ids": prompts,
                "completion_ids": [[p[0] + 100 + k] for p in prompts for k in range(n)],
                "logprobs": [[[-0.5]] for _ in prompts for _ in range(n)],
                "logprob_token_ids": [[[p[0] + 100 + k]] for p in prompts for k in range(n)],
            }

        self.vllm_generation = SimpleNamespace(
            repetition_penalty=1.0,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            min_p=None,
            max_completion_length=16,
            logprobs=0,
            structured_outputs_regex=None,
            generation_kwargs={},
            vllm_client=SimpleNamespace(generate=_fake_generate),
        )
        self._configure_online_prefetch()

    def _tokenize_prompts(self, prompts):
        return [[int(p)] for p in prompts], None, {}

    def _broadcast_object_from_tp_leader(self, obj):
        return obj


def test_online_prefetch_submits_next_step_and_consumes_exact_rollout():
    batches = [
        [{"prompt": "1"}, {"prompt": "1"}],
        [{"prompt": "2"}, {"prompt": "2"}],
        [{"prompt": "3"}, {"prompt": "3"}],
    ]
    host = _FakeOnlineHost(batches, max_steps=3)
    assert host._online_prefetch_active is True

    with (
        mock.patch.object(online_prefetch, "gather_object", side_effect=lambda x: list(x)),
        mock.patch.object(online_prefetch, "broadcast_object_list", side_effect=lambda x, from_process=0: x),
    ):
        # Step 0 consumes batch 0 synchronously, then prefetches batch 1.
        assert next(host._peekable_train_iter) == batches[0]
        host._submit_next_rollout_prefetch(num_generations=2)
        assert host._prefetch_pending is not None
        host._gate.set()

        # Step 1 consumes batch 1 from prefetch.
        host.state.global_step = 1
        assert next(host._peekable_train_iter) == batches[1]
        got = host._consume_prefetched_rollout([[2], [2]], num_generations=2)
        assert got is not None
        completion_ids, logprobs = got
        assert completion_ids == [[102], [103]]
        assert logprobs == [[-0.5], [-0.5]]
        assert host.calls == [[[2]]]

        # Last step (global_step=2, max_steps=3) submits nothing.
        host.state.global_step = 2
        assert next(host._peekable_train_iter) == batches[2]
        host._submit_next_rollout_prefetch(num_generations=2)
        assert host._prefetch_pending is None

    host._drain_online_prefetch(shutdown=True)


def test_prefetch_kill_switch_keeps_rollouts_synchronous(monkeypatch):
    monkeypatch.setenv("HALO_GRPO_ROLLOUT_PREFETCH", "0")
    assert _FakeOnlineHost([[{"prompt": "1"}]], max_steps=3)._online_prefetch_active is False


def test_async_completion_log_kill_switch_writes_on_the_main_thread(monkeypatch):
    monkeypatch.setenv("HALO_GRPO_ASYNC_COMPLETION_LOG", "0")

    class _Base:
        def train(self, *args, **kwargs):
            self.log({"loss": 0.1})
            return "ok"

        def log(self, logs, start_time=None):
            pass

    class _Host(DecoupledCompletionsLogMixin, _Base):
        log_completions = False
        _save_completions = True
        model = SimpleNamespace(training=True)
        args = SimpleNamespace(report_to=[])

    host = _Host()
    with mock.patch.object(cl, "emit_completion_artifacts") as emit:
        assert host.train() == "ok"
    emit.assert_called_once()
    assert host._async_log_executor is None


def test_decoupled_completions_log_mixin_writes_parquet_asynchronously_and_flushes(tmp_path):
    class _Base:
        def train(self, *args, **kwargs):
            self.log({"loss": 0.1})
            return "ok"

        def log(self, logs, start_time=None):
            pass

    class _Host(DecoupledCompletionsLogMixin, _Base):
        def __init__(self, out_dir):
            self.log_completions = False
            self._save_completions = True
            self.model = SimpleNamespace(training=True)
            self.state = SimpleNamespace(global_step=3)
            self.args = SimpleNamespace(output_dir=out_dir, report_to=[])
            self.num_completions_to_print = 1
            self.log_unique_prompts = False
            self._logs = {
                "prompt": ["q1"],
                "completion": ["a1"],
                "rewards": {"accuracy": [1.0]},
                "advantages": [0.5],
                "extra": {},
                "images": [],
            }

    host = _Host(str(tmp_path))
    with (
        mock.patch.object(cl, "is_fs_save_rank", return_value=True),
        mock.patch.object(cl, "is_global_main_process", return_value=True),
    ):
        assert host.train() == "ok"

    path = os.path.join(str(tmp_path), "completions", "completions_00003.parquet")
    assert os.path.exists(path)
    df = pd.read_parquet(path)
    assert list(df["prompt"]) == ["q1"]
    assert list(df["completion"]) == ["a1"]
    assert host._async_log_executor is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
