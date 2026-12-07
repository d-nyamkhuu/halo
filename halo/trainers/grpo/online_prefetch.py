"""One-step async rollout prefetch for server-mode online GRPO.

Overlaps the vLLM server's generation of step ``t + 1`` with the trainer's work on step ``t`` on aligned single-step
rounds, where ``vllm_importance_sampling_correction`` corrects the one-step policy lag. A rollout is never in flight
while weights are pushed."""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from accelerate.utils import broadcast_object_list, gather_object

from halo.diagnostics.phase_timers import Phase
from halo.runtime.ranks import is_global_main_process
from halo.trainers.grpo.rl_settings import rollout_prefetch_enabled

logger = logging.getLogger(__name__)

_SENTINEL = object()


class _PeekableIterator:
    """Iterator wrapper with one-item lookahead that preserves exact consumption order."""

    def __init__(self, inner: Iterator[Any]):
        self._inner = inner
        self._buffered: Any = _SENTINEL

    def __iter__(self) -> _PeekableIterator:
        return self

    def __next__(self) -> Any:
        if self._buffered is not _SENTINEL:
            item = self._buffered
            self._buffered = _SENTINEL
            return item
        return next(self._inner)

    def peek(self) -> Any | None:
        if self._buffered is _SENTINEL:
            try:
                self._buffered = next(self._inner)
            except StopIteration:
                return None
        return self._buffered


class _PeekableDataLoader:
    """Thin proxy around the training DataLoader that records each epoch's :class:`_PeekableIterator`."""

    def __init__(self, loader: Any, on_iter: Callable[[_PeekableIterator], None]):
        self._loader = loader
        self._on_iter = on_iter

    def __iter__(self) -> _PeekableIterator:
        it = _PeekableIterator(iter(self._loader))
        self._on_iter(it)
        return it

    def __len__(self) -> int:
        return len(self._loader)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loader, name)


class OnlineRolloutPrefetchMixin:
    """Mixed into :class:`DistributedOnlineGRPOTrainer` ahead of TRL's ``GRPOTrainer``."""

    _online_prefetch_active: bool = False
    _peekable_train_iter: _PeekableIterator | None = None
    _prefetch_executor: ThreadPoolExecutor | None = None
    _prefetch_pending: tuple[list[list[int]], Future | None, int] | None = None

    def _configure_online_prefetch(self) -> None:
        """Enable 1-step rollout prefetch on aligned single-step server-mode runs with IS correction, unless
        ``HALO_GRPO_ROLLOUT_PREFETCH=0``."""
        eligible = (
            rollout_prefetch_enabled()
            and getattr(self, "use_vllm", False)
            and getattr(self, "vllm_mode", None) == "server"
            and getattr(self, "vllm_importance_sampling_correction", False)
            and getattr(self, "vllm_generation", None) is not None
            and getattr(self, "rollout_func", None) is None
            and getattr(self, "environment_factories", None) is None
            and not getattr(self, "tools", None)
            and self.args.steps_per_generation == 1
            and self.num_iterations == 1
            and self.args.gradient_accumulation_steps == 1
            and self.args.max_steps != 1
        )
        self._online_prefetch_active = bool(eligible)
        if self._online_prefetch_active and is_global_main_process():
            logger.info(
                "Online GRPO: 1-step async rollout prefetch enabled (overlaps vLLM rollout with trainer step)."
            )

    def _set_peekable_train_iter(self, iterator: _PeekableIterator) -> None:
        self._peekable_train_iter = iterator

    def get_train_dataloader(self):
        loader = super().get_train_dataloader()
        if not self._online_prefetch_active:
            return loader
        return _PeekableDataLoader(loader, self._set_peekable_train_iter)

    def train(self, *args, **kwargs):
        if self._online_prefetch_active and self.accelerator.is_main_process and self._prefetch_executor is None:
            self._prefetch_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="online-grpo-prefetch")
        try:
            return super().train(*args, **kwargs)
        finally:
            self._drain_online_prefetch(shutdown=True)

    def _drain_online_prefetch(self, *, shutdown: bool = False) -> None:
        pending = self._prefetch_pending
        self._prefetch_pending = None
        if pending is not None and pending[1] is not None:
            try:
                pending[1].result()
            except Exception:
                logger.debug("Ignored error while draining unused prefetched rollout.", exc_info=True)
        if shutdown and self._prefetch_executor is not None:
            self._prefetch_executor.shutdown(wait=True)
            self._prefetch_executor = None

    def _vllm_sampling_params(self, num_generations: int) -> dict[str, Any]:
        vg = self.vllm_generation
        return {
            "n": num_generations,
            "repetition_penalty": vg.repetition_penalty,
            "temperature": vg.temperature,
            "top_p": vg.top_p,
            "top_k": vg.top_k,
            "min_p": 0.0 if vg.min_p is None else vg.min_p,
            "max_tokens": vg.max_completion_length,
            "logprobs": vg.logprobs,
            "structured_outputs_regex": vg.structured_outputs_regex,
            "generation_kwargs": vg.generation_kwargs,
        }

    def _submit_next_rollout_prefetch(self, num_generations: int) -> None:
        if not self._online_prefetch_active or not self.model.training:
            return
        if self.args.max_steps > 0 and self.state.global_step + 1 >= self.args.max_steps:
            return
        it = self._peekable_train_iter
        next_batch = it.peek() if it is not None else None
        if not all(gather_object([next_batch is not None])):
            return
        prompts = copy.deepcopy([row["prompt"] for row in next_batch])
        next_prompt_ids, next_images, _ = self._tokenize_prompts(prompts)
        has_images = next_images is not None and any(img is not None for img in next_images)
        if any(gather_object([has_images])):
            return
        all_prompts = gather_object(next_prompt_ids)
        future: Future | None = None
        if self.accelerator.is_main_process:
            if self._prefetch_executor is None:
                self._prefetch_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="online-grpo-prefetch")
            ordered = all_prompts[::num_generations]
            params = self._vllm_sampling_params(num_generations)
            future = self._prefetch_executor.submit(
                self.vllm_generation.vllm_client.generate,
                prompts=ordered,
                features=None,
                **params,
            )
        self._prefetch_pending = (next_prompt_ids, future, num_generations)

    def _consume_prefetched_rollout(
        self, prompt_ids: list[list[int]], num_generations: int
    ) -> tuple[list[list[int]], list[list[float]]] | None:
        pending = self._prefetch_pending
        self._prefetch_pending = None
        if pending is None:
            return None
        expected_prompts, future, pending_n = pending
        with self._phase_timers.span(Phase.ROLLOUT, "host"):
            if self.accelerator.is_main_process:
                assert future is not None
                output = future.result()
                payload = (
                    output["prompt_ids"],
                    output["completion_ids"],
                    output["logprobs"],
                    output.get("logprob_token_ids"),
                )
            else:
                payload = None
            obj_list = [payload]
            broadcast_object_list(obj_list, from_process=0)
        matched = all(gather_object([expected_prompts == prompt_ids and pending_n == num_generations]))
        if not matched:
            return None
        _, all_completion_ids, all_logprobs, _ = obj_list[0]
        process_slice = slice(
            self.accelerator.process_index * len(prompt_ids),
            (self.accelerator.process_index + 1) * len(prompt_ids),
        )
        completion_ids = all_completion_ids[process_slice]
        raw_logprobs = all_logprobs[process_slice] if all_logprobs is not None else None
        logprobs = [[lp[0] for lp in seq] for seq in raw_logprobs] if raw_logprobs is not None else None
        return self._broadcast_object_from_tp_leader((completion_ids, logprobs))
