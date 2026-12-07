"""CPU regression tests for EP gradient overlap, early untied head reduction, async capacity prefetch, and fused
token metrics drain."""

from __future__ import annotations

import ast
import gc
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.distributed import fsdp as fsdp_mod
from halo.distributed import grad_reduce as grad_reduce_mod
from halo.distributed.expert_parallel.deepep import backends as backends_mod
from halo.distributed.expert_parallel.deepep.capacity import (
    CapacityScope,
    capacity_scope,
    register_forward_generation_hook,
)
from halo.distributed.grad_reduce import (
    defer_async_grad_flush,
    discard_async_grad_reduces,
    flush_async_grad_reduces,
    reduce_grad_async,
)
from halo.runtime import cuda_connections as cuda_connections_mod
from halo.trainers import distributed_trainer as dist_trainer_mod
from halo.trainers.metrics import token_metrics as token_metrics_mod
from halo.trainers.metrics.token_metrics import TokenMetricsMixin


def test_defer_async_grad_flush_nesting_and_idempotent_flush():
    assert defer_async_grad_flush(True) is False
    assert defer_async_grad_flush(True) is False
    assert defer_async_grad_flush(False) is False
    assert defer_async_grad_flush(False) is True
    # Extra decrement clamps safely at 0 and flush on empty queue is a no-op.
    assert defer_async_grad_flush(False) is True
    flush_async_grad_reduces()


def test_reduce_grad_async_falls_back_synchronously_on_cpu(monkeypatch):
    calls: list[tuple[torch.Tensor, float | None, bool]] = []

    def fake_reduce_grad(grad, *, op=None, divisor=None, group=None, fp32=False):
        calls.append((grad, divisor, fp32))
        if divisor is not None:
            grad.div_(divisor)

    monkeypatch.setattr("halo.distributed.grad_reduce.reduce_grad", fake_reduce_grad)
    param = nn.Parameter(torch.ones(4))
    param.grad = torch.full((4,), 6.0)
    reduce_grad_async(param, divisor=2.0, fp32=True)
    assert len(calls) == 1
    assert calls[0][1] == 2.0 and calls[0][2] is True
    assert torch.allclose(param.grad, torch.full((4,), 3.0))


def test_async_grad_drain_does_not_double_divide_looped_param(monkeypatch):
    """Draining completed async grads mid-backward keeps them in the side buffer until flush so a multi-visit
    parameter never accumulates onto a reduced grad and double-divides."""

    class _FakeEvent:
        def __init__(self, ready: bool):
            self._ready = ready

        def query(self) -> bool:
            return self._ready

    class _FakeStream:
        def wait_event(self, _ev) -> None:
            pass

        def wait_stream(self, _other) -> None:
            pass

    fake_stream = _FakeStream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: fake_stream)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, _s: None)

    for event1_ready in (True, False):
        discard_async_grad_reduces()
        param = nn.Parameter(torch.ones(4))
        g1_reduced = torch.full((4,), 10.0)
        grad_reduce_mod._pending_async_grads().append(
            grad_reduce_mod._PendingAsyncGrad(
                param, g1_reduced, g1_reduced, g1_reduced, fake_stream, _FakeEvent(event1_ready)
            )
        )
        grad_reduce_mod._drain_completed_async_grads()
        assert param.grad is None
        g2_reduced = torch.full((4,), 4.0)
        grad_reduce_mod._pending_async_grads().append(
            grad_reduce_mod._PendingAsyncGrad(
                param, g2_reduced, g2_reduced, g2_reduced, fake_stream, _FakeEvent(False)
            )
        )
        flush_async_grad_reduces()
        assert param.grad is not None
        assert torch.allclose(param.grad, torch.full((4,), 14.0))

    monkeypatch.setenv("HALO_ASYNC_GRAD_REDUCE", "0")
    assert grad_reduce_mod.async_grad_reduce_enabled() is False
    assert grad_reduce_mod._resolve_async_grad_comm(None, torch.device("cpu")) is None
    monkeypatch.delenv("HALO_ASYNC_GRAD_REDUCE", raising=False)


def _make_fake_root_and_group(monkeypatch, *, group_cls=None):
    head = nn.Linear(4, 6, bias=False)
    inp = nn.Embedding(6, 4)
    unsharded = nn.Parameter(torch.ones_like(head.weight))
    fsdp_param = SimpleNamespace(sharded_param=head.weight, _unsharded_param=unsharded, unsharded_param=unsharded)
    counts = {"pre": 0, "post": 0, "finalize": 0}

    class _FakeGroup:
        fsdp_params = [fsdp_param]
        reduce_grads = True
        is_unsharded = True
        _training_state = fsdp_mod.TrainingState.PRE_BACKWARD

        def wait_for_unshard(self):
            self.is_unsharded = True

        def pre_backward(self):
            counts["pre"] += 1
            self.is_unsharded = True

        def post_backward(self):
            counts["post"] += 1
            self.is_unsharded = False

        def finalize_backward(self):
            counts["finalize"] += 1

    group = (group_cls or _FakeGroup)()

    class _FakeRoot(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.lm_head = head
            self.model.embed_tokens = inp

        def get_output_embeddings(self):
            return self.lm_head

        def get_input_embeddings(self):
            return self.model.embed_tokens

        def _get_fsdp_state(self):
            return SimpleNamespace(_fsdp_param_group=group)

    root = _FakeRoot()
    monkeypatch.setattr(fsdp_mod, "FSDPModule", _FakeRoot)
    monkeypatch.setattr(fsdp_mod, "find_mtp_head", lambda _m: None)
    return root, group, fsdp_param, counts


def test_early_head_post_backward_suppresses_redundant_pre_backward_and_rehooks_weakref(monkeypatch):
    """M5: tensor-attribute flag tracks unsharded params per instance (not raw id or WeakSet), suppresses redundant
    pre_backward, and composes with async grad-comm deferral/flush through _install_root_group_hooks."""
    root, group, fsdp_param, counts = _make_fake_root_and_group(monkeypatch)
    dp_mesh = SimpleNamespace(ndim=1)
    fsdp_mod._install_root_group_hooks(root, root.model, dp_mesh, has_layers=True)

    group.wait_for_unshard()
    group.pre_backward()
    assert counts["pre"] == 1

    loss = (torch.ones(2, 4) @ fsdp_param._unsharded_param.t()).sum()
    loss.backward()
    assert counts["post"] == 1
    assert group.is_unsharded is False

    # A second output backward (e.g. aux_loss) invoking pre_backward must NOT re-AllGather lm_head.
    group.pre_backward()
    assert counts["pre"] == 1
    assert group.is_unsharded is False

    group.finalize_backward()
    assert counts["finalize"] == 1

    # Replace _unsharded_param with a newly allocated Parameter after dropping the old one; the new tensor is re-hooked.
    replacement = nn.Parameter(torch.ones_like(root.lm_head.weight))
    fsdp_param._unsharded_param = replacement
    fsdp_param.unsharded_param = replacement
    gc.collect()

    group.wait_for_unshard()
    group.pre_backward()
    assert counts["pre"] == 2
    loss_new = (torch.ones(2, 4) @ replacement.t()).sum()
    loss_new.backward()
    assert counts["post"] == 2
    group.finalize_backward()

    # Multi-forward single-backward: unshard_count == 2 skips early post_backward.
    group.wait_for_unshard()
    group.wait_for_unshard()
    group.pre_backward()
    loss_multi = (torch.ones(2, 4) @ replacement.t()).sum()
    loss_multi.backward()
    assert counts["post"] == 2
    assert group.is_unsharded is True
    group.finalize_backward()


def test_early_head_disables_cleanly_when_private_fsdp_methods_missing(monkeypatch, caplog):
    """M5: missing private FSDPParamGroup hooks disable early head with one INFO message instead of raising."""

    class _IncompleteGroup:
        fsdp_params = []

    root, _group, _fp, _counts = _make_fake_root_and_group(monkeypatch, group_cls=_IncompleteGroup)
    monkeypatch.setattr(fsdp_mod, "is_global_main_process", lambda: True)
    with caplog.at_level(logging.INFO, logger=fsdp_mod.__name__):
        assert fsdp_mod._enable_early_head_post_backward(root, root.model) is False
    assert "Disabling early head FSDP2 post-backward" in caplog.text


def test_training_step_discards_async_grads_on_oom_without_flushing(monkeypatch):
    """M5: an exception/OOM in training_step must clear pending async grads without launching flush CUDA work."""
    flushed = []
    discarded = []
    monkeypatch.setattr(dist_trainer_mod, "flush_async_grad_reduces", lambda: flushed.append(1))
    monkeypatch.setattr(dist_trainer_mod, "discard_async_grad_reduces", lambda: discarded.append(1))

    class _BaseTrainer:
        def training_step(self, model, inputs, num_items_in_batch=None):
            raise torch.OutOfMemoryError("simulated OOM")

    class _StubTrainer(dist_trainer_mod.DistributedTrainerMixin, _BaseTrainer):
        pass

    trainer = object.__new__(_StubTrainer)
    trainer._pp_runner = None
    trainer._memory_margin_checked = True
    trainer.accelerator = SimpleNamespace(sync_gradients=True)
    trainer._accumulate_unmasked_output_tokens = lambda _x: None
    trainer._extract_output_token_count = lambda _x: None
    trainer._accumulate_attention_flops = lambda _x: None
    trainer._set_window_end = lambda _x: None

    with pytest.raises(torch.OutOfMemoryError, match="simulated OOM"):
        trainer.training_step(nn.Linear(2, 2), {})
    assert flushed == []
    assert discarded == [1]


def test_capacity_scope_async_gloo_prefetch_match_mismatch_and_drain(monkeypatch):
    waited = []

    class _FakeWork:
        def __init__(self, buf, max_val, vision_val):
            self._buf = buf
            self._max_val = max_val
            self._vision_val = vision_val

        def wait(self):
            self._buf[0] = self._max_val
            self._buf[1] = self._vision_val
            waited.append(self._max_val)

    next_reply = [4096, 0]

    def fake_all_reduce(tensor, op=None, group=None, async_op=False):
        assert async_op is True
        return _FakeWork(tensor, next_reply[0], next_reply[1])

    monkeypatch.setattr("torch.distributed.all_reduce", fake_all_reduce)

    scope = CapacityScope()
    fake_group = object()
    fake_gloo = object()
    scope.arm_prefetch(fake_group, id(fake_group), fake_gloo)

    scope.bump()
    scope.begin_forward(4096, has_vision=False)
    assert scope.consume_prefetch(id(fake_group), 4096) == 4096
    assert waited == [4096]

    next_reply[:] = [4096, 1]
    scope.bump()
    scope.begin_forward(4096, has_vision=True)
    assert scope.consume_prefetch(id(fake_group), 4096) is None
    assert len(waited) == 2

    next_reply[:] = [2048, 0]
    scope.bump()
    scope.begin_forward(2048, has_vision=False)
    scope.drain_prefetch()
    assert waited[-1] == 2048
    scope.clear()


def test_resolve_capacity_caches_only_when_prefetch_armed(monkeypatch):
    """M7: on the Gloo path, unarmed/vision forwards must not cache capacity so every layer reduces its own count."""
    capacity_scope.clear()
    fake_group = object()
    fake_gloo = object()
    backend = object.__new__(backends_mod._ElasticBackend)
    backend._d = SimpleNamespace(dispatch_group=fake_group)

    reduce_calls: list[int] = []

    def fake_all_reduce(tensor, op=None, group=None, async_op=False):
        assert group is fake_gloo
        reduce_calls.append(int(tensor[0].item()))

    monkeypatch.setattr(backends_mod, "gloo_group_for", lambda _g: fake_gloo)
    monkeypatch.setattr(backends_mod.dist, "all_reduce", fake_all_reduce)

    # Vision forward: not armed -> neither layer caches, both layers run Gloo all_reduce cleanly even as tokens grow.
    capacity_scope.bump()
    capacity_scope.begin_forward(1024, has_vision=True)
    assert backend._resolve_capacity(1024, num_topk=2) == 1024
    assert capacity_scope.lookup(id(fake_group), 2) is None
    assert backend._resolve_capacity(2048, num_topk=2) == 2048
    assert reduce_calls == [1024, 2048]

    # Text-only forward where expected == num_tokens -> arms prefetch and caches capacity for later layers.
    reduce_calls.clear()
    capacity_scope.bump()
    capacity_scope.begin_forward(1024, has_vision=False)
    assert backend._resolve_capacity(1024, num_topk=2) == 1024
    assert capacity_scope.lookup(id(fake_group), 2) == 1024
    assert backend._resolve_capacity(1024, num_topk=2) == 1024
    assert reduce_calls == [1024]
    capacity_scope.clear()


def test_register_forward_generation_hook_passes_kwargs_for_prefetch():
    class _Toy(nn.Module):
        def forward(self, input_ids=None):
            return input_ids

    model = _Toy()
    capacity_scope.clear()
    register_forward_generation_hook(model)
    before = capacity_scope.generation
    model(input_ids=torch.zeros(2, 16, dtype=torch.long))
    assert capacity_scope.generation == before + 1
    assert capacity_scope.forward_input_tokens == 32
    capacity_scope.clear()


def test_drain_step_work_async_fuses_with_drain_token_counts(monkeypatch):
    calls: list[list[float]] = []

    def fake_world_sums(values):
        vals = [float(v) for v in values]
        calls.append(vals)
        return [2.0 * v for v in vals]

    monkeypatch.setattr(token_metrics_mod, "world_sums", fake_world_sums)
    monkeypatch.setattr(token_metrics_mod, "get_global_world_size", lambda: 2)

    class _Trainer(TokenMetricsMixin):
        def __init__(self):
            self.args = SimpleNamespace(include_num_input_tokens_seen="all")
            self.state = SimpleNamespace(global_step=3, num_input_tokens_seen=0, total_flos=0.0)
            self.parallelism_config = SimpleNamespace(non_dp_replication_factor=1)
            self._unsummed_input_tokens = 100
            self._data_wait_seconds = 0.5
            self.current_flos = 1000.0
            self._local_unmasked_token_accum = torch.tensor(80, dtype=torch.long)

    trainer = _Trainer()
    _, data_wait = trainer.drain_step_work_async(discard_attention=True)
    assert len(calls) == 1
    assert data_wait == pytest.approx(0.5)
    assert trainer.state.num_input_tokens_seen == 200
    assert trainer.state.total_flos == pytest.approx(2000.0)
    assert trainer._cumulative_unmasked_output_tokens == 160

    # Immediately following _drain_token_counts on the same step must issue NO second collective.
    trainer._drain_token_counts()
    assert len(calls) == 1


def test_raise_cuda_max_connections_raises_only_on_eligible_ep_fsdp2(monkeypatch, tmp_path):
    cfg = tmp_path / "ep2.yaml"
    cfg.write_text("expert_parallel_size: 2\n", encoding="utf-8")

    monkeypatch.setattr(cuda_connections_mod, "_cuda_already_initialized", lambda: False)
    monkeypatch.setattr(cuda_connections_mod, "_auto_cuda_max_connections_applied", False)
    monkeypatch.delenv("HALO_AUTO_CUDA_MAX_CONNECTIONS", raising=False)
    monkeypatch.delenv("SLURM_STEP_NUM_TASKS", raising=False)
    monkeypatch.delenv("SLURM_NTASKS", raising=False)
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")

    assert cuda_connections_mod.raise_cuda_max_connections([str(cfg)]) is True
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == "8"
    assert cuda_connections_mod.auto_cuda_max_connections_applied() is True

    # Explicit non-1 value is preserved.
    monkeypatch.setattr(cuda_connections_mod, "_auto_cuda_max_connections_applied", False)
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "4")
    assert cuda_connections_mod.raise_cuda_max_connections([str(cfg)]) is False
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == "4"

    # CLI override to TP > 1 disables the bump even when YAML has EP > 1.
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    assert cuda_connections_mod.raise_cuda_max_connections([str(cfg), "--tensor_parallel_size", "2"]) is False
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == "1"

    # Kill switch HALO_AUTO_CUDA_MAX_CONNECTIONS=0 keeps 1.
    monkeypatch.setenv("HALO_AUTO_CUDA_MAX_CONNECTIONS", "0")
    assert cuda_connections_mod.raise_cuda_max_connections([str(cfg)]) is False
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == "1"


def test_raise_cuda_max_connections_slurm_and_cli_override(monkeypatch, tmp_path):
    cfg = tmp_path / "dense.yaml"
    cfg.write_text("expert_parallel_size: 1\n", encoding="utf-8")

    monkeypatch.setattr(cuda_connections_mod, "_cuda_already_initialized", lambda: False)
    monkeypatch.setattr(cuda_connections_mod, "_auto_cuda_max_connections_applied", False)
    monkeypatch.delenv("HALO_AUTO_CUDA_MAX_CONNECTIONS", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("SLURM_NTASKS", raising=False)
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "8")
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")

    assert cuda_connections_mod.raise_cuda_max_connections([str(cfg), "--expert-parallel-size=8"]) is True
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == "8"


def test_raise_cuda_max_connections_warns_when_cuda_already_initialized(monkeypatch, tmp_path, caplog):
    cfg = tmp_path / "ep2.yaml"
    cfg.write_text("expert_parallel_size: 2\n", encoding="utf-8")

    monkeypatch.setattr(cuda_connections_mod, "_cuda_already_initialized", lambda: True)
    monkeypatch.setattr(cuda_connections_mod, "_auto_cuda_max_connections_applied", False)
    monkeypatch.delenv("HALO_AUTO_CUDA_MAX_CONNECTIONS", raising=False)
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")

    with caplog.at_level(logging.WARNING, logger="halo.runtime.cuda_connections"):
        assert cuda_connections_mod.raise_cuda_max_connections([str(cfg)]) is False
    assert os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] == "1"
    assert "already initialized" in caplog.text


def test_sft_script_raises_cuda_max_connections_before_trl_import():
    sft_path = Path(__file__).resolve().parents[3] / "scripts" / "training" / "sft.py"
    tree = ast.parse(sft_path.read_text(encoding="utf-8"))
    call_line = None
    trl_line = None
    for node in tree.body:
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "raise_cuda_max_connections"
        ):
            call_line = node.lineno
        elif isinstance(node, ast.ImportFrom) and node.module == "trl":
            trl_line = node.lineno
    assert call_line is not None and trl_line is not None and call_line < trl_line


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
