"""Multi-process Gloo regression tests for collective-order and sub-world portability fixes (T2-1, T2-2, T2-3)."""

from __future__ import annotations

import datetime
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.deepep import backends as backends_mod
from halo.distributed.expert_parallel.deepep.capacity import (
    CapacityScope,
    _has_non_text_forward_inputs,
)
from halo.runtime import collectives, consensus
from tests.common.gloo import run_gloo_ranks

_TIMEOUT = datetime.timedelta(seconds=30)


def _worker_gloo_companion_consensus(rank: int, fail_rank: int) -> None:
    """Rank ``fail_rank`` fails ``dist.new_group(backend='gloo')``; every rank must agree to drop Gloo."""
    collectives.clear_companion_groups()
    real_new_group = dist.new_group

    def flaky_new_group(*args, **kwargs):
        if rank == fail_rank:
            raise RuntimeError("simulated Gloo TCP init failure")
        # Return a lightweight dummy handle so the failing rank does not block real_new_group's store rendezvous.
        return object()

    with (
        patch.object(collectives.dist, "get_backend", return_value=dist.Backend.NCCL),
        patch.object(collectives, "collective_device", return_value=torch.device("cpu")),
        patch.object(collectives.dist, "new_group", side_effect=flaky_new_group),
    ):
        collectives.init_companion_groups(_TIMEOUT)
        # Because rank `fail_rank` failed, EVERY rank must drop `_world_gloo_group` to None.
        assert collectives._world_gloo_group is None

    # Repeat with both ranks succeeding -> both ranks hold a companion group.
    with (
        patch.object(collectives.dist, "get_backend", return_value=dist.Backend.NCCL),
        patch.object(collectives, "collective_device", return_value=torch.device("cpu")),
        patch.object(collectives.dist, "new_group", side_effect=real_new_group),
    ):
        collectives.init_companion_groups(_TIMEOUT)
        assert collectives._world_gloo_group is not None
    collectives.clear_companion_groups()


def test_gloo_companion_creation_agrees_across_ranks_on_single_rank_failure():
    run_gloo_ranks(_worker_gloo_companion_consensus, 2, 1, pg_timeout=_TIMEOUT)


def _worker_capacity_prefetch_no_deadlock(rank: int) -> None:
    """Verify rank-uniform prefetch decisions across asymmetric multimodal and unpadded batches (T2-2, F-06)."""
    world_gloo = dist.new_group(backend="gloo", timeout=_TIMEOUT)
    scope = CapacityScope()
    fake_ep_group = object()
    gid = id(fake_ep_group)
    scope.arm_prefetch(fake_ep_group, gid, world_gloo)

    # Case 1: Rank 0 sends text-only input_ids (4096), rank 1 sends pixel_values_videos (4096 -> expands to 5000).
    # Both ranks must agree consume_prefetch() -> None and enter the fallback all_reduce together.
    scope.bump()
    if rank == 0:
        kwargs = {"input_ids": torch.zeros(1, 4096, dtype=torch.long)}
        local_num_tokens = 4096
    else:
        kwargs = {
            "input_ids": torch.zeros(1, 4096, dtype=torch.long),
            "pixel_values_videos": torch.zeros(1, 3, 2, 2),
        }
        local_num_tokens = 5000
    scope.begin_forward(int(kwargs["input_ids"].numel()), has_vision=_has_non_text_forward_inputs(kwargs))
    assert scope.consume_prefetch(gid, local_num_tokens) is None
    # Both ranks enter the fallback all_reduce cleanly without deadlocking.
    fallback = torch.tensor([local_num_tokens], device="cpu", dtype=torch.int64)
    dist.all_reduce(fallback, op=dist.ReduceOp.MAX, group=world_gloo)
    assert int(fallback.item()) == 5000

    # Case 2: Rank 0 sends input_ids, rank 1 sends inputs_embeds only (no input_ids) -> both fall back cleanly.
    scope.bump()
    if rank == 0:
        kwargs2 = {"input_ids": torch.zeros(1, 2048, dtype=torch.long)}
        local2 = 2048
    else:
        kwargs2 = {"inputs_embeds": torch.zeros(1, 2500, 4)}
        local2 = 2500
    ids2 = kwargs2.get("input_ids")
    scope.begin_forward(
        int(ids2.numel()) if isinstance(ids2, torch.Tensor) else 0, has_vision=_has_non_text_forward_inputs(kwargs2)
    )
    assert scope.consume_prefetch(gid, local2) is None

    # Case 3: Rank 0 has num_tokens == expected_local (4096), rank 1 unpads to 3500 < 4096.
    # Both ranks must uniformly accept prefetched=4096 (no rank-local mismatch divergence / deadlock).
    scope.bump()
    scope.begin_forward(4096, has_vision=False)
    local3 = 4096 if rank == 0 else 3500
    assert scope.consume_prefetch(gid, local3) == 4096
    scope.clear()


def test_capacity_prefetch_rank_uniform_no_deadlock():
    run_gloo_ranks(_worker_capacity_prefetch_no_deadlock, 2, pg_timeout=_TIMEOUT)


def test_deepep_internode_fallback_num_sms_scales_with_device():
    for num_sms, expected in ((24, 4), (48, 8), (132, 22), (148, 24), (188, 30), (256, 32)):
        props = SimpleNamespace(multi_processor_count=num_sms)
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "get_device_properties", return_value=props),
        ):
            assert backends_mod._internode_fallback_num_sms() == expected


def test_rank_consensus_uses_gloo_companion_when_available():
    fake_gloo = object()
    called_groups: list[object] = []

    def fake_all_reduce(tensor, op=None, group=None):
        called_groups.append((tensor.device.type, group))
        tensor.fill_(2)

    with (
        patch.object(consensus, "is_multi_rank_run", return_value=True),
        patch.object(consensus, "gloo_group_for", return_value=fake_gloo),
        patch.object(consensus.dist, "all_reduce", side_effect=fake_all_reduce),
        patch.object(consensus.dist, "get_world_size", return_value=2),
    ):
        verdict = consensus.rank_consensus(True, group=None)
    assert verdict == consensus.RankConsensus(all_ok=True, any_ok=True)
    assert called_groups == [("cpu", fake_gloo)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
