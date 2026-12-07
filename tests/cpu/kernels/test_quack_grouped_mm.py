"""CPU unit tests for QuACK multi-arch grouped GEMM gating, M1 fail-closed patch, M2 fail-loud errors,
cu_seqlens reuse, thin dispatch, and SM90 dynamic scheduler."""

from __future__ import annotations

import logging
import sys
import types
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer import compute as compute_mod
from halo.kernels import grouped_mm as gm
from halo.kernels import quack_grouped_mm as qg
from halo.kernels.grouped_mm_split import grouped_mm_split_backward
from halo.kernels.moe_route_sort import get_cu_seqlens, sort_routing_by_expert


def test_quack_grouped_mm_arch_and_ep_gating(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(qg, "_import_quack_gemm", lambda: object())
    monkeypatch.setattr(qg, "_ensure_quack_064_ragged_tma_patch", lambda _idx: qg.PATCH_STATE_PATCHED)

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("HALO_QUACK_SM90_DYNAMIC", raising=False)
    monkeypatch.delenv("HALO_QUACK_CLC_SCHEDULER", raising=False)
    for cap in ((9, 0), (10, 0), (10, 3), (12, 0), (12, 1)):
        monkeypatch.setattr(qg, "device_capability", lambda _idx=None, c=cap: c)
        monkeypatch.delenv("HALO_QUACK_GROUPED_MM", raising=False)
        expected_default = cap != (12, 1)
        # Default ON for every ep_size on SM90, SM100/103 and SM120; opt-in on unmeasured SM121.
        for ep_size in (1, 2, 4, 8):
            assert qg.use_quack_grouped_mm(0, ep_size=ep_size) is expected_default
        assert qg.quack_grouped_mm_enabled(0) is expected_default
        # Pure DP (WORLD_SIZE > 1, ep_size == 1) retains the same default on every arch.
        monkeypatch.setenv("WORLD_SIZE", "8")
        assert qg.use_quack_grouped_mm(0, ep_size=1) is expected_default
        monkeypatch.delenv("WORLD_SIZE", raising=False)
        # Kill-switch HALO_QUACK_GROUPED_MM=0 disables QuACK everywhere.
        monkeypatch.setenv("HALO_QUACK_GROUPED_MM", "0")
        for ep_size in (1, 2, 8):
            assert qg.use_quack_grouped_mm(0, ep_size=ep_size) is False
        assert qg.quack_grouped_mm_enabled(0) is False
        # Explicit opt-in HALO_QUACK_GROUPED_MM=1 enables all supported caps including SM121.
        monkeypatch.setenv("HALO_QUACK_GROUPED_MM", "1")
        for ep_size in (1, 2, 8):
            assert qg.use_quack_grouped_mm(0, ep_size=ep_size) is True
        assert qg._use_dynamic_scheduler(0) is (cap in ((10, 0), (10, 3)))
        assert qg._use_dynamic_scheduler(0, ep_size=2) is (cap in ((10, 0), (10, 3)))

    # Unsupported capability (e.g. SM80) stays off even when flag is set.
    monkeypatch.setattr(qg, "device_capability", lambda _idx=None: (8, 0))
    monkeypatch.setenv("HALO_QUACK_GROUPED_MM", "1")
    assert qg.use_quack_grouped_mm(0) is False
    assert qg.use_quack_grouped_mm(0, ep_size=2) is False

    # Missing package returns False cleanly.
    monkeypatch.setattr(qg, "device_capability", lambda _idx=None: (12, 0))
    monkeypatch.setattr(qg, "_import_quack_gemm", lambda: None)
    assert qg.use_quack_grouped_mm(0) is False


def test_quack_schedule_per_arch_and_clc_flag(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(qg, "_import_quack_gemm", lambda: object())
    monkeypatch.setattr(qg, "_ensure_quack_064_ragged_tma_patch", lambda _idx: qg.PATCH_STATE_PATCHED)
    monkeypatch.delenv("HALO_QUACK_GROUPED_MM", raising=False)
    monkeypatch.delenv("HALO_QUACK_CLC_SCHEDULER", raising=False)

    for cap in ((10, 0), (10, 3), (12, 0), (12, 1)):
        monkeypatch.setattr(qg, "device_capability", lambda _idx=None, c=cap: c)
        assert qg.use_quack_grouped_mm(0, ep_size=2) is (cap != (12, 1))
        s_ep1 = qg.resolve_quack_schedule(0, varlen_m=True, ep_size=1)
        s_ep2 = qg.resolve_quack_schedule(0, varlen_m=True, ep_size=2)
        s_ep8 = qg.resolve_quack_schedule(0, varlen_m=False, ep_size=8)
        assert s_ep2 == s_ep1
        assert s_ep8 == s_ep1
        assert s_ep2.dynamic_scheduler is True
        if cap in ((10, 0), (10, 3)):
            assert (s_ep2.tile_m, s_ep2.tile_n, s_ep2.cluster_m, s_ep2.cluster_n) == (256, 256, 2, 1)
        else:
            assert (s_ep2.tile_m, s_ep2.tile_n, s_ep2.cluster_m, s_ep2.cluster_n) == (128, 128, 1, 1)

    # SM100/103 honours HALO_QUACK_CLC_SCHEDULER=0 while keeping 256x256 2-CTA schedule.
    monkeypatch.setenv("HALO_QUACK_CLC_SCHEDULER", "0")
    assert qg.quack_clc_scheduler_enabled() is False
    for cap in ((10, 0), (10, 3)):
        monkeypatch.setattr(qg, "device_capability", lambda _idx=None, c=cap: c)
        s_noclc = qg.resolve_quack_schedule(0, varlen_m=True, ep_size=2)
        assert (s_noclc.tile_m, s_noclc.tile_n, s_noclc.cluster_m, s_noclc.cluster_n) == (256, 256, 2, 1)
        assert s_noclc.dynamic_scheduler is False
    monkeypatch.delenv("HALO_QUACK_CLC_SCHEDULER", raising=False)
    assert qg.quack_clc_scheduler_enabled() is True


def test_quack_sm90_dynamic_scheduler_gating_cache_key_and_semaphore(monkeypatch, caplog):
    qg.clear_quack_fast_cache()
    monkeypatch.setattr(qg, "_sm90_tile_semaphores", {})
    monkeypatch.setattr(qg, "_warned_sm90_dynamic", False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(qg, "_import_quack_gemm", lambda: object())
    monkeypatch.setattr(qg, "_ensure_quack_064_ragged_tma_patch", lambda _idx: qg.PATCH_STATE_PATCHED)
    monkeypatch.setattr(qg, "device_capability", lambda _idx=None: (9, 0))
    monkeypatch.delenv("HALO_QUACK_GROUPED_MM", raising=False)
    monkeypatch.delenv("HALO_QUACK_SM90_DYNAMIC", raising=False)

    thr = qg.SM90_DYNAMIC_MIN_ROWS_PER_EXPERT
    assert thr == 2048
    assert qg.quack_sm90_dynamic_mode() == "auto"

    # SM90 auto: STATIC below M/E_local == 2048, DYNAMIC at and above 2048 (exact boundary).
    s_below = qg.resolve_quack_schedule(0, varlen_m=True, ep_size=1, total_rows=32 * thr - 1, num_experts=32)
    s_at = qg.resolve_quack_schedule(0, varlen_m=True, ep_size=1, total_rows=32 * thr, num_experts=32)
    s_above = qg.resolve_quack_schedule(0, varlen_m=False, ep_size=2, total_rows=16 * (thr + 512), num_experts=16)
    s_empty = qg.resolve_quack_schedule(0, varlen_m=True, ep_size=1, total_rows=0, num_experts=32)
    s_zero_e = qg.resolve_quack_schedule(0, varlen_m=True, ep_size=1, total_rows=4096, num_experts=0)
    assert (s_below.tile_m, s_below.tile_n, s_below.cluster_m, s_below.cluster_n) == (128, 192, 2, 1)
    assert s_below.dynamic_scheduler is False
    assert s_at.dynamic_scheduler is True
    assert s_above == s_at
    assert s_empty.dynamic_scheduler is False
    assert s_zero_e.dynamic_scheduler is False
    assert qg._use_dynamic_scheduler(0, ep_size=1, total_rows=32 * thr - 1, num_experts=32) is False
    assert qg._use_dynamic_scheduler(0, ep_size=1, total_rows=32 * thr, num_experts=32) is True

    # HALO_QUACK_SM90_DYNAMIC=1 forces dynamic regardless of M/E_local.
    monkeypatch.setenv("HALO_QUACK_SM90_DYNAMIC", "1")
    assert qg.quack_sm90_dynamic_mode() == "1"
    s_forced = qg.resolve_quack_schedule(0, varlen_m=True, ep_size=1, total_rows=16, num_experts=32)
    assert (s_forced.cluster_m, s_forced.cluster_n, s_forced.dynamic_scheduler) == (2, 1, True)
    assert qg._use_dynamic_scheduler(0, ep_size=2, total_rows=16, num_experts=16) is True

    # HALO_QUACK_SM90_DYNAMIC=0 forces static regardless of M/E_local.
    monkeypatch.setenv("HALO_QUACK_SM90_DYNAMIC", "0")
    assert qg.quack_sm90_dynamic_mode() == "0"
    s_off = qg.resolve_quack_schedule(0, varlen_m=True, ep_size=2, total_rows=16 * 8192, num_experts=16)
    assert (s_off.cluster_m, s_off.cluster_n, s_off.dynamic_scheduler) == (2, 1, False)
    assert qg._use_dynamic_scheduler(0, ep_size=2, total_rows=16 * 8192, num_experts=16) is False

    # Invalid HALO_QUACK_SM90_DYNAMIC warns once and falls back to auto.
    monkeypatch.setenv("HALO_QUACK_SM90_DYNAMIC", "bogus")
    with caplog.at_level(logging.WARNING, logger=qg.__name__):
        assert qg.quack_sm90_dynamic_mode() == "auto"
        assert qg.quack_sm90_dynamic_mode() == "auto"
    sm90_warnings = [rec.message for rec in caplog.records if "HALO_QUACK_SM90_DYNAMIC" in rec.message]
    assert len(sm90_warnings) == 1
    monkeypatch.delenv("HALO_QUACK_SM90_DYNAMIC", raising=False)

    # Fast-plan cache: verifies cache separation across M/E threshold (both STATIC and DYNAMIC stay resident),
    # plan caching when scheduler_static is None, per-launch zeroing, and stream isolation.
    stream_id = [101]
    monkeypatch.setattr(qg, "_current_cuda_stream_id", lambda _idx: stream_id[0])

    orig_zeros = torch.zeros

    def _cpu_backed_zeros(*shape, dtype=None, device=None):
        return orig_zeros(*shape, dtype=dtype)

    monkeypatch.setattr(qg.torch, "zeros", _cpu_backed_zeros)

    dispatch_calls: list[tuple] = []
    warm_calls: list[tuple] = []

    def _compiled_fn(*args):
        sched_arg = args[5]
        sem = sched_arg[3]
        if sem is not None:
            assert int(sem.item()) == 0
            sem.fill_(77)
        warm_calls.append((sched_arg[1], sem.data_ptr() if sem is not None else None))

    def _gemm_dispatch(*args, **kwargs):
        sem = args[4]
        is_dyn = kwargs["is_dynamic_persistent"]
        if is_dyn:
            assert sem is not None and int(sem.item()) == 0
            sem.fill_(55)
        else:
            assert sem is None
        dispatch_calls.append((args[5:9], is_dyn, sem.data_ptr() if sem is not None else None))
        return SimpleNamespace(
            compiled_fn=_compiled_fn,
            epi_static=("epi",),
            scheduler_static=None if is_dyn else ("sched_static", 132, 8, None),
            max_active_clusters=66,
        )

    def _make_sched(max_clusters, swizzle, sem, perm):
        return ("sched", max_clusters, swizzle, sem)

    monkeypatch.setattr(
        qg,
        "_import_quack_fast_api",
        lambda: (_gemm_dispatch, _make_sched, lambda cu: ("vm", cu), lambda cu: ("vk", cu), 9),
    )

    class _FakeCudaTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda", 0)

    w = orig_zeros(4, 128, 128, dtype=torch.bfloat16)
    cu = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int32)

    def _run(m: int, ep_size: int, *, total_rows: int | None = None, num_experts: int | None = None) -> None:
        a = orig_zeros(m, 128, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
        out = orig_zeros(m, 128, dtype=torch.bfloat16)
        assert (
            qg._launch_quack_fast(
                a,
                w.mT,
                out,
                cu,
                varlen_m=True,
                b_row_major=True,
                ep_size=ep_size,
                total_rows=total_rows,
                num_experts=num_experts,
            )
            is True
        )

    _run(16, ep_size=2, total_rows=4 * thr - 1, num_experts=4)  # cold STATIC
    _run(16, ep_size=2, total_rows=4 * thr, num_experts=4)  # cold DYNAMIC on stream 101
    _run(24, ep_size=2, total_rows=4 * 1024, num_experts=4)  # warm STATIC
    _run(48, ep_size=2, total_rows=4 * 4096, num_experts=4)  # warm DYNAMIC on stream 101
    stream_id[0] = 202
    _run(40, ep_size=2, total_rows=4 * 4096, num_experts=4)  # warm DYNAMIC on stream 202 (distinct semaphore)

    assert [(c, d) for c, d, _ in dispatch_calls] == [
        ((128, 192, 2, 1), False),
        ((128, 192, 2, 1), True),
    ]
    assert len(warm_calls) == 3
    assert [mc for mc, _ in warm_calls] == [132, 66, 66]
    assert warm_calls[0][1] is None  # STATIC plan uses no semaphore
    assert warm_calls[1][1] == dispatch_calls[1][2]  # stream 101 reuses stream 101 semaphore
    assert warm_calls[2][1] != warm_calls[1][1]  # stream 202 gets its own semaphore buffer
    qg.clear_quack_fast_cache()


def test_sort_routing_precomputes_cu_seqlens_once_for_fwd_and_bwd(monkeypatch):
    experts = torch.tensor([[0, 2], [1, 0], [2, 1]], dtype=torch.long)
    weights = torch.full((3, 2), 0.5, dtype=torch.float32, requires_grad=True)
    _, _, _, offs, _ = sort_routing_by_expert(experts, weights, num_local_experts=3, counts=None)
    cu = get_cu_seqlens(offs)
    assert cu is not None
    assert torch.equal(cu, torch.tensor([0, 2, 4, 6], dtype=torch.int32))
    assert torch.equal(offs, torch.tensor([2, 4, 6], dtype=torch.int32))

    # _offs_to_cu_seqlens must never be called when offs came from sort_routing_by_expert.
    def _forbid_pad(_offs):
        raise AssertionError("_offs_to_cu_seqlens should not be called when cu_seqlens is precomputed")

    monkeypatch.setattr(qg, "_offs_to_cu_seqlens", _forbid_pad)
    seen_cu: list[torch.Tensor | None] = []

    def _fake_2d3d(a, b, o, *, cu_seqlens=None, **_kw):
        seen_cu.append(cu_seqlens)
        return torch.cat([a[cu_seqlens[i] : cu_seqlens[i + 1]] @ b[i] for i in range(b.shape[0])], dim=0)

    def _fake_2d2d(a, b, o, *, cu_seqlens=None, **_kw):
        seen_cu.append(cu_seqlens)
        return torch.stack(
            [
                a[:, cu_seqlens[i] : cu_seqlens[i + 1]] @ b[cu_seqlens[i] : cu_seqlens[i + 1]]
                for i in range(o.shape[0])
            ],
            dim=0,
        )

    monkeypatch.setattr(gm, "can_run_quack_grouped_mm", lambda *_a, **_kw: True)
    monkeypatch.setattr(gm, "quack_grouped_mm_2d3d", _fake_2d3d)
    monkeypatch.setattr(gm, "quack_grouped_mm_2d2d", _fake_2d2d)

    x = torch.randn(6, 4, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(3, 4, 4, dtype=torch.bfloat16, requires_grad=True)
    out = gm.grouped_mm(x, w, offs=offs)
    out.sum().backward()
    assert len(seen_cu) == 3  # fwd + dgrad + wgrad
    assert all(c is cu for c in seen_cu)

    # Also verify split-backward path preserves the same cu_seqlens without re-padding.
    seen_cu.clear()
    x2 = torch.randn(6, 4, dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(3, 4, 4, dtype=torch.bfloat16, requires_grad=True)
    grouped_mm_split_backward(x2, w2, offs=offs, ep_size=2).sum().backward()
    assert len(seen_cu) == 3
    assert all(c is cu for c in seen_cu)


def test_fast_plan_cache_is_shape_invariant_across_unseen_m(monkeypatch):
    qg.clear_quack_fast_cache()
    monkeypatch.setattr(qg, "device_capability", lambda _idx=None: (9, 0))
    monkeypatch.setattr(qg, "_ensure_quack_064_ragged_tma_patch", lambda _idx: qg.PATCH_STATE_PATCHED)

    cold_calls = 0
    fast_calls = 0

    def _compiled_fn(*args):
        nonlocal fast_calls
        fast_calls += 1
        assert len(args) == 9

    def _gemm_dispatch(*_args, **_kwargs):
        nonlocal cold_calls
        cold_calls += 1
        return SimpleNamespace(
            compiled_fn=_compiled_fn,
            epi_static=("epi",),
            scheduler_static=("sched_full",),
            max_active_clusters=132,
        )

    monkeypatch.setattr(
        qg,
        "_import_quack_fast_api",
        lambda: (
            _gemm_dispatch,
            lambda mc, sw, sem, perm: ("sched", mc, sw),
            lambda cu: ("vm", cu),
            lambda cu: ("vk", cu),
            9,
        ),
    )

    class _FakeCudaTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda", 0)

    w = torch.zeros(4, 128, 128, dtype=torch.bfloat16)
    cu = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int32)
    monkeypatch.delenv("HALO_QUACK_SM90_DYNAMIC", raising=False)
    for m in (16, 24, 32):
        a = torch.zeros(m, 128, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
        out = torch.zeros(m, 128, dtype=torch.bfloat16)
        assert qg._launch_quack_fast(a, w.mT, out, cu, varlen_m=True, b_row_major=True, ep_size=2) is True

    assert cold_calls == 1
    assert fast_calls == 2
    qg.clear_quack_fast_cache()


def test_quack_runtime_error_propagates_with_kill_switch_hint(monkeypatch):
    """M2: a non-OOM QuACK runtime error fails loudly instead of silently disabling QuACK on one rank."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(qg, "_import_quack_gemm", lambda: object())
    monkeypatch.setattr(qg, "_ensure_quack_064_ragged_tma_patch", lambda _idx: qg.PATCH_STATE_PATCHED)
    monkeypatch.setattr(qg, "device_capability", lambda _idx=None: (9, 0))
    monkeypatch.setenv("HALO_QUACK_GROUPED_MM", "1")
    monkeypatch.setattr(gm, "can_run_quack_grouped_mm", lambda *_a, **_kw: True)

    def _broken_fast(*_args, **_kwargs):
        raise RuntimeError("simulated CuTe-DSL JIT compile failure")

    def _forbid_torch_fallback(*_args, **_kwargs):
        raise AssertionError("M2: must not silently fall back to F.grouped_mm on a QuACK runtime error")

    monkeypatch.setattr(qg, "_launch_quack_fast", _broken_fast)
    monkeypatch.setattr(F, "grouped_mm", _forbid_torch_fallback)

    a = torch.zeros((4, 8), dtype=torch.bfloat16)
    b = torch.zeros((2, 8, 8), dtype=torch.bfloat16)
    offs = torch.tensor([2, 4], dtype=torch.int32)

    with pytest.raises(RuntimeError, match="HALO_QUACK_GROUPED_MM=0") as exc_info:
        gm.dispatch_grouped_mm(a, b, offs)
    assert "simulated CuTe-DSL JIT compile failure" in str(exc_info.value)


def test_quack_runtime_oom_is_not_swallowed(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(qg, "_import_quack_gemm", lambda: object())
    monkeypatch.setattr(qg, "_ensure_quack_064_ragged_tma_patch", lambda _idx: qg.PATCH_STATE_PATCHED)
    monkeypatch.setattr(qg, "device_capability", lambda _idx=None: (9, 0))
    monkeypatch.setenv("HALO_QUACK_GROUPED_MM", "1")
    monkeypatch.setattr(gm, "can_run_quack_grouped_mm", lambda *_a, **_kw: True)

    def _oom_fast(*_args, **_kwargs):
        raise torch.cuda.OutOfMemoryError("simulated OOM")

    monkeypatch.setattr(qg, "_launch_quack_fast", _oom_fast)
    a = torch.zeros((4, 8), dtype=torch.bfloat16)
    b = torch.zeros((2, 8, 8), dtype=torch.bfloat16)
    offs = torch.tensor([2, 4], dtype=torch.int32)

    with pytest.raises(torch.cuda.OutOfMemoryError, match="simulated OOM"):
        gm.dispatch_grouped_mm(a, b, offs)


def _make_fake_quack(version: str, *, fixed_source: bool = False):
    quack_mod = types.ModuleType("quack")
    quack_mod.__version__ = version
    cu_mod = types.ModuleType("quack.copy_utils")
    cu_mod.BIG_INT = 2**30
    cu_mod.MAX_INT = 2**31 - 1
    cu_mod.BIG_INT_INV = 2**64 // (2**30)

    BIG_INT = cu_mod.BIG_INT
    MAX_INT = cu_mod.MAX_INT

    if fixed_source:

        def create_ragged_tensor_for_tma(T, ragged_dim=0, ptr_shift=False, *, loc=None, ip=None):
            return (
                "fixed",
                T.shape[:ragged_dim] + (BIG_INT,) + T.shape[ragged_dim + 1 :] + (BIG_INT + 1, T.shape[ragged_dim] + 1),
            )
    else:

        def create_ragged_tensor_for_tma(T, ragged_dim=0, ptr_shift=False, *, loc=None, ip=None):
            return ("orig", T.shape[:ragged_dim] + (BIG_INT,) + T.shape[ragged_dim + 1 :] + (MAX_INT, MAX_INT))

    cu_mod.create_ragged_tensor_for_tma = create_ragged_tensor_for_tma

    cache_pkg = types.ModuleType("quack.cache")
    jit_mod = types.ModuleType("quack.cache.jit")
    jit_mod._compute_source_fingerprint = lambda: "deadbeef"
    gemm_mod = types.ModuleType("quack.gemm")
    cleared: list[bool] = []
    gemm_mod._compile_gemm = SimpleNamespace(cache_clear=lambda: cleared.append(True))

    cutlass_mod = types.ModuleType("cutlass")
    cute_mod = types.ModuleType("cutlass.cute")
    cute_mod.rank = lambda t: len(t.shape)
    cute_mod.make_layout = lambda shape, stride=None: (shape, stride)
    cute_mod.make_tensor = lambda it, layout: (it, layout)
    cute_mod.domain_offset = lambda off, t: SimpleNamespace(iterator=("shifted", off, t.iterator))
    dsl_mod = types.ModuleType("cutlass.cutlass_dsl")
    dsl_mod.dsl_user_op = lambda fn: fn

    mods = {
        "quack": quack_mod,
        "quack.copy_utils": cu_mod,
        "quack.cache": cache_pkg,
        "quack.cache.jit": jit_mod,
        "quack.gemm": gemm_mod,
        "cutlass": cutlass_mod,
        "cutlass.cute": cute_mod,
        "cutlass.cutlass_dsl": dsl_mod,
    }
    return mods, cu_mod, jit_mod, cleared


def test_quack_064_ragged_tma_patch_gating_and_cache_salt(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    # Unsupported caps (e.g. SM80) report UNUSABLE without touching quack even on 0.6.4.
    mods, cu_mod, jit_mod, _ = _make_fake_quack("0.6.4")
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.setattr(qg, "_quack_064_ragged_tma_state", None)
    monkeypatch.setattr(qg, "device_capability", lambda _idx=None: (8, 0))
    assert qg._ensure_quack_064_ragged_tma_patch(0) == qg.PATCH_STATE_UNUSABLE
    assert jit_mod._compute_source_fingerprint() == "deadbeef"

    # A newer upstream release with fixed source returns FIXED_UPSTREAM without patching.
    for cap in ((9, 0), (10, 3), (12, 0)):
        mods, cu_mod, jit_mod, _ = _make_fake_quack("0.6.5", fixed_source=True)
        for k, v in mods.items():
            monkeypatch.setitem(sys.modules, k, v)
        monkeypatch.setattr(qg, "_quack_064_ragged_tma_state", None)
        monkeypatch.setattr(qg, "device_capability", lambda _idx=None, c=cap: c)
        assert qg._ensure_quack_064_ragged_tma_patch(0) == qg.PATCH_STATE_FIXED_UPSTREAM
        assert jit_mod._compute_source_fingerprint() == "deadbeef"

    # Older/unfixed non-0.6.4 version that still contains (MAX_INT, MAX_INT) fails closed as UNUSABLE.
    mods, cu_mod, jit_mod, _ = _make_fake_quack("0.4.1", fixed_source=False)
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.setattr(qg, "_quack_064_ragged_tma_state", None)
    monkeypatch.setattr(qg, "device_capability", lambda _idx=None: (10, 0))
    assert qg._ensure_quack_064_ragged_tma_patch(0) == qg.PATCH_STATE_UNUSABLE
    assert jit_mod._compute_source_fingerprint() == "deadbeef"

    # quack 0.6.4 on all supported caps (SM90, SM100/103, SM120/121) MUST patch, salt fingerprint, and clear cache.
    for cap in ((9, 0), (10, 0), (10, 3), (12, 0), (12, 1)):
        mods, cu_mod, jit_mod, cleared = _make_fake_quack("0.6.4", fixed_source=False)
        for k, v in mods.items():
            monkeypatch.setitem(sys.modules, k, v)
        monkeypatch.setattr(qg, "_quack_064_ragged_tma_state", None)
        monkeypatch.setattr(qg, "device_capability", lambda _idx=None, c=cap: c)
        assert qg._ensure_quack_064_ragged_tma_patch(0) == qg.PATCH_STATE_PATCHED
        assert jit_mod._compute_source_fingerprint() == f"deadbeef{qg._QUACK_243_FINGERPRINT_SALT}"
        assert cleared == [True]
        fake_t = SimpleNamespace(shape=(256, 63), stride=(1, 256), iterator="ptr")
        _, (shape, stride) = cu_mod.create_ragged_tensor_for_tma(fake_t, ragged_dim=1, ptr_shift=False)
        assert shape == (256, cu_mod.BIG_INT, cu_mod.BIG_INT + 1, 64)
        assert stride == (1, 256, cu_mod.BIG_INT_INV - 256, 256)
        # Idempotent on second call.
        assert qg._ensure_quack_064_ragged_tma_patch(0) == qg.PATCH_STATE_PATCHED


def test_quack_064_patch_failure_routes_to_torch_fallback(monkeypatch, caplog):
    """M1: when the 0.6.4 patch cannot be verified/applied, use_quack_grouped_mm returns False and dispatch
    routes cleanly to F.grouped_mm without launching an unpatched QuACK kernel."""
    mods, _, _, _ = _make_fake_quack("0.6.4", fixed_source=True)  # unexpected source on 0.6.4
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.setattr(qg, "_quack_064_ragged_tma_state", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(qg, "_import_quack_gemm", lambda: object())
    monkeypatch.setattr(qg, "device_capability", lambda _idx=None: (10, 0))
    monkeypatch.setenv("HALO_QUACK_GROUPED_MM", "1")

    sentinel = torch.ones((4, 128), dtype=torch.bfloat16)
    torch_calls = 0

    def _fake_torch_grouped_mm(a, b, offs=None):
        nonlocal torch_calls
        torch_calls += 1
        return sentinel

    def _forbid_quack(*_args, **_kwargs):
        raise AssertionError("M1: QuACK must not launch when patch state is UNUSABLE")

    monkeypatch.setattr(F, "grouped_mm", _fake_torch_grouped_mm)
    monkeypatch.setattr(gm, "quack_grouped_mm_2d3d", _forbid_quack)

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

        @property
        def device(self):  # type: ignore[override]
            return torch.device("cuda", 0)

    a = torch.zeros((4, 128), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    b = torch.zeros((2, 128, 128), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    offs = torch.tensor([2, 4], dtype=torch.int32)

    with caplog.at_level(logging.WARNING, logger=qg.__name__):
        assert qg.use_quack_grouped_mm(0) is False
        out = gm.dispatch_grouped_mm(a, b, offs)

    assert out is sentinel
    assert torch_calls == 1
    assert qg.quack_ragged_tma_patch_state(0) == qg.PATCH_STATE_UNUSABLE
    assert any("disabling QuACK grouped GEMM" in rec.message for rec in caplog.records)


def test_sm90_warmup_caches_both_static_and_dynamic_plans(monkeypatch):
    """``_warm_expert_kernels`` on SM90 warms both STATIC and DYNAMIC QuACK plan keys before DeepEP."""
    qg.clear_quack_fast_cache()
    monkeypatch.setattr(qg, "_sm90_tile_semaphores", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(qg, "_import_quack_gemm", lambda: object())
    monkeypatch.setattr(qg, "_ensure_quack_064_ragged_tma_patch", lambda _idx: qg.PATCH_STATE_PATCHED)
    monkeypatch.setattr(qg, "_current_cuda_stream_id", lambda _idx: 101)
    monkeypatch.setattr(qg, "device_capability", lambda _idx=None: (9, 0))
    monkeypatch.delenv("HALO_QUACK_GROUPED_MM", raising=False)
    monkeypatch.delenv("HALO_QUACK_SM90_DYNAMIC", raising=False)

    # Gate checks for needs_sm90_dynamic_warmup across env knobs and architectures.
    assert qg.needs_sm90_dynamic_warmup(0, ep_size=1) is True
    assert qg.needs_sm90_dynamic_warmup(0, ep_size=2) is True
    monkeypatch.setenv("HALO_QUACK_SM90_DYNAMIC", "0")
    assert qg.needs_sm90_dynamic_warmup(0, ep_size=2) is False
    monkeypatch.setenv("HALO_QUACK_SM90_DYNAMIC", "1")
    assert qg.needs_sm90_dynamic_warmup(0, ep_size=2) is False
    monkeypatch.delenv("HALO_QUACK_SM90_DYNAMIC", raising=False)
    monkeypatch.setenv("HALO_QUACK_GROUPED_MM", "0")
    assert qg.needs_sm90_dynamic_warmup(0, ep_size=2) is False
    monkeypatch.delenv("HALO_QUACK_GROUPED_MM", raising=False)
    for other_cap in ((10, 0), (10, 3), (12, 0)):
        monkeypatch.setattr(qg, "device_capability", lambda _idx=None, c=other_cap: c)
        assert qg.needs_sm90_dynamic_warmup(0, ep_size=2) is False
    monkeypatch.setattr(qg, "device_capability", lambda _idx=None: (9, 0))

    # End-to-end warm-up through EPExpertComputeMixin._warm_expert_kernels on mocked SM90.
    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

        @property
        def device(self):  # type: ignore[override]
            return torch.device("cuda", 0)

        def transpose(self, dim0, dim1):  # type: ignore[override]
            return super().transpose(dim0, dim1).as_subclass(_FakeCudaTensor)

    orig_zeros = torch.zeros
    orig_empty = torch.empty
    orig_arange = torch.arange
    orig_materialize = gm._materialize_grad_output
    orig_grouped_mm_grads = gm.grouped_mm_grads

    def _is_fake_cuda(dev) -> bool:
        return dev is not None and getattr(dev, "type", None) == "cuda"

    def _fake_zeros(*size, dtype=None, device=None, requires_grad=False, **kw):
        if _is_fake_cuda(device):
            t = orig_zeros(*size, dtype=dtype, **kw).as_subclass(_FakeCudaTensor)
            return t.requires_grad_(requires_grad)
        return orig_zeros(*size, dtype=dtype, device=device, requires_grad=requires_grad, **kw)

    def _fake_empty(*size, dtype=None, device=None, **kw):
        if _is_fake_cuda(device):
            return orig_empty(*size, dtype=dtype, **kw).as_subclass(_FakeCudaTensor)
        return orig_empty(*size, dtype=dtype, device=device, **kw)

    def _fake_arange(*args, dtype=None, device=None, **kw):
        if _is_fake_cuda(device):
            return orig_arange(*args, dtype=dtype, **kw)
        return orig_arange(*args, dtype=dtype, device=device, **kw)

    def _fake_materialize(grad_output: torch.Tensor) -> torch.Tensor:
        return orig_materialize(grad_output).as_subclass(_FakeCudaTensor)

    def _fake_grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a, needs_b, **kw):
        if mat_a is not None and not mat_a.is_cuda:
            mat_a = mat_a.as_subclass(_FakeCudaTensor)
        return orig_grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a, needs_b, **kw)

    monkeypatch.setattr(torch, "zeros", _fake_zeros)
    monkeypatch.setattr(torch, "empty", _fake_empty)
    monkeypatch.setattr(torch, "arange", _fake_arange)
    monkeypatch.setattr(gm, "_materialize_grad_output", _fake_materialize)
    monkeypatch.setattr(gm, "grouped_mm_grads", _fake_grouped_mm_grads)
    monkeypatch.setattr(torch.amp, "autocast", lambda *_a, **_kw: nullcontext())
    monkeypatch.setattr(torch.random, "fork_rng", lambda **_kw: nullcontext())
    monkeypatch.setattr(compute_mod, "warm_route_sort_kernels", lambda *_a, **_kw: None)
    monkeypatch.setattr(compute_mod, "warm_permute_kernels", lambda *_a, **_kw: None)
    monkeypatch.setattr(compute_mod, "fuse_wire_padding", lambda *_a, **_kw: False, raising=False)

    cold_dispatches: list[tuple] = []

    def _gemm_dispatch(*args, **kwargs):
        is_dyn = kwargs["is_dynamic_persistent"]
        cold_dispatches.append((args[5:9], is_dyn, kwargs["cu_seqlens_m"] is not None))
        return SimpleNamespace(
            compiled_fn=lambda *_a: None,
            epi_static=("epi",),
            scheduler_static=None if is_dyn else ("sched_static", 132, 8, None),
            max_active_clusters=66,
        )

    monkeypatch.setattr(
        qg,
        "_import_quack_fast_api",
        lambda: (
            _gemm_dispatch,
            lambda mc, sw, sem, perm: ("sched", mc, sw, sem),
            lambda cu: ("vm", cu),
            lambda cu: ("vk", cu),
            9,
        ),
    )

    class _StubLayer(compute_mod.EPExpertComputeMixin):
        def __init__(self, ep_size: int = 2):
            self.ep_size = ep_size
            self.experts_per_rank = 4
            self.expert_tp_size = 1
            self._use_grouped_mm = True
            self._expert_kernels_warmed = False
            self._expert_kernels_warmed_cpu = False
            self._expert_adapters_enabled = False
            self._lowp = None
            self.up_proj = nn.Parameter(orig_zeros((4, 128, 128), dtype=torch.bfloat16))
            self.down_proj = nn.Parameter(orig_zeros((4, 128, 128), dtype=torch.bfloat16))

        def expert_named_params(self):
            return [("up_proj", self.up_proj), ("down_proj", self.down_proj)]

        def _unpermute_bias(self):
            return None

        def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
            return gate_up

        def _grouped_expert_ffn(self, sorted_tokens, offs, sorted_expert_ids, output_dtype):
            return gm.grouped_mm(sorted_tokens, self.up_proj, offs=offs, ep_size=self.ep_size)

    fake_cuda_dev = SimpleNamespace(type="cuda", index=0)
    layer = _StubLayer(ep_size=2)
    layer._warm_expert_kernels(fake_cuda_dev, torch.bfloat16, hidden=128, top_k=2)

    static_sched = qg.resolve_quack_schedule(0, varlen_m=True, ep_size=2, total_rows=4 * 1024, num_experts=4)
    dynamic_sched = qg.resolve_quack_schedule(0, varlen_m=True, ep_size=2, total_rows=4 * 2048, num_experts=4)
    assert static_sched.dynamic_scheduler is False
    assert dynamic_sched.dynamic_scheduler is True

    # Both STATIC and DYNAMIC keys for fwd (varlen_m, b_rm=True), dgrad (varlen_m, b_rm=False), and wgrad (varlen_k)
    # must already be resident in _fast_plan_cache after warm-up.
    for sched in (static_sched, dynamic_sched):
        assert (0, True, torch.bfloat16, True, sched) in qg._fast_plan_cache
        assert (0, True, torch.bfloat16, False, sched) in qg._fast_plan_cache
        assert (0, False, torch.bfloat16, True, sched) in qg._fast_plan_cache
    assert len(cold_dispatches) == 6

    # A subsequent real call crossing M / E_local >= 2048 under default auto must hit cache with 0 cold compiles.
    a_big = orig_zeros(16, 128, dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    w_big = orig_zeros(4, 128, 128, dtype=torch.bfloat16)
    out_big = orig_zeros(16, 128, dtype=torch.bfloat16)
    cu_big = orig_arange(0, 5, dtype=torch.int32) * 4
    assert (
        qg._launch_quack_fast(
            a_big,
            w_big.mT,
            out_big,
            cu_big,
            varlen_m=True,
            b_row_major=True,
            ep_size=2,
            total_rows=4 * 2048,
            num_experts=4,
        )
        is True
    )
    assert len(cold_dispatches) == 6

    # Skip check: HALO_QUACK_SM90_DYNAMIC=0 warms STATIC only (3 cold dispatches).
    qg.clear_quack_fast_cache()
    cold_dispatches.clear()
    monkeypatch.setenv("HALO_QUACK_SM90_DYNAMIC", "0")
    _StubLayer(ep_size=2)._warm_expert_kernels(fake_cuda_dev, torch.bfloat16, hidden=128, top_k=2)
    assert len(cold_dispatches) == 3
    assert all(is_dyn is False for _, is_dyn, _ in cold_dispatches)
    monkeypatch.delenv("HALO_QUACK_SM90_DYNAMIC", raising=False)

    qg.clear_quack_fast_cache()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
