"""CPU unit tests for Inkling 2 relative-bias Triton attention options, tiles, and memory budgets."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.kernels import inkling2_relative_attention as rel_attn
from halo.kernels.inkling2_relative_attention import inkling2_triton_attn_enabled, supports_inkling2_relative_triton


def test_inkling2_triton_attn_env_flag(monkeypatch):
    fake_cuda_q = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, shape=(1, 48, 16, 128))
    monkeypatch.delenv("HALO_INKLING2_TRITON_ATTN", raising=False)
    assert inkling2_triton_attn_enabled() is True
    assert supports_inkling2_relative_triton(fake_cuda_q) is True
    monkeypatch.setenv("HALO_INKLING2_TRITON_ATTN", "0")
    assert inkling2_triton_attn_enabled() is False
    assert supports_inkling2_relative_triton(fake_cuda_q) is False
    monkeypatch.setenv("HALO_INKLING2_TRITON_ATTN", "1")
    assert inkling2_triton_attn_enabled() is True
    assert supports_inkling2_relative_triton(fake_cuda_q) is True


def test_rel_attn_tiles_sm121_and_smem_clamping():
    try:
        for cap, smem, expected_bwd in (
            ((12, 0), 99 * 1024, (64, 64, 8, 2)),
            ((12, 1), 99 * 1024, (64, 64, 8, 2)),
            ((9, 0), 228 * 1024, (64, 32, 4, 3)),
            ((10, 0), 228 * 1024, (64, 32, 4, 3)),
            ((13, 0), 99 * 1024, (64, 32, 4, 2)),
        ):
            rel_attn.device_capability.cache_clear()
            rel_attn.device_smem_optin_bytes.cache_clear()
            props = SimpleNamespace(shared_memory_per_block_optin=smem, shared_memory_per_block=48 * 1024)
            with (
                patch.object(torch.cuda, "get_device_capability", return_value=cap),
                patch.object(torch.cuda, "get_device_properties", return_value=props),
            ):
                assert rel_attn._fwd_tiles(128, torch.bfloat16, 0) == (64, 32, 4, 2)
                assert rel_attn._bwd_tiles(128, torch.bfloat16, 0) == expected_bwd
    finally:
        rel_attn.device_capability.cache_clear()
        rel_attn.device_smem_optin_bytes.cache_clear()


def test_split_dkv_budget_scales_with_vram():
    fake_cuda = SimpleNamespace(type="cuda", index=0)
    try:
        # H100 80 GB reports 81559 MiB (~79.6 GiB) and must keep the exact full budget.
        for mem_mib, exp_split_mib in (
            (16 * 1024, 204),
            (32 * 1024, 409),
            (81559, 1024),
            (80 * 1024, 1024),
            (288 * 1024, 1024),
        ):
            rel_attn.device_total_memory.cache_clear()
            props = SimpleNamespace(total_memory=mem_mib * 1024**2)
            with patch.object(torch.cuda, "get_device_properties", return_value=props):
                assert rel_attn._split_dkv_budget_bytes(fake_cuda) // (1024 * 1024) == exp_split_mib
    finally:
        rel_attn.device_total_memory.cache_clear()


def test_tma_tiles_and_kill_switch(monkeypatch):
    monkeypatch.delenv("HALO_INKLING2_TRITON_ATTN_TMA", raising=False)
    monkeypatch.delenv("HALO_INKLING2_BIAS_RING_DIRECT", raising=False)
    assert rel_attn.inkling2_triton_attn_tma_enabled() is True
    assert rel_attn.inkling2_bias_ring_direct_enabled() is True
    assert rank_uniform_settings()["HALO_INKLING2_BIAS_RING_DIRECT"] is True
    monkeypatch.setenv("HALO_INKLING2_TRITON_ATTN_TMA", "0")
    monkeypatch.setenv("HALO_INKLING2_BIAS_RING_DIRECT", "0")
    assert rel_attn.inkling2_triton_attn_tma_enabled() is False
    assert rel_attn.inkling2_bias_ring_direct_enabled() is False
    assert rank_uniform_settings()["HALO_INKLING2_BIAS_RING_DIRECT"] is False
    monkeypatch.setenv("HALO_INKLING2_TRITON_ATTN_TMA", "1")
    monkeypatch.setenv("HALO_INKLING2_BIAS_RING_DIRECT", "1")
    assert rel_attn.inkling2_triton_attn_tma_enabled() is True
    assert rel_attn.inkling2_bias_ring_direct_enabled() is True

    assert rel_attn._ring_extent(1) == 128
    assert rel_attn._ring_extent(64) == 128
    assert rel_attn._ring_extent(65) == 192
    assert rel_attn._ring_extent(1024) == 1088

    try:
        for cap, smem, exp_fwd, exp_dq, exp_dkv_split, exp_dkv_grp in (
            (
                (9, 0),
                228 * 1024,
                (64, 32, 4, 3, True),
                (64, 32, 4, 3, True, False),
                (32, 64, 4, 3, True, False),
                (32, 64, 4, 3, False, False),
            ),
            (
                (9, 0),
                80 * 1024,
                (64, 32, 4, 2, True),
                (64, 32, 4, 2, True, False),
                (32, 64, 4, 2, True, False),
                (32, 64, 4, 2, False, False),
            ),
            (
                (10, 0),
                100 * 1024,
                (64, 32, 4, 3, True),
                (64, 32, 4, 2, True, False),
                (32, 64, 8, 2, True, False),
                (32, 64, 8, 2, True, False),
            ),
            (
                (10, 0),
                140 * 1024,
                (64, 32, 4, 3, True),
                (64, 32, 4, 3, True, False),
                (32, 64, 8, 2, True, False),
                (32, 64, 4, 3, True, False),
            ),
            (
                (10, 0),
                228 * 1024,
                (64, 32, 4, 3, True),
                (64, 64, 4, 3, True, True),
                (64, 64, 8, 3, True, True),
                (64, 64, 8, 3, True, True),
            ),
            (
                (10, 3),
                228 * 1024,
                (64, 32, 4, 3, True),
                (64, 64, 4, 3, True, True),
                (64, 64, 8, 3, True, True),
                (64, 64, 8, 3, True, True),
            ),
            (
                (12, 0),
                99 * 1024,
                (64, 32, 4, 2, False),
                (64, 64, 8, 2, False, False),
                (64, 64, 8, 2, False, False),
                (64, 64, 8, 2, False, False),
            ),
            (
                (12, 1),
                99 * 1024,
                (64, 32, 4, 2, False),
                (64, 64, 8, 2, False, False),
                (64, 64, 8, 2, False, False),
                (64, 64, 8, 2, False, False),
            ),
            (
                (13, 0),
                99 * 1024,
                (64, 32, 4, 2, False),
                (64, 32, 4, 2, False, False),
                (32, 64, 8, 2, False, False),
                (32, 64, 8, 2, False, False),
            ),
        ):
            rel_attn.device_capability.cache_clear()
            rel_attn.device_smem_optin_bytes.cache_clear()
            props = SimpleNamespace(shared_memory_per_block_optin=smem, shared_memory_per_block=48 * 1024)
            with (
                patch.object(torch.cuda, "get_device_capability", return_value=cap),
                patch.object(torch.cuda, "get_device_properties", return_value=props),
            ):
                monkeypatch.delenv("HALO_INKLING2_FWD_128", raising=False)
                monkeypatch.delenv("HALO_INKLING2_BWD_WS", raising=False)
                monkeypatch.delenv("HALO_INKLING2_DKV_4W", raising=False)
                assert rel_attn._fwd_tma_tiles(128, 0) == exp_fwd
                wide = cap in ((10, 0), (10, 3)) and smem >= 112 * 1024
                assert rel_attn._fwd_tma_tiles(128, 0, grouped=True) == ((128, 32, 4, 3, True) if wide else exp_fwd)
                monkeypatch.setenv("HALO_INKLING2_FWD_128", "0")
                assert rel_attn._fwd_tma_tiles(128, 0, grouped=True) == exp_fwd
                dq_tiles = rel_attn._bwd_dq_tma_tiles(128, 0)
                assert dq_tiles == exp_dq
                # dbias_ring width is ceil(extent/64)*64 + 64, so BLOCK_M > 64 would collide on cyclic writes.
                assert dq_tiles[0] <= 64
                assert rel_attn._bwd_dkv_tma_tiles(128, 0, True) == exp_dkv_split
                assert rel_attn._bwd_dkv_tma_tiles(128, 0, False) == exp_dkv_grp
                if cap in ((10, 0), (10, 3)):
                    monkeypatch.setenv("HALO_INKLING2_BWD_WS", "0")
                    dq_stages = 3 if smem >= 112 * 1024 else 2
                    assert rel_attn._bwd_dq_tma_tiles(128, 0) == (64, 32, 4, dq_stages, True, False)
                    assert rel_attn._bwd_dkv_tma_tiles(128, 0, True) == (32, 64, 8, 2, True, False)
                    exp_grp_no_ws = (32, 64, 4, 3, True, False) if smem >= 112 * 1024 else (32, 64, 8, 2, True, False)
                    assert rel_attn._bwd_dkv_tma_tiles(128, 0, False) == exp_grp_no_ws
                    monkeypatch.setenv("HALO_INKLING2_DKV_4W", "0")
                    assert rel_attn._bwd_dkv_tma_tiles(128, 0, False) == (32, 64, 8, 2, True, False)
    finally:
        rel_attn.device_capability.cache_clear()
        rel_attn.device_smem_optin_bytes.cache_clear()


def test_direct_bias_ring_build_capability_gate(monkeypatch):
    try:
        monkeypatch.delenv("HALO_INKLING2_BIAS_RING_DIRECT", raising=False)
        for cap, exp_large_l in (
            ((10, 0), True),
            ((10, 3), True),
            ((12, 0), False),
            ((12, 1), False),
            ((9, 0), False),
        ):
            rel_attn.device_capability.cache_clear()
            with patch.object(torch.cuda, "get_device_capability", return_value=cap):
                assert rel_attn._use_direct_bias_ring_build(0, 1024) is True
                assert rel_attn._use_direct_bias_ring_build(0, 4096) is exp_large_l
                assert rel_attn._use_direct_bias_ring_build(0, 16384) is exp_large_l
        monkeypatch.setenv("HALO_INKLING2_BIAS_RING_DIRECT", "0")
        rel_attn.device_capability.cache_clear()
        with patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)):
            assert rel_attn._use_direct_bias_ring_build(0, 1024) is False
            assert rel_attn._use_direct_bias_ring_build(0, 4096) is False
    finally:
        rel_attn.device_capability.cache_clear()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
