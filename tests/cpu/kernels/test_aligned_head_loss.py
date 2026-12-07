"""CPU tests for aligned bounded-chunk fused linear cross-entropy helpers and dispatch."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from halo import hardware
from halo.kernels import aligned_head_loss
from halo.kernels.aligned_head_loss import _can_mask_pad_cols_for_ce, resolve_aligned_vocab, resolve_chunk_rows
from halo.model_loading.liger import cross_entropy


def _clear_hw_caches() -> None:
    hardware.device_capability.cache_clear()
    hardware.device_total_memory.cache_clear()
    hardware.device_sm_count.cache_clear()


def test_resolve_aligned_vocab_pads_16bit_within_full_vocab():
    # Inkling 2: 200058 unpadded out of 201024 padded -> 200064 (multiple of 16)
    assert resolve_aligned_vocab(200058, 201024, torch.bfloat16) == 200064
    assert resolve_aligned_vocab(200058, 201024, torch.float16) == 200064
    # Already aligned stays unchanged
    assert resolve_aligned_vocab(201024, 201024, torch.bfloat16) == 201024
    # Cannot exceed full_vocab
    assert resolve_aligned_vocab(100, 102, torch.bfloat16) == 102
    # FP32 has no 16-bit TensorCore alignment cliff
    assert resolve_aligned_vocab(200058, 201024, torch.float32) == 200058


def test_resolve_aligned_vocab_rejects_out_of_range():
    with pytest.raises(ValueError, match="valid_vocab"):
        resolve_aligned_vocab(0, 100, torch.bfloat16)
    with pytest.raises(ValueError, match="valid_vocab"):
        resolve_aligned_vocab(101, 100, torch.bfloat16)


def test_resolve_chunk_rows_bounds_memory_and_avoids_tiny_chunks():
    # V=200k-201k (bf16): cap 1024 rows (~400 MiB), full batch for <= 1024 + slack, balanced for larger batches
    assert resolve_chunk_rows(768, 200064, 2) == 768
    assert resolve_chunk_rows(2048, 201088, 2) == 1024
    # Tiny tail (2049 = 2*1024 + 1) is absorbed into 2 balanced chunks instead of spawning a 1-row chunk
    assert resolve_chunk_rows(2049, 201088, 2) == 1040
    # 3584 tokens splits into 4 balanced 896-row chunks instead of [1024, 1024, 1024, 512]
    assert resolve_chunk_rows(3584, 201088, 2) == 896
    assert resolve_chunk_rows(128, 200064, 2) == 128
    assert resolve_chunk_rows(0, 200064, 2) == 0
    # 262k vocab stays bounded <= 1024
    assert 64 <= resolve_chunk_rows(4096, 262144, 2) <= 1024


def test_resolve_chunk_rows_respects_large_hbm_env_override(monkeypatch):
    monkeypatch.delenv("HALO_ALIGNED_HEAD_CHUNK_MB", raising=False)
    assert resolve_chunk_rows(8192, 262144, 2) <= 1024
    monkeypatch.setenv("HALO_ALIGNED_HEAD_CHUNK_MB", "2048")
    assert resolve_chunk_rows(8192, 262144, 2) == 4096


def test_resolve_chunk_rows_defaults_to_2gb_on_large_hbm_hopper_and_blackwell(monkeypatch):
    monkeypatch.delenv("HALO_ALIGNED_HEAD_CHUNK_MB", raising=False)
    fake_cuda = SimpleNamespace(type="cuda", index=0)
    try:
        for cap, mem_gib, expected_rows in (
            ((9, 0), 141, 4096),  # H200 SM90 -> 2048 MiB
            ((10, 0), 180, 4096),  # B200 SM100 -> 2048 MiB
            ((10, 3), 288, 4096),  # B300 SM103 -> 2048 MiB
            ((9, 0), 80, 2048),  # H100 SM90 -> 1024 MiB
            ((12, 0), 96, 2048),  # RTX PRO 6000 SM120 -> 1024 MiB
            ((9, 0), 48, 1024),  # Small Hopper -> 512 MiB
            ((8, 0), 160, 1024),  # Pre-Hopper -> 400 MiB
            ((13, 0), 160, 1024),  # Unknown future arch -> conservative 400 MiB
        ):
            _clear_hw_caches()
            props = SimpleNamespace(total_memory=mem_gib * 1024**3)
            with (
                patch.object(torch.cuda, "get_device_capability", return_value=cap),
                patch.object(torch.cuda, "get_device_properties", return_value=props),
            ):
                got = resolve_chunk_rows(8192, 262144, 2, device=fake_cuda)
                if expected_rows >= 2048:
                    assert got == expected_rows
                else:
                    assert got <= 1024

        _clear_hw_caches()
        with (
            patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)),
            patch.object(
                torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=288 * 1024**3)
            ),
        ):
            monkeypatch.setenv("HALO_ALIGNED_HEAD_CHUNK_MB", "512")
            assert resolve_chunk_rows(8192, 262144, 2, device=fake_cuda) == 1024
    finally:
        _clear_hw_caches()


def test_uses_aligned_cuda_loss_respects_cpu_mock_and_exotic_kwargs(monkeypatch):
    cpu_tensor = torch.zeros(4, 8)
    assert not cross_entropy._uses_aligned_cuda_loss(cpu_tensor, {})

    class _FakeCudaTensor:
        is_cuda = True

    fake_cuda = _FakeCudaTensor()
    assert cross_entropy._uses_aligned_cuda_loss(fake_cuda, {"num_items_in_batch": 10, "return_token_accuracy": True})
    assert not cross_entropy._uses_aligned_cuda_loss(fake_cuda, {"ce_weight": torch.ones(8)})
    assert not cross_entropy._uses_aligned_cuda_loss(fake_cuda, {"use_token_scaling": True})
    assert not cross_entropy._uses_aligned_cuda_loss(fake_cuda, {"return_z_loss": True})
    assert not cross_entropy._uses_aligned_cuda_loss(fake_cuda, {"reduction": "none"})

    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", lambda **kw: None)
    assert not cross_entropy._uses_aligned_cuda_loss(fake_cuda, {})


def test_can_mask_pad_cols_for_ce_gates_special_options():
    # Standard Inkling 2 padded vocab (200058 -> 200064, pad_cols=6): eligible for -inf pad masking and aligned CE width
    assert _can_mask_pad_cols_for_ce(6, label_smoothing=0.0, lse_square_scale=0.0, softcap=None)
    # No pad columns -> nothing to mask
    assert not _can_mask_pad_cols_for_ce(0, label_smoothing=0.0, lse_square_scale=0.0, softcap=None)
    # Label smoothing, z-loss, or softcap would change semantics over -inf columns
    assert not _can_mask_pad_cols_for_ce(6, label_smoothing=0.1, lse_square_scale=0.0, softcap=None)
    assert not _can_mask_pad_cols_for_ce(6, label_smoothing=0.0, lse_square_scale=1e-4, softcap=None)
    assert not _can_mask_pad_cols_for_ce(6, label_smoothing=0.0, lse_square_scale=0.0, softcap=30.0)


def test_device_chunk_budget_scales_on_small_vram_and_sm121(monkeypatch):
    monkeypatch.delenv("HALO_ALIGNED_HEAD_CHUNK_MB", raising=False)
    try:
        # 16 GiB SM120 scales down below 400 MiB; 128 GiB SM121 (unified memory) caps at the 1024 MiB tier.
        for cap, mem_gib, expected_mb, expected_max_rows in (
            ((12, 0), 16, 192, 1024),
            ((12, 0), 32, 400, 1024),
            ((12, 1), 128, 1024, 2048),
        ):
            _clear_hw_caches()
            props = SimpleNamespace(total_memory=mem_gib * 1024**3)
            with (
                patch.object(torch.cuda, "get_device_capability", return_value=cap),
                patch.object(torch.cuda, "get_device_properties", return_value=props),
            ):
                budget, max_rows = aligned_head_loss._device_chunk_budget(0)
            assert budget == expected_mb * 1024 * 1024
            assert max_rows == expected_max_rows
    finally:
        _clear_hw_caches()


def test_ce_launch_config_sm121_and_unindexed_cuda_device(monkeypatch):
    monkeypatch.delenv("HALO_CE_TILE_TUNE", raising=False)
    fake_unindexed = SimpleNamespace(type="cuda", index=None)
    try:
        for cap, expected in (
            ((12, 0), (16384, 16)),
            ((12, 1), (16384, 16)),
            ((9, 0), (aligned_head_loss.MAX_FUSED_SIZE, 32)),
            ((13, 0), (aligned_head_loss.MAX_FUSED_SIZE, 32)),
        ):
            _clear_hw_caches()
            with (
                patch.object(torch.cuda, "current_device", return_value=2),
                patch.object(torch.cuda, "get_device_capability", return_value=cap) as mock_cap,
            ):
                assert aligned_head_loss._resolve_ce_launch_config(fake_unindexed, 262144, 30.0) == expected
                mock_cap.assert_called_once_with(2)

        # Explicit HALO_CE_TILE_TUNE=1 works on future/unknown capabilities too.
        monkeypatch.setenv("HALO_CE_TILE_TUNE", "1")
        _clear_hw_caches()
        with patch.object(torch.cuda, "get_device_capability", return_value=(13, 0)):
            assert aligned_head_loss._resolve_ce_launch_config(
                SimpleNamespace(type="cuda", index=0), 262144, None
            ) == (32768, 16)
    finally:
        _clear_hw_caches()


@pytest.mark.parametrize(
    "cap,env_val,softcap,expected_block,expected_warps",
    [
        ((12, 0), None, 30.0, 16384, 16),
        ((12, 0), None, None, min(32768, aligned_head_loss.MAX_FUSED_SIZE), 16),
        ((12, 0), "0", 30.0, aligned_head_loss.MAX_FUSED_SIZE, 32),
        ((9, 0), None, 30.0, aligned_head_loss.MAX_FUSED_SIZE, 32),
        ((9, 0), "1", 30.0, 16384, 16),
        ((10, 0), None, 30.0, aligned_head_loss.MAX_FUSED_SIZE, 32),
        ((10, 0), "1", None, min(32768, aligned_head_loss.MAX_FUSED_SIZE), 16),
    ],
)
def test_ce_launch_config_arch_gating(monkeypatch, cap, env_val, softcap, expected_block, expected_warps):
    _clear_hw_caches()
    monkeypatch.setattr(aligned_head_loss, "device_capability", lambda _dev=None: cap)
    if env_val is None:
        monkeypatch.delenv("HALO_CE_TILE_TUNE", raising=False)
    else:
        monkeypatch.setenv("HALO_CE_TILE_TUNE", env_val)
    bs, nw = aligned_head_loss._resolve_ce_launch_config(torch.device("cuda:0"), 262144, softcap)
    assert bs == expected_block
    assert nw == expected_warps


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
