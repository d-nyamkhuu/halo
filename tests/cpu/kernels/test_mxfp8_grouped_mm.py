"""CPU tests for Inkling MXFP8 per-launch gates, EP-factor math, C2 non-activation, and cache freshness."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2MoELayer
from halo.kernels import expert_gemm as expert_gemm_mod
from halo.kernels.fused_glu import GluCombine
from halo.kernels.lowp import mxfp8_grouped_mm as mxfp8_mod
from halo.kernels.lowp import mxfp8_inkling as ink_mod


def _fake_cuda_tensor(shape: tuple[int, ...], *, requires_grad: bool = False) -> torch.Tensor:
    t = torch.empty(shape, dtype=torch.bfloat16, requires_grad=requires_grad)
    return t


def test_fp8_experts_mode_resolution(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for cap, expected in [
        ((8, 0), "0"),
        ((9, 0), "0"),
        ((10, 0), "1"),
        ((10, 3), "1"),
        ((12, 0), "1"),
        ((12, 1), "0"),
        ((13, 0), "0"),
    ]:
        monkeypatch.setattr(mxfp8_mod, "device_capability", lambda _idx=None, c=cap: c)
        monkeypatch.delenv("HALO_FP8_EXPERTS", raising=False)
        assert mxfp8_mod.fp8_experts_mode(0) == expected

    monkeypatch.setenv("HALO_FP8_EXPERTS", "0")
    monkeypatch.setattr(mxfp8_mod, "device_capability", lambda _idx=None: (10, 0))
    assert mxfp8_mod.fp8_experts_mode(0) == "0"
    monkeypatch.setenv("HALO_FP8_EXPERTS", "frozen")
    assert mxfp8_mod.fp8_experts_mode(0) == "frozen"
    monkeypatch.setenv("HALO_FP8_EXPERTS", "1")
    monkeypatch.setattr(mxfp8_mod, "device_capability", lambda _idx=None: (12, 1))
    assert mxfp8_mod.fp8_experts_mode(0) == "1"


def test_expected_rows_per_expert_ep_factor_and_thresholds(monkeypatch):
    # Inkling EP1: E=128, top_k=8 -> M/E = T/16.
    assert mxfp8_mod.expected_rows_per_expert(1024, 8, 128) == 64
    assert mxfp8_mod.expected_rows_per_expert(8192, 8, 128) == 512
    assert mxfp8_mod.expected_rows_per_expert(16384, 8, 128) == 1024
    # Nemotron EP8: E=128, ep=8 -> E_local=16, top_k=6 -> M/E = T*6/16.
    assert mxfp8_mod.expected_rows_per_expert(4096, 6, 16) == 1536
    assert mxfp8_mod.expected_rows_per_expert(8192, 6, 16) == 3072
    assert mxfp8_mod.expected_rows_per_expert(16384, 6, 16) == 6144
    # GPT-OSS EP2: E=32, ep=2 -> E_local=16, top_k=4 -> M/E = T*4/16 = T/4.
    assert mxfp8_mod.expected_rows_per_expert(4096, 4, 16) == 1024
    assert mxfp8_mod.expected_rows_per_expert(32768, 4, 16) == 8192

    monkeypatch.setattr(mxfp8_mod, "device_capability", lambda _idx=None: (10, 0))
    monkeypatch.setattr(mxfp8_mod, "device_sm_count", lambda _idx=None: 148)
    assert mxfp8_mod._min_rows_per_expert(0, k_dim=2304, n_dim=1152, frozen_weight=True) == 1
    assert mxfp8_mod._min_rows_per_expert(0, k_dim=1024, n_dim=2688, frozen_weight=False) == 3072
    assert mxfp8_mod._min_rows_per_expert(0, k_dim=704, n_dim=2816, frozen_weight=False) >= (1 << 30)

    monkeypatch.setattr(mxfp8_mod, "device_capability", lambda _idx=None: (12, 0))
    monkeypatch.setattr(mxfp8_mod, "device_sm_count", lambda _idx=None: 188)
    assert mxfp8_mod._min_rows_per_expert(0, k_dim=1024, n_dim=2688, frozen_weight=False) == 1024
    monkeypatch.setattr(mxfp8_mod, "device_sm_count", lambda _idx=None: 128)
    assert mxfp8_mod._min_rows_per_expert(0, k_dim=1024, n_dim=2688, frozen_weight=False) == 512


def test_schedule_selection_by_capability():
    s100 = mxfp8_mod._resolve_mxfp8_schedule((10, 0))
    assert s100 is not None and s100.tile_m == 256 and s100.cluster_m == 2 and not s100.dynamic_scheduler
    s120 = mxfp8_mod._resolve_mxfp8_schedule((12, 0))
    assert s120 is not None and s120.tile_m == 128 and s120.cluster_m == 1 and s120.pingpong
    assert mxfp8_mod._resolve_mxfp8_schedule((9, 0)) is None
    assert mxfp8_mod._resolve_mxfp8_schedule((13, 0)) is None


def test_inkling_per_launch_gate_and_c2_no_generic_hook(monkeypatch):
    # C2: expert_gemm must not reference mxfp8 (keeps GPT-OSS, Gemma, and generic EP1 off FP8).
    assert "mxfp8" not in inspect.getsource(expert_gemm_mod).lower()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.delenv("HALO_FP8_EXPERTS", raising=False)
    monkeypatch.setattr(mxfp8_mod, "quack_mxfp8_available", lambda: True)
    monkeypatch.setattr(mxfp8_mod, "_ensure_quack_064_ragged_tma_patch", lambda _i: "PATCHED")
    monkeypatch.setattr(ink_mod, "can_run_quack_mxfp8_device", lambda *a, **kw: True)
    monkeypatch.setattr(ink_mod, "_dev_idx", lambda _t: 0)

    w_gu = _fake_cuda_tensor((128, 2304, 2304), requires_grad=False)
    w_dn = _fake_cuda_tensor((128, 1152, 2304), requires_grad=False)
    monkeypatch.setattr(ink_mod, "device_capability", lambda _i=None: (10, 0))
    assert ink_mod.can_run_inkling_mxfp8_launch(w_gu, w_dn, 64)
    assert ink_mod.can_run_inkling_mxfp8_launch(w_gu, w_dn, 512)
    assert not ink_mod.can_run_inkling_mxfp8_launch(w_gu, w_dn, 1024)  # 1024x16 stays Q17 BF16 on SM100

    monkeypatch.setattr(ink_mod, "device_capability", lambda _i=None: (12, 0))
    assert ink_mod.can_run_inkling_mxfp8_launch(w_gu, w_dn, 1024)
    assert not ink_mod.can_run_inkling_mxfp8_launch(_fake_cuda_tensor((128, 2304, 2304), requires_grad=True), w_dn, 64)

    # C2: FSDP2-managed multi-rank EP1 is rejected by EPInkling2MoELayer.
    layer = object.__new__(EPInkling2MoELayer)
    torch.nn.Module.__init__(layer)
    layer.ep_config = SimpleNamespace(experts_fsdp_managed=True, stage_world_size=2)
    layer._expert_adapters_enabled = False
    layer._expert_lora_attrs = frozenset()
    layer._lowp = None
    layer._fused_glu_mul = GluCombine.softcapped_silu(4.0, 25.0)
    layer._fp8_frozen_banks = None
    layer.gate_up_proj = torch.nn.Parameter(torch.zeros((2, 128, 256), dtype=torch.bfloat16), requires_grad=False)
    layer.down_proj = torch.nn.Parameter(torch.zeros((2, 128, 128), dtype=torch.bfloat16), requires_grad=False)
    assert not layer._eligible_for_frozen_softcapped_ffn(torch.bfloat16)

    # M3: packed layer refuses save/gather/base_proj instead of lossy unpack.
    layer._fp8_frozen_banks = ("packed",)
    with pytest.raises(RuntimeError, match="HALO_FP8_EXPERTS=0"):
        layer._require_unpacked_bf16_weights()


def test_inkling_pack_releases_bf16_with_zero_placeholder(monkeypatch):
    def _fake_pack(w):
        z = torch.zeros(1)
        return ((z, z), (z, z))

    monkeypatch.setattr("halo.distributed.expert_parallel.families.inkling2.pack_frozen_fp8_weight", _fake_pack)
    layer = object.__new__(EPInkling2MoELayer)
    torch.nn.Module.__init__(layer)
    layer._gate_up_interleaved = False
    layer._fp8_frozen_banks = None
    layer.gate_up_proj = torch.nn.Parameter(torch.ones((2, 128, 256), dtype=torch.bfloat16), requires_grad=False)
    layer.down_proj = torch.nn.Parameter(torch.ones((2, 128, 128), dtype=torch.bfloat16), requires_grad=False)
    layer._ensure_fp8_frozen_banks()
    assert layer._fp8_frozen_banks is not None
    # Zeroed 2-byte expanded placeholder (Minor 14) with 0 persistent BF16 storage.
    assert layer.gate_up_proj.shape == (2, 128, 256)
    assert layer.gate_up_proj.untyped_storage().nbytes() == 2
    assert layer.gate_up_proj.sum().item() == 0.0
    assert layer.down_proj.untyped_storage().nbytes() == 2
    assert layer.down_proj.sum().item() == 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
