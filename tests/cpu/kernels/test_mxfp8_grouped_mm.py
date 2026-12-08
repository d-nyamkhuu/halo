"""CPU tests for Nemotron MXFP8 per-launch gates, EP-factor math, C2 non-activation, and cache freshness."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.kernels import expert_gemm as expert_gemm_mod
from halo.kernels.lowp import mxfp8_grouped_mm as mxfp8_mod
from halo.kernels.lowp import mxfp8_nemotron as nem_mod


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
    assert mxfp8_mod.expected_rows_per_expert(4096, 6, 16) == 1536
    assert mxfp8_mod.expected_rows_per_expert(8192, 6, 16) == 3072
    assert mxfp8_mod.expected_rows_per_expert(16384, 6, 16) == 6144
    assert mxfp8_mod.expected_rows_per_expert(4096, 4, 16) == 1024
    assert mxfp8_mod.expected_rows_per_expert(32768, 4, 16) == 8192

    monkeypatch.setattr(mxfp8_mod, "device_capability", lambda _idx=None: (10, 0))
    monkeypatch.setattr(mxfp8_mod, "device_sm_count", lambda _idx=None: 148)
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


def test_nemotron_per_launch_gate_and_c2_no_generic_hook(monkeypatch):
    # C2: expert_gemm must not reference mxfp8 (keeps GPT-OSS, Gemma, and generic EP1 off FP8).
    assert "mxfp8" not in inspect.getsource(expert_gemm_mod).lower()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.delenv("HALO_FP8_EXPERTS", raising=False)
    monkeypatch.setattr(
        nem_mod, "can_run_quack_mxfp8_device", lambda *a, weight_cacheable=True, **kw: weight_cacheable
    )
    monkeypatch.setattr(nem_mod, "_dev_idx", lambda _t: 0)

    w_up = torch.empty((16, 1024, 2688), dtype=torch.bfloat16, requires_grad=True)
    w_dn = torch.empty((16, 2688, 1024), dtype=torch.bfloat16, requires_grad=True)
    monkeypatch.setattr(mxfp8_mod, "device_capability", lambda _i=None: (10, 0))
    monkeypatch.setattr(mxfp8_mod, "device_sm_count", lambda _i=None: 148)
    assert not nem_mod.can_run_nemotron_mxfp8_launch(w_up, w_dn, 1536)
    assert nem_mod.can_run_nemotron_mxfp8_launch(w_up, w_dn, 3072)
    assert nem_mod.can_run_nemotron_mxfp8_launch(w_up, w_dn, 6144)
    assert not nem_mod.can_run_nemotron_mxfp8_launch(w_up, w_dn, 6144, weight_cacheable=False)

    monkeypatch.setattr(mxfp8_mod, "device_capability", lambda _i=None: (12, 0))
    monkeypatch.setattr(mxfp8_mod, "device_sm_count", lambda _i=None: 188)
    assert not nem_mod.can_run_nemotron_mxfp8_launch(w_up, w_dn, 512)
    assert nem_mod.can_run_nemotron_mxfp8_launch(w_up, w_dn, 1536)

    # C2: FSDP2-managed multi-rank EP1 is rejected by EPNemotronHMoELayer.
    layer = object.__new__(EPNemotronHMoELayer)
    torch.nn.Module.__init__(layer)
    layer.ep_config = SimpleNamespace(experts_fsdp_managed=True, stage_world_size=2)
    layer._squared_relu = True
    layer._expert_adapters_enabled = False
    layer._expert_lora_attrs = frozenset()
    layer._lowp = None
    layer._lowp_weight_cacheable = True
    layer.up_proj = torch.nn.Parameter(torch.zeros((2, 128, 128), dtype=torch.bfloat16))
    layer.down_proj = torch.nn.Parameter(torch.zeros((2, 128, 128), dtype=torch.bfloat16))
    assert not layer._eligible_for_mxfp8(torch.bfloat16)
    assert not layer._mxfp8_weight_cacheable()


def test_weight_cache_invalidation_on_step_and_reshard(monkeypatch):
    nem_mod.clear_nemotron_mxfp8_weight_cache()
    calls = 0

    def _fake_quant(w, *, emit_dgrad=False):
        nonlocal calls
        calls += 1
        tag = torch.tensor([calls])
        return ((tag, tag), (tag, tag)) if emit_dgrad else (tag, tag)

    monkeypatch.setattr(nem_mod, "quant_mxfp8_weight_fwd", _fake_quant)
    p = torch.nn.Parameter(torch.ones((2, 32, 32), dtype=torch.bfloat16))
    opt = torch.optim.SGD([p], lr=0.1)

    v1, _ = nem_mod._get_weight_mxfp8_fwd(p, cacheable=True)
    v2, _ = nem_mod._get_weight_mxfp8_fwd(p, cacheable=True)
    assert v1[0].item() == v2[0].item() == 1 and calls == 1

    p.grad = torch.ones_like(p)
    opt.step()
    v3, _ = nem_mod._get_weight_mxfp8_fwd(p, cacheable=True)
    assert v3[0].item() == 2 and calls == 2

    old_data = p.data
    p.data = torch.full((2, 32, 32), 2.0, dtype=torch.bfloat16)
    assert p.data_ptr() != old_data.data_ptr()
    v4, _ = nem_mod._get_weight_mxfp8_fwd(p, cacheable=True)
    assert v4[0].item() == 3 and calls == 3
    del old_data

    nem_mod.clear_nemotron_mxfp8_weight_cache()
    nem_mod._get_weight_mxfp8_fwd(p, cacheable=False)
    assert len(nem_mod._mxfp8_weight_cache) == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
