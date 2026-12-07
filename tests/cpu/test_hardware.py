#!/usr/bin/env python
"""``device_total_bytes``, which the lazy loaders' size check compares a rank's share with: a CUDA device's total
memory, never its free memory, at the index this process gives it; None off CUDA."""

from types import SimpleNamespace

import pytest
import torch

from halo import hardware


@pytest.fixture
def fake_cuda(monkeypatch) -> list[int]:
    """Two visible devices of 80 and 140 GiB, 1 GiB free on each; records the indices asked for."""
    asked: list[int] = []
    totals = {0: 80 * 2**30, 1: 140 * 2**30}

    def properties(device):
        asked.append(torch.device(device).index)
        return SimpleNamespace(total_memory=totals[torch.device(device).index])

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (2**30, totals[torch.device(device).index]))
    return asked


def test_a_cuda_device_reports_its_total_memory_not_its_free_memory(fake_cuda):
    assert hardware.device_total_bytes("cuda:1") == 140 * 2**30


def test_the_index_is_the_one_this_process_sees(fake_cuda, monkeypatch):
    """Under ``CUDA_VISIBLE_DEVICES`` remapping ``cuda:1`` is this process's second visible device, physical 5 here."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    assert hardware.device_total_bytes("cuda:1") == 140 * 2**30
    assert fake_cuda == [1]


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_a_device_off_cuda_has_no_total(fake_cuda, device):
    assert hardware.device_total_bytes(device) is None
    assert not fake_cuda


def test_no_cuda_has_no_total(fake_cuda, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert hardware.device_total_bytes("cuda:0") is None
    assert not fake_cuda


@pytest.mark.parametrize(
    ("cap", "blackwell", "dc_blackwell", "sm120", "hopper"),
    [
        ((8, 0), False, False, False, False),
        ((9, 0), False, False, False, True),
        ((10, 0), True, True, False, False),
        ((10, 3), True, True, False, False),
        ((11, 0), True, True, False, False),
        ((12, 0), True, False, True, False),
        ((12, 1), True, False, True, False),
        ((13, 0), True, False, False, False),
    ],
)
def test_capability_predicates(monkeypatch, cap, blackwell, dc_blackwell, sm120, hopper):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: cap)
    assert hardware.is_blackwell_gpu() is blackwell
    assert hardware.is_datacenter_blackwell_gpu() is dc_blackwell
    assert hardware.is_sm120_gpu() is sm120
    assert hardware.is_hopper_gpu() is hopper


def test_cached_device_property_helpers(monkeypatch):
    cap_calls: list[int] = []
    prop_calls: list[int] = []

    def get_cap(index):
        cap_calls.append(index)
        return (10, 0) if index == 0 else (12, 0)

    def get_props(index):
        prop_calls.append(index)
        return SimpleNamespace(
            multi_processor_count=148 if index == 0 else 188,
            shared_memory_per_block_optin=232448 if index == 0 else 101376,
            shared_memory_per_block=49152,
            total_memory=(180 if index == 0 else 96) * 2**30,
        )

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", get_cap)
    monkeypatch.setattr(torch.cuda, "get_device_properties", get_props)

    for fn in (
        hardware.device_capability,
        hardware.device_sm_count,
        hardware.device_smem_optin_bytes,
        hardware.device_total_memory,
    ):
        fn.cache_clear()

    try:
        assert hardware.device_capability() == (10, 0)
        assert hardware.device_capability(0) == (10, 0)
        assert hardware.device_capability(torch.device("cuda", 0)) == (10, 0)
        assert hardware.device_capability(1) == (12, 0)
        assert cap_calls == [0, 1]

        assert hardware.device_sm_count() == 148
        assert hardware.device_sm_count(0) == 148
        assert hardware.device_smem_optin_bytes(0) == 232448
        assert hardware.device_total_memory(0) == 180 * 2**30
        assert hardware.device_sm_count(1) == 188
        assert hardware.device_smem_optin_bytes(1) == 101376
        assert hardware.device_total_memory(1) == 96 * 2**30
        # Cached per helper per device index: 3 helpers x 2 indices = 6 calls total.
        assert prop_calls == [0, 0, 0, 1, 1, 1]
    finally:
        for fn in (
            hardware.device_capability,
            hardware.device_sm_count,
            hardware.device_smem_optin_bytes,
            hardware.device_total_memory,
        ):
            fn.cache_clear()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
