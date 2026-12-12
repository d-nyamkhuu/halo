"""CPU validation tests for Inkling 2 static short convolution kernel helpers."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.short_convolution import _launch, short_convolution


def test_short_convolution_validates_shapes() -> None:
    x = torch.zeros(1, 4, 16)
    with pytest.raises(ValueError, match="weight shape"):
        short_convolution(x, torch.zeros(8, 4))
    with pytest.raises(ValueError, match="bias shape"):
        short_convolution(x, torch.zeros(16, 4), torch.zeros(8))
    with pytest.raises(ValueError, match="one position per input token"):
        short_convolution(x, torch.zeros(16, 4), limits=torch.zeros(2, dtype=torch.int32))
    with pytest.raises(ValueError, match="residual_add shape"):
        short_convolution(x, torch.zeros(16, 4), residual_add=torch.zeros(1, 4, 8))


def test_short_convolution_launch_config_by_arch_and_kill_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_cuda = torch.device("cuda", 0)
    monkeypatch.delenv("HALO_INKLING2_SHORT_CONV_OPT", raising=False)
    for cap, expected in [
        ((9, 0), (32, 128, 8)),
        ((10, 0), (32, 128, 8)),
        ((10, 3), (32, 128, 8)),
        ((12, 0), (32, 64, 4)),
        ((8, 0), (32, 64, 4)),
    ]:
        monkeypatch.setattr("halo.kernels.short_convolution.device_capability", lambda _i, c=cap: c)
        _, tiles = _launch(4096, 2304, fake_cuda)
        assert (tiles["BLOCK_T"], tiles["BLOCK_C"], tiles["num_warps"]) == expected
    monkeypatch.setenv("HALO_INKLING2_SHORT_CONV_OPT", "0")
    _, legacy = _launch(4096, 2304, fake_cuda)
    assert (legacy["BLOCK_T"], legacy["BLOCK_C"], legacy["num_warps"]) == (64, 128, 4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
