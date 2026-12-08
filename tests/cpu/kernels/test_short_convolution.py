"""CPU validation tests for Inkling 2 static short convolution kernel helpers."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.short_convolution import short_convolution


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
