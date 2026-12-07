#!/usr/bin/env python
"""The fused gradient norm must read the tensors each launch was handed while the GPU runs behind the host.

One call launches a bf16 group and an fp32 group, and a training loop calls it again before the GPU has caught up.
Each launch's pointer table goes out through a non-blocking host-to-device copy, so a host buffer shared between
launches would be rewritten before the earlier copy read it, and that launch would sum the wrong tensors.
"""

import torch

from halo.kernels.gradient_norm import _L2_MIN_NUMEL, fused_grad_norm_sq, fused_normalize_expert_grads_
from tests.common.harness import gpu_test_main, record_check

# About 50 ms on current parts: far longer than the host takes to queue every launch below.
_SLEEP_CYCLES = 100_000_000
_BF16_TENSORS = 320
_FP32_TENSORS = 48


def _shards(device: torch.device, scale: float) -> list[torch.Tensor]:
    """Mixed bf16 and fp32 gradients above the size that takes the persistent Triton path, the bf16 group wide enough
    (as a full fine-tune's is) that its pointer table fills a whole table row rather than a strided slice of one."""
    numel = _L2_MIN_NUMEL // 64
    bf16 = [torch.full((numel,), scale + i, device=device, dtype=torch.bfloat16) for i in range(_BF16_TENSORS)]
    fp32 = [torch.full((numel,), -scale - i, device=device, dtype=torch.float32) for i in range(_FP32_TENSORS)]
    return bf16 + fp32


def _reference(shards: list[torch.Tensor]) -> torch.Tensor:
    norms = torch._foreach_norm(shards, dtype=torch.float32)
    return torch.linalg.vector_norm(torch.stack(norms)).pow(2)


def test_back_to_back_calls_sum_their_own_tensors_while_the_gpu_lags():
    device = torch.device("cuda", torch.cuda.current_device())
    calls = [_shards(device, float(index + 1)) for index in range(4)]
    # Compile and load the kernel first: a first launch takes longer than the stall, which would hide the race.
    fused_grad_norm_sq(calls[0], device)
    torch.cuda.synchronize()
    torch.cuda._sleep(_SLEEP_CYCLES)
    got = [fused_grad_norm_sq(shards, device) for shards in calls]
    torch.cuda.synchronize()
    for index, (value, shards) in enumerate(zip(got, calls, strict=True)):
        torch.testing.assert_close(
            value, _reference(shards), rtol=1e-5, atol=0.0, msg=lambda m, i=index: f"call {i}: {m}"
        )


def test_fused_normalize_expert_grads_under_gpu_lag():
    device = torch.device("cuda", torch.cuda.current_device())
    divisor = 4
    calls = [_shards(device, float(index + 1)) for index in range(4)]
    expected = [[t.clone().div_(divisor) for t in shards] for shards in calls]
    warm = [
        torch.ones(16, device=device, dtype=torch.bfloat16),
        torch.ones(16, device=device, dtype=torch.float32),
    ]
    fused_normalize_expert_grads_(warm, divisor)
    torch.cuda.synchronize()
    torch.cuda._sleep(_SLEEP_CYCLES)
    got = [fused_normalize_expert_grads_(shards, divisor) for shards in calls]
    torch.cuda.synchronize()
    for index, (value, shards, exp_shards) in enumerate(zip(got, calls, expected, strict=True)):
        for t, exp in zip(shards, exp_shards, strict=True):
            assert torch.equal(t, exp), f"call {index}: normalized tensor differs from div_"
        torch.testing.assert_close(
            value, _reference(exp_shards), rtol=1e-5, atol=0.0, msg=lambda m, i=index: f"call {i}: {m}"
        )


@gpu_test_main(exact_world_size=1, prefix="fused_gradient_norm", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "back_to_back_calls_sum_their_own_tensors",
        test_back_to_back_calls_sum_their_own_tensors_while_the_gpu_lags,
    )
    record_check(
        checks,
        "fused_normalize_expert_grads_under_gpu_lag",
        test_fused_normalize_expert_grads_under_gpu_lag,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
