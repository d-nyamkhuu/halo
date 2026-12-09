#!/usr/bin/env python
"""The fused Triton dequant of a frozen expert bank equals the eager oracle bit for bit, for NVFP4 and MXFP8 banks at
Inkling 2's expert widths, on every e2m1 code, the NaN and smallest e8m0 scales and subnormal fp8 scales, and for
NVFP4 banks at Muse Spark's widths with a global scale per expert and gate/up half; a bank's expert slices take the
same kernel with their own scales, on the binaries the warm-up compiles; and it times both paths on a real bank and
the fused one on Spark's banks at EP8 and EP4."""

import gc
import os
from contextlib import contextmanager

import torch
from torch.utils.checkpoint import checkpoint

from halo.kernels.lowp.dequant_triton import (
    _mxfp8_bank_kernel,
    _nvfp4_bank_kernel,
    dequantize_bank_triton,
    supports_fused_dequant,
)
from halo.kernels.lowp.frozen_bank import FrozenExpertBank, frozen_bank_grouped_mm, warm_fused_dequant_kernels
from halo.kernels.lowp.quantization import FORMAT_BLOCK_SIZE, BlockScaledTensor, dequantize
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
# Inkling-2-Small's expert projections: gate/up [2I, H] and down [H, I], H 4608, I 2304.
SHAPES = ((4608, 4608), (4608, 2304))
# An odd row count at one block of columns: a one-expert slice's MXFP8 scales start off 16-byte alignment.
ODD_ROWS_SHAPE = (3, 256)
# Muse Spark's: gate/up [2M, H_moe] with one global scale per half, down [H_moe, M], at 4096 each; (N, K, groups).
SPARK_SHAPES = ((8192, 4096, 2), (4096, 4096, 1))
# Local experts of the release's 256 at EP8 and EP4.
SPARK_LOCAL_EXPERTS = (32, 64)


def _eager(data, scales, global_scale, quant_format) -> torch.Tensor:
    """The block-scaled oracle, a global of ``[E]`` or ``[E, G]`` broadcast to each row's group."""
    packed = quant_format == "nvfp4"
    if global_scale is not None:
        per_expert = global_scale.reshape(data.shape[0], -1)
        global_scale = per_expert.repeat_interleave(data.shape[1] // per_expert.shape[1], dim=1)[..., None]
    return dequantize(
        BlockScaledTensor(
            data=data,
            scales=scales,
            block_size=FORMAT_BLOCK_SIZE[quant_format],
            axis=-1,
            packed=packed,
            pow2_scale=not packed,
            global_scale=global_scale,
        )
    )


def _bank(quant_format: str, experts: int, n: int, k: int, generator: torch.Generator, groups: int = 0):
    """Random bank whose first rows hold the edge values: every e2m1 code, e8m0 codes 0 and 255, subnormal and zero fp8
    scales; an NVFP4 global per expert, or with ``groups`` per expert and row group."""
    block = FORMAT_BLOCK_SIZE[quant_format]
    if quant_format == "nvfp4":
        data = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8, device=DEV, generator=generator)
        data[0, 0, :8] = torch.arange(0, 256, 32, dtype=torch.uint8) | torch.arange(8, dtype=torch.uint8)
        data[0, 1, :16] = torch.arange(16, dtype=torch.uint8) * 17
        scale_values = torch.rand((experts, n, k // block), device=DEV, generator=generator) * 448
        scale_values[0, 0, :4] = torch.tensor([0.0, 2.0**-9, 2.0**-7, 448.0])
        scales = scale_values.to(torch.float8_e4m3fn)
        shape = (experts, groups) if groups else (experts,)
        global_scale = torch.rand(shape, device=DEV, generator=generator) * 1e-3 + 1e-6
        return data, scales, global_scale
    values = (torch.randn((experts, n, k), device=DEV, generator=generator) * 100).clamp(-448, 448)
    data = values.to(torch.float8_e4m3fn)
    scales = torch.randint(100, 140, (experts, n, k // block), dtype=torch.uint8, device=DEV, generator=generator)
    scales[0, 0, :4] = torch.tensor([0, 1, 254, 255], dtype=torch.uint8)
    return data, scales, None


def check_bitwise() -> None:
    generator = torch.Generator(device=DEV).manual_seed(0)
    for quant_format in ("nvfp4", "mxfp8"):
        for n, k in SHAPES:
            data, scales, global_scale = _bank(quant_format, 3, n, k, generator)
            fused = dequantize_bank_triton(data, scales, global_scale, quant_format)
            eager = _eager(data, scales, global_scale, quant_format)
            same = torch.equal(fused.view(torch.int16), eager.view(torch.int16))
            assert same, (
                f"{quant_format} [{n}, {k}]: {int((fused.view(torch.int16) != eager.view(torch.int16)).sum())} bits differ"
            )
            assert torch.isnan(fused).any() == (quant_format == "mxfp8"), f"{quant_format}: the NaN scale code is lost"
            log(f"  {quant_format} [{n}, {k}]: bit-identical to eager")


def _bitwise_difference(actual: torch.Tensor, expected: torch.Tensor) -> int:
    assert actual.shape == expected.shape, f"shape {list(actual.shape)} against {list(expected.shape)}"
    return int((actual.view(torch.int16) != expected.view(torch.int16)).sum())


def check_bank_slices() -> None:
    """``FrozenExpertBank.dequantize_linear(start, end)``, the call the expert GEMM and the per-expert loop make: each
    expert range equals eager on its own rows of data, block scales and global scale."""
    generator = torch.Generator(device=DEV).manual_seed(2)
    experts = 5
    for quant_format in ("nvfp4", "mxfp8"):
        for n, k in SHAPES:
            data, scales, global_scale = _bank(quant_format, experts, n, k, generator)
            bank = FrozenExpertBank(quant_format, data, scales, global_scale)
            assert supports_fused_dequant(bank.data, bank.in_features), f"{quant_format} K={k} is off the fused path"
            if global_scale is not None:
                assert global_scale.unique().numel() == experts, "premise: every expert has its own global scale"
            for start, end in ((0, experts), (1, 4), (3, experts), (2, 3), (experts - 1, experts)):
                fused = bank.dequantize_linear(start, end)
                eager = _eager(
                    data[start:end],
                    scales[start:end],
                    None if global_scale is None else global_scale[start:end],
                    quant_format,
                )
                differing = _bitwise_difference(fused, eager)
                assert differing == 0, f"{quant_format} [{n}, {k}] experts [{start}, {end}): {differing} bits differ"
            log(f"  {quant_format} [{n}, {k}]: every expert range is bit-identical to eager")


def check_per_half_global_bitwise() -> None:
    """Muse Spark's banks: each half of a gate/up row reads its own global, on the whole bank and on expert slices."""
    generator = torch.Generator(device=DEV).manual_seed(4)
    experts = 5
    for n, k, groups in SPARK_SHAPES:
        data, scales, global_scale = _bank("nvfp4", experts, n, k, generator, groups=groups)
        if groups > 1:
            assert (global_scale[:, 0] != global_scale[:, 1]).all(), "premise: the halves' globals differ"
        bank = FrozenExpertBank("nvfp4", data, scales, global_scale)
        assert supports_fused_dequant(bank.data, bank.in_features), f"K={k} is off the fused path"
        for start, end in ((0, experts), (1, 4), (experts - 1, experts)):
            fused = bank.dequantize_linear(start, end)
            eager = _eager(data[start:end], scales[start:end], global_scale[start:end], "nvfp4")
            differing = _bitwise_difference(fused, eager)
            assert differing == 0, f"[{n}, {k}] x {groups} groups, experts [{start}, {end}): {differing} bits differ"
        if groups > 1:
            swapped = _eager(data, scales, global_scale.flip(1), "nvfp4")
            assert _bitwise_difference(bank.dequantize_linear(), swapped) > 0, "control: swapped halves still match"
        log(f"  nvfp4 [{n}, {k}] x {groups} global groups: bit-identical to eager")


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(kernel.device_caches[device][0]) for kernel in (_nvfp4_bank_kernel, _mxfp8_bank_kernel))


def check_warm_up_leaves_no_compile() -> None:
    """The load-time warm-up launches one expert per format and ``K``; a whole bank and every one-expert slice, whose
    global scale (NVFP4) or block scales (MXFP8 at an odd row count) sit off 16-byte alignment, run on those
    binaries."""
    generator = torch.Generator(device=DEV).manual_seed(3)
    experts = 5
    banks = [
        FrozenExpertBank(quant_format, *_bank(quant_format, experts, n, k, generator))
        for quant_format in ("nvfp4", "mxfp8")
        for n, k in (*SHAPES, ODD_ROWS_SHAPE)
    ]
    # Spark's gate/up: a one-expert slice hands in its own two globals and the row count of one half.
    n, k, groups = SPARK_SHAPES[0]
    banks.append(FrozenExpertBank("nvfp4", *_bank("nvfp4", experts, n, k, generator, groups=groups)))
    for kernel in (_nvfp4_bank_kernel, _mxfp8_bank_kernel):
        kernel.device_caches.clear()
    warm_fused_dequant_kernels(banks)
    warmed = _compiled_binaries()
    assert warmed == len(banks), f"{warmed} binaries for {len(banks)} format and K pairs"
    for bank in banks:
        bank.dequantize_linear()
        for expert in range(experts):
            bank.dequantize_linear(expert, expert + 1)
    after = _compiled_binaries()
    log(f"  [warm-up] {warmed} binaries, {after} after every bank and one-expert slice")
    assert after == warmed, f"{after - warmed} binaries compiled after the warm-up"


def check_speed() -> None:
    """A 16-expert NVFP4 gate/up bank, the eager path in its 4-expert chunks as the bank runs it."""
    generator = torch.Generator(device=DEV).manual_seed(1)
    data, scales, global_scale = _bank("nvfp4", 16, *SHAPES[0], generator)

    def eager_bank():
        for lo in range(0, 16, 4):
            _eager(data[lo : lo + 4], scales[lo : lo + 4], global_scale[lo : lo + 4], "nvfp4")

    def fused_bank():
        dequantize_bank_triton(data, scales, global_scale, "nvfp4")

    times = {}
    for name, fn in (("eager", eager_bank), ("fused", fused_bank)):
        fn()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(5):
            fn()
        end.record()
        end.synchronize()
        times[name] = start.elapsed_time(end) / 5
    gbytes = 16 * SHAPES[0][0] * SHAPES[0][1] * 2.5 / 1e9  # half a byte read and two written per element
    log(
        f"  16-expert [4608, 4608] NVFP4 bank: eager {times['eager']:.1f} ms, fused {times['fused']:.2f} ms "
        f"({gbytes / times['fused'] * 1e3:.0f} GB/s), {times['eager'] / times['fused']:.0f}x"
    )
    assert times["fused"] < times["eager"], "the fused dequant is slower than eager"


def check_spark_speed(metrics: dict[str, float]) -> None:
    """One layer's banks at EP8 and EP4: gate/up and down, fused, as one expert GEMM's forward dequantizes them."""
    generator = torch.Generator(device=DEV).manual_seed(5)
    for experts in SPARK_LOCAL_EXPERTS:
        layer_ms = 0.0
        for n, k, groups in SPARK_SHAPES:
            bank = FrozenExpertBank("nvfp4", *_bank("nvfp4", experts, n, k, generator, groups=groups))
            bank.dequantize_linear()
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(5):
                bank.dequantize_linear()
            end.record()
            end.synchronize()
            ms = start.elapsed_time(end) / 5
            layer_ms += ms
            metrics[f"spark_{experts}x{n}x{k}_ms"] = ms
            gbytes = experts * n * k * 2.5 / 1e9
            log(f"  Spark {experts} experts [{n}, {k}] x {groups} groups: {ms:.2f} ms ({gbytes / ms * 1e3:.0f} GB/s)")
            del bank
            torch.cuda.empty_cache()
        metrics[f"spark_{experts}_experts_layer_ms"] = layer_ms
        log(f"  Spark layer at {experts} local experts: {layer_ms:.2f} ms per dequant of both banks")


@contextmanager
def _env_fast(enabled: bool):
    prev = os.environ.get("HALO_FROZEN_BANK_FAST")
    os.environ["HALO_FROZEN_BANK_FAST"] = "1" if enabled else "0"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("HALO_FROZEN_BANK_FAST", None)
        else:
            os.environ["HALO_FROZEN_BANK_FAST"] = prev


def check_offs_zero_token_skip_bitwise() -> None:
    """``dequantize_bank_triton(offs=...)`` skips zero-token experts without host sync and matches eager bit-for-bit
    on every active expert, without compiling extra binaries beyond ``warm_fused_dequant_kernels``."""
    generator = torch.Generator(device=DEV).manual_seed(7)
    experts = 8
    count_patterns = (
        [5, 0, 12, 0, 0, 7, 0, 3],
        [0, 4, 0, 9, 0, 0, 2, 0],  # expert 0 and last expert both empty
        [0] * experts,  # all experts empty
    )
    for quant_format in ("nvfp4", "mxfp8"):
        for n, k in SHAPES:
            data, scales, global_scale = _bank(quant_format, experts, n, k, generator)
            eager = _eager(data, scales, global_scale, quant_format)
            bank = FrozenExpertBank(quant_format, data, scales, global_scale)
            warm_fused_dequant_kernels([bank])
            warmed = _compiled_binaries()
            with _env_fast(True):
                for counts in count_patterns:
                    offs = torch.tensor(counts, dtype=torch.int32, device=DEV).cumsum(0)
                    got = dequantize_bank_triton(data, scales, global_scale, quant_format, offs=offs)
                    for e, c in enumerate(counts):
                        if c > 0:
                            diff = _bitwise_difference(got[e], eager[e])
                            assert diff == 0, f"{quant_format} [{n},{k}] active expert {e}: {diff} bits differ"
            after = _compiled_binaries()
            assert after == warmed, f"{quant_format} [{n},{k}] offs path compiled {after - warmed} extra binaries"
            log(f"  offs zero-skip {quant_format} [{n}, {k}]: active experts bit-identical, 0 extra compiles")


def check_reentrant_checkpoint_reuse_and_no_leak() -> None:
    """2-step GPU test of ``_FrozenBankGroupedMM`` under ``checkpoint(..., use_reentrant=True)`` (C1):
    grads equal the unstashed path, dequants drop 3x -> 2x per step, and post-backward memory matches no-stash."""
    generator = torch.Generator(device=DEV).manual_seed(11)
    experts, h_dim, i_dim = 8, 512, 512
    bank_gu = FrozenExpertBank("nvfp4", *_bank("nvfp4", experts, 2 * i_dim, h_dim, generator))
    bank_dn = FrozenExpertBank("nvfp4", *_bank("nvfp4", experts, h_dim, i_dim, generator))
    # Include empty experts to exercise offs-skip + ctx reuse together.
    counts = [16, 0, 24, 0, 8, 16, 0, 16]
    offs = torch.tensor(counts, dtype=torch.int32, device=DEV).cumsum(0)
    total_tokens = sum(counts)
    x_src = torch.randn((total_tokens, h_dim), device=DEV, dtype=torch.bfloat16, generator=generator) * 0.25
    probe = torch.randn((total_tokens, h_dim), device=DEV, dtype=torch.bfloat16, generator=generator)

    def _block(x_in: torch.Tensor) -> torch.Tensor:
        gu = frozen_bank_grouped_mm(x_in, bank_gu, offs=offs)
        act = torch.nn.functional.silu(gu[:, :i_dim]) * gu[:, i_dim:]
        return frozen_bank_grouped_mm(act, bank_dn, offs=offs)

    # Warm kernels before comparing memory_allocated().
    for fast in (False, True):
        with _env_fast(fast):
            xw = x_src.detach().clone().requires_grad_(True)
            yw = checkpoint(_block, xw, use_reentrant=True)
            (yw * probe).sum().backward()
            del xw, yw
    gc.collect()
    torch.cuda.synchronize()

    grads: dict[str, list[torch.Tensor]] = {}
    post_mem: dict[str, list[int]] = {}
    deq_counts: dict[str, int] = {}
    orig_deq = FrozenExpertBank.dequantize_linear

    for label, fast, use_ckpt in (
        ("no_stash_ckpt", False, True),
        ("fast_ckpt", True, True),
        ("fast_nockpt", True, False),
    ):
        calls = 0

        def _count_deq(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            return orig_deq(self, *args, **kwargs)

        grads[label] = []
        post_mem[label] = []
        # Plain method swap (not MagicMock) so call_args_list never retains GPU tensors in memory_allocated().
        FrozenExpertBank.dequantize_linear = _count_deq
        try:
            with _env_fast(fast):
                for _step in range(2):
                    x = x_src.detach().clone().requires_grad_(True)
                    y = checkpoint(_block, x, use_reentrant=True) if use_ckpt else _block(x)
                    loss = (y * probe).sum()
                    loss.backward()
                    g = x.grad.detach().cpu()
                    del x, y, loss
                    gc.collect()
                    torch.cuda.synchronize()
                    grads[label].append(g)
                    post_mem[label].append(torch.cuda.memory_allocated())
        finally:
            FrozenExpertBank.dequantize_linear = orig_deq
        deq_counts[label] = calls

    # 2 projections x 2 steps: 3x dequant = 12 calls without stash, 2x dequant = 8 calls with ctx reuse.
    assert deq_counts["no_stash_ckpt"] == 12, f"expected 12 dequants without stash, got {deq_counts['no_stash_ckpt']}"
    assert deq_counts["fast_ckpt"] == 8, f"expected 8 dequants with ctx reuse, got {deq_counts['fast_ckpt']}"
    assert deq_counts["fast_nockpt"] == 8, f"expected 8 dequants without checkpoint, got {deq_counts['fast_nockpt']}"
    for step_i in range(2):
        # Fast checkpointed vs fast uncheckpointed must match bitwise (same kernel & weight).
        assert torch.equal(grads["fast_ckpt"][step_i], grads["fast_nockpt"][step_i]), (
            f"step {step_i}: fast reentrant ckpt grad != uncheckpointed grad"
        )
        # Fast vs no-stash (QuACK vs F.grouped_mm) differ only by bf16 TensorCore accumulation order.
        g_fast = grads["fast_ckpt"][step_i].float()
        g_base = grads["no_stash_ckpt"][step_i].float()
        cos = float(torch.nn.functional.cosine_similarity(g_fast.reshape(-1), g_base.reshape(-1), dim=0).item())
        rel_l2 = float((g_fast - g_base).norm().item() / max(g_base.norm().item(), 1e-12))
        assert cos >= 0.9999 and rel_l2 <= 5e-3, f"step {step_i}: fast vs no-stash cos={cos:.6f}, rel_l2={rel_l2:.3e}"
        # Post-backward allocated memory must equal the no-stash arm to the exact byte (0 bytes leaked).
        assert post_mem["fast_ckpt"][step_i] == post_mem["no_stash_ckpt"][step_i], (
            f"step {step_i}: memory leak fast={post_mem['fast_ckpt'][step_i]} vs "
            f"no_stash={post_mem['no_stash_ckpt'][step_i]}"
        )
    log(
        f"  reentrant checkpoint C1: dequants {deq_counts['no_stash_ckpt']} -> {deq_counts['fast_ckpt']} "
        f"(2 steps), grads matched, post-bwd mem {post_mem['fast_ckpt']} == {post_mem['no_stash_ckpt']}"
    )


@gpu_test_main(exact_world_size=1, prefix="frozen_bank_fused_dequant", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    record_check(checks, "bitwise", check_bitwise)
    record_check(checks, "bank_slices", check_bank_slices)
    record_check(checks, "per_half_global_bitwise", check_per_half_global_bitwise)
    record_check(checks, "warm_up_leaves_no_compile", check_warm_up_leaves_no_compile)
    record_check(checks, "offs_zero_token_skip_bitwise", check_offs_zero_token_skip_bitwise)
    record_check(checks, "reentrant_checkpoint_reuse_and_no_leak", check_reentrant_checkpoint_reuse_and_no_leak)
    record_check(checks, "speed", check_speed)
    record_check(checks, "spark_speed", lambda: check_spark_speed(metrics))
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
