# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: none
- Team lead: `@d-nyamkhuu`
- Branch of the public fork that holds the final code: `submit/opt-inkling`

## What changed and why

We speed up Inkling-2-Mini LoRA SFT, and Inkling-2-Small's frozen-expert banks, in `halo/` and `scripts/`: `+14,084 / −473` lines, with 0 changes to `scripts/benchmarks/`. Unused multi-GPU EP/FSDP2 code is excluded.

- **Attention.** We replace compiled FlexAttention with Ring-TMA zero-spill factored relative-attention Triton kernels. On SM100/103 they pipeline the dKV pass, reuse K/V across 128 query rows and use a warp-specialised backward, with gather-free direct bias-ring helpers.
- **CUDA graphs.** We capture the entire 48-pass looped trunk in scoped CUDA graphs at `B=1`, up to 8192 tokens on large-HBM GPUs. That cuts kernel launches by 99.2%.
- **Frozen MoE experts.** Dispatch goes through QuACK 0.6.4 with a fused softcapped-SwiGLU epilogue, plus an architecture-gated persistent MXFP8 frozen FFN.
- **Looped primitives:**
  - streaming BlockResidual, with Q=1 split-H and a fused RMSNorm and cast;
  - 128-bit vectorised MessageGate and BlockResidual;
  - a spill-free ShortConv backward;
  - 1-read scatter permute with a vectorised unpermute backward;
  - fused attention norm-gate;
  - fused PEFT LoRA linear.
- **Memory.** We add deferred `message_input` recompute with per-pass loop activation checkpointing.
- **Other.** `AdamWBF16` no longer spills registers. Small's frozen quantized banks are faster, with `0 B` reentrant leak. 16-CPU raw-text prep goes through Arrow-direct `gigatoken`.

Each change has a documented `HALO_*` kill switch.

## Result

- **Headline (1× NVIDIA B200, `inkling2-mini-sft-lora-1gpu`, seed 42, 1 repeat per side, 25 steps, 9 points both sides fit):**
  - Baseline (`4a6c0a60`): `3,287.9` tokens/s/GPU (geometric mean)
  - Head (`4a8fd855`): `17,385.5` tokens/s/GPU (geometric mean; **`5.288×`**)
  - Estimated end-to-end gain: **`5.26×`** at training share `p ≈ 0.9988`. Base training on 95.8M tokens at about 3,970 tok/s takes about 24,126 s, against 29.1 s of base data prep.
- **Measured points (`base → head` tokens/s/GPU):**
  - `seq 1k, batch 1`: `1,379.1 → 11,551.1` (`8.376×`; peak `53.6 / 59.8` GiB)
  - `seq 1k, batch 16`: `3,697.5 → 21,801.2` (`5.896×`; peak `119.1 / 155.4` GiB)
  - `seq 2k, batch 1`: `2,683.7 → 15,100.6` (`5.627×`; peak `58.0 / 69.0` GiB)
  - `seq 2k, batch 12`: `3,864.3 → 19,514.2` (`5.050×`; peak `154.1 / 153.5` GiB)
  - `seq 4k, batch 1`: `3,847.3 → 17,792.6` (`4.625×`; peak `66.7 / 87.3` GiB)
  - `seq 4k, batch 7`: `3,967.4 → 18,411.0` (`4.641×`; peak `171.5 / 151.7` GiB)
  - `seq 8k, batch 1`: `3,882.0 → 18,914.1` (`4.872×`; peak `84.2 / 123.9` GiB)
  - `seq 8k, batch 3`: `3,919.1 → 17,926.9` (`4.574×`; peak `154.1 / 153.5` GiB)
  - `seq 16k, batch 1`: `3,656.3 → 17,604.7` (`4.815×`; peak `119.1 / 155.4` GiB)
  - `seq 32k, batch 1`: does not fit on base → head `14,571.8` at `155.6` GiB. The kit leaves this point out of the gain.
- **How it was measured.** We used one launch per side, as the organisers allow. The run used `competition/relaxed_repeats.py preview run` with the kit files unchanged, on a spot 1×B200. The kit's base max-batch search found 16, 12, 7, 3, 1 and 0 for 1k–32k, matching r1. At one repeat `compare.py report` gives no result block, so `submission.yaml`'s `result` is transcribed from `result.json`, which we commit under `competition/artifacts/`. The judges rerun anyway.
- **Checks.** All 9 paired points passed `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss` and `loss_band`. No Triton binary was built after step 1 on any measured head.
- **Numerics disclosure.**
  - The 128-row forward tile on SM100/103 unsplit GQA D128 and the vectorised kernels give near-identical losses, not bitwise ones. Five points show a step-1 |Δ| above 0.1%, all inside the kit's 1% band.
  - The CUDA-graph backward at 8192 tokens is not bitwise: the grad-norm relative difference is about `1.6e-4`. The captured path skips the eager deferred message recompute, as it already did at ≤4096 tokens.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x1
```

It needs 1 GPU (`B200`) and the container `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (`sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c`). From an empty scratch root and HF cache it takes about 5 minutes. That is an estimate: the warm head launch takes 41.7 s, plus the cold download, weight conversion and compile. No cold check ran on this row.

## What it builds on

- QuACK (`quack-kernels==0.6.4`, CuTe-DSL `gemm_epilogue`, https://github.com/Dao-AILab/quack) and NVIDIA CUTLASS DSL (`4.6.2`)
- Liger-Kernel (`liger-kernel==0.8.4`, https://github.com/linkedin/Liger-Kernel)
- PyTorch CUDA Graphs and ATen `addmm_` / cuBLAS alpha
- vLLM Inkling dynamic short-convolution tap sum (`d98eaeac8`) and `transformers#51355` (`message_input` recompute concept)
- PyArrow (`24.0.0`), Awkward (`2.12.0`), `gigatoken` (`0.9.0`), and TRL (`1.14.2`) `_TRL_PACKERS`

## Limits

- It was measured at one repeat per side.
- `32768×1` fits only on head, so the kit leaves it out of the gain.
- Scoped CUDA graphs apply only at `world_size=1` and `B=1`, up to 8192 tokens; below the HBM threshold the cap is 4096. At 8192 tokens the captured backward is not bitwise.
- QuACK gated epilogue and BlockResidual Q=1 split-H default off on SM120.
- The warp-specialised attention backward was measured on SM100. On SM103 it is assumed to work.
- Persistent MXFP8 frozen banks (`+1.42 GiB` across 24L) require `HALO_FP8_EXPERTS=0` when saving or gathering unpacked expert weights.
- Not run:
  - full 48L `inkling2-small-sft-lora-ep4` on 4×B200;
  - a full `tests/cpu` run on the r4 tip. The r3 tip passed 25,772+ tests with 0 new failures, and every r4 merge passed ruff and the affected CPU and GPU tests (and `tests/cpu/conventions` from 2026-12-13).

## Acknowledgment

- Rules read and accepted by: `@d-nyamkhuu`, `2026-12-13`
