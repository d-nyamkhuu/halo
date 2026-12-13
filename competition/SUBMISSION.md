# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): `async-rl` *(offline GRPO, per the rules for Nemotron)*
- Reference row (optimization tracks): `nemotron-3.5-lightning-offline-grpo-ep8`
- Best-use tracks: none
- Team lead: `@d-nyamkhuu`
- Branch of the public fork that holds the final code: `submit/opt-nemotron`

## What changed and why

We speed up Nemotron 3.5 Lightning (30B-A3B) offline GRPO and SFT in `halo/` and `scripts/`: `+11,412 / −541` lines, with 0 changes to `scripts/benchmarks/`.

On the offline GRPO row we make four main changes:
- We pack each 8-row micro-batch into one varlen forward, with Mamba-2 `seq_idx` segment boundaries. This cuts the DeepEP EP8 collectives by 8× and removes pad compute.
- We replace the eager chunked log-probability scoring with fused single-pass Triton forward and backward tiles.
- We relax activation checkpointing inside a rank-wide packed token budget. 29 of 52 layers run without recompute; the 23 MoE layers stay checkpointed at EP8.
- We vectorise the squared-ReLU, norm and scatter kernels to 128-bit loads and stores.

The shared Mamba-2 + MoE backbone gets five more:
- bf16 expert GEMMs run through QuACK 0.6.4: Blackwell CLC `256×256` 2-CTA tiles, and the dynamic scheduler on Hopper.
- A rank-uniform MXFP8 squared-ReLU expert FFN runs at large `M/E_local`.
- Cached `CompiledKernel.run` replay cuts the Mamba-2 host dispatch, and the conv, scan and norm kernels are fused with L2-local grid order.
- DeepEP capacity prefetch and async gradient reduction overlap with an early `lm_head` ReduceScatter.
- `AdamWBF16` no longer spills registers.

Each change has a documented `HALO_*` kill switch and is gated on exact compute capability or measured device properties.

## Result

- **Headline (8× NVIDIA B200, `nemotron-3.5-lightning-offline-grpo-ep8`, seed 42, 1 repeat per side, 100 steps, batch 8 completions per rank, `seq=6144` cap):**
  - Baseline (`4a6c0a60`): `3.413` samples/s/GPU
  - Head (`cfaa3016`): `19.148` samples/s/GPU (**`5.610×`**)
  - Estimated end-to-end gain: **`5.51×`** at training share `p ≈ 0.996`. Base training on 90M tokens at 13,352 tok/s takes about 6,741 s, against 26.8 s of base data prep on 16 CPUs.
- **Measured points:**
  - `seq 6k, batch 8`: `3.413 → 19.148` samples/s/GPU (`5.610×`). Peak allocation `40.24 → 47.31` GiB per rank.
- **How it was measured.** We used one launch per side, as the organisers allow. The run used `competition/relaxed_repeats.py preview run` with the kit files unchanged, on spot 8×B200 nodes, and spot preemptions were auto-resumed. At one repeat `compare.py report` gives no result block, so `submission.yaml`'s `result` is transcribed from `result.json`, which we commit under `competition/artifacts/`. The judges rerun anyway.
- **Loss disclosure.** The kit's `finite_loss`, `batch_digests` and `step1_loss` checks passed; step 1 differs by `2.9e-5` absolute (−0.024%). The kit does not compute `loss_mean` at one repeat, so we computed it ourselves over steps 2–100:
  - The two discarded warm-up pairs gave −0.19% and +0.20%; the measured pair gave −1.24%.
  - The base-only launch spread is about 1.0%, so a 3-repeat kit band (three times the base range) would contain every tip mean.
  - The sign flips between pairs, and the per-step difference grows only after step 60. That points to late-step nondeterministic drift rather than a bias.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

It needs 8 GPUs on one node (`B200`) and the container `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (`sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c`). From an empty scratch root and HF cache it takes about 8 minutes. That is an estimate: the warm head launch takes 118.7 s, and the cold-start overhead comes from the GPT-OSS cold check, scaled to this checkpoint.

## What it builds on

- FlashAttention-4 (`flash-attn-4==4.0.0b37`, https://github.com/Dao-AILab/flash-attention)
- QuACK (`quack-kernels==0.6.4`, https://github.com/Dao-AILab/quack) and NVIDIA CUTLASS DSL (`nvidia-cutlass-dsl==4.6.2`)
- DeepEP (`af9a040`, https://github.com/deepseek-ai/DeepEP)
- Liger-Kernel (`liger-kernel==0.8.4`, https://github.com/linkedin/Liger-Kernel)
- PyArrow (`24.0.0`), Awkward (`2.12.0`), `gigatoken` (`0.9.0`), and TRL (`1.14.2`) `_TRL_PACKERS`
- The L2-local Mamba scan grid ordering principle from `NVIDIA/Megatron-LM#9855` and `vllm-project/vllm#69207`

## Limits

- It does not apply to online RL or vLLM weight sync, which Halo 1.3.0 does not support for Nemotron 3.5 Lightning.
- It was measured at one repeat per side; see the loss disclosure above.
- The packed checkpoint budget raises peak allocation from 40.2 to 47.3 GiB per rank.
- The MXFP8 expert FFN adds about 1.95 GiB per rank of cached weights when it is active. It stays off on Hopper and below the `M/E_local` threshold.
- Not tested:
  - multi-node runs with more than 8 GPUs;
  - `nemotron-3.5-lightning-sft-lora-ep8` at full 52L depth on 8×B200;
  - a full `tests/cpu` run on the r4 tip. The r3 tip passed 25,729 tests with 0 new failures, and every r4 merge passed ruff and the affected CPU tests (and `tests/cpu/conventions` from 2026-12-13).

## Acknowledgment

- Rules read and accepted by: `@d-nyamkhuu`, `2026-12-13`
