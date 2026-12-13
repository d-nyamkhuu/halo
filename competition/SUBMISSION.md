# Submission

## Track

- Track: `opt-gpt-oss`
- Model: `unsloth/gpt-oss-20b-BF16`
- Category (optimization tracks): `other` *(the kit README's category for this offline GRPO row; open decision on `other` as the main row, with fallback `gpt-oss-20b-sft-ep2`)*
- Reference row (optimization tracks): `gpt-oss-20b-offline-grpo-ep8`
- Best-use tracks: none
- Team lead: `@d-nyamkhuu`
- Branch of the public fork that holds the final code: `submit/opt-gpt-oss`

## What changed and why

We speed up GPT-OSS-20B offline GRPO, SFT, online GRPO and vLLM weight sync in `halo/` and `scripts/`: `+11,195 / −629` lines, with 0 changes to `scripts/benchmarks/`.

On `gpt-oss-20b-offline-grpo-ep8` we make two main changes:
- We collapse each 8-row micro-batch into one packed varlen forward (`HALO_OFFLINE_GRPO_PACK`). That removes 7/8 of the per-layer DeepEP EP8 collectives and the pad compute, and `batch_digests` stay identical.
- We warm TRL's log-prob Triton variants at init (`HALO_TRL_LOGPROB_WARM`), so no kernel compiles inside the training window.

Across the shared MoE and attention stack:
- bf16 expert GEMMs run through QuACK 0.6.4: CLC `256×256` on SM100/103, and the dynamic scheduler on SM90.
- Gate-up is packed into one grouped GEMM, with a skew-balanced token-tiled unpermute backward and fused bias-GLU.
- SM100 FA4 sliding attention gets its own optimisation and a self-checked TVM-FFI direct dispatch, now with a slimmer varlen dispatch.
- Small-batch EP2 regions are captured in scoped per-layer CUDA graphs, with a rank-safe backward fallback.
- DeepEP capacity prefetch and async gradient reduction overlap with an early head ReduceScatter.
- Online GRPO gets rollout prefetch and a streamed vLLM weight push.
- `AdamWBF16` no longer spills registers; the cap is 40 on SM100/103.
- 16-CPU raw-text prep goes through Arrow-direct `gigatoken`.

Each change has a `HALO_*` kill switch.

## Result

- **Headline (8× NVIDIA B200, `gpt-oss-20b-offline-grpo-ep8`, seed 42, 1 repeat per side, 100 steps, batch 8 completions per rank, `seq=6144` cap):**
  - Baseline (`4a6c0a60`): `16.147` samples/s/GPU
  - Head (`89e4fa63`): `23.653` samples/s/GPU (**`1.465×`**)
  - Estimated end-to-end gain: **`1.452×`** at training share `p ≈ 0.981`. Base training on 90M tokens at 60,848 tok/s takes about 1,479 s, against 28.3 s of base data prep on 16 CPUs.
- **Measured points:**
  - `seq 6k, batch 8`: `16.147 → 23.653` samples/s/GPU (`1.465×`). Peak allocation `68.67 → 40.40` GiB per rank.
- **How it was measured.** We used one launch per side, as the organisers allow. The run used `competition/relaxed_repeats.py preview run` with the kit files unchanged, on spot 8×B200 nodes, and spot preemptions were auto-resumed. At one repeat `compare.py report` gives no result block, so `submission.yaml`'s `result` is transcribed from `result.json`, which we commit under `competition/artifacts/`. The judges rerun anyway.
- **Loss disclosure.**
  - **Step 1 is a knife edge.** It passes on B200 at **+0.9965%** against the kit's 1% floor, inside the band by `1.1e-6` absolute. Base step 1 is only `0.0329`, so an ordinary bf16 reduction-order shift of `3.3e-4` comes close to 1%. A rerun on other hardware could land on either side.
  - **Later steps.** Our own steps 2–100 `loss_mean` check gives **−0.209%** on the measured pair and +0.006% on the discarded warm-up pair. Both pass an independent 0.5% floor, and batch digests are identical.
  - **Late RoPE builds.** Both arms build a Triton RoPE kernel (`_triton_rope`) late, at steps 3–4 on a cold cache. This happens in base as well and is not caused by our change.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-offline-grpo-ep8 --point 6144x8
```

It needs 8 GPUs on one node (`B200`) and the container `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (`sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c`). It takes 6 minutes from empty scratch, HF cache and HOME. We measured that in fresh containers: 342 s wall on head and 348 s on base, including downloads, data build and compilation.

## What it builds on

- FlashAttention-4 (`flash-attn-4==4.0.0b37`, upstream FA#3062, https://github.com/Dao-AILab/flash-attention)
- QuACK (`quack-kernels==0.6.4`, https://github.com/Dao-AILab/quack) and NVIDIA CUTLASS DSL (`nvidia-cutlass-dsl==4.6.2`)
- DeepEP (`af9a040`, https://github.com/deepseek-ai/DeepEP)
- Liger-Kernel (`liger-kernel==0.8.4`, https://github.com/linkedin/Liger-Kernel)
- PyTorch CUDA Graphs and vLLM NCCL weight transfer
- PyArrow (`24.0.0`), Awkward (`2.12.0`), `gigatoken` (`0.9.0`), and TRL (`1.14.2`) `_TRL_PACKERS`
- TRL (`1.14.2`) `selective_log_softmax`, whose Triton `logprob_entropy` kernel we warm but do not change

## Limits

- It was measured at one repeat per side, and the step-1 margin is thin; see above.
- Scoped CUDA graphs disable above 4096 tokens and when VRAM headroom is low, so they are inactive on this row.
- FA4 TVM-FFI dispatch and the SM100 sliding optimisation apply only to datacenter Blackwell, `(10,0)/(10,3)/(11,0)`.
- Not tested:
  - multi-node runs with more than 8 GPUs;
  - CP8 (`64k/128k`);
  - the `par-*` layouts;
  - full 24-layer online GRPO and weight-sync runs on B200;
  - a full `tests/cpu` run on the r4 tip. The r3 tip passed 25,745+ tests with 0 new failures, and every r4 merge passed ruff and the affected CPU tests (and `tests/cpu/conventions` from 2026-12-13).

## Acknowledgment

- Rules read and accepted by: `@d-nyamkhuu`, `2026-12-13`
