# Proposal

## Why

Prefill on Nano was profiled on 2026-12-21 with
`DS4_METAL_ENCODER_TIMELINE` (one 2048-token block, 1.65 s, the GPU busy
for all of it: kernel durations add up to the block's wall time).

| Part of a 2048-token block | Time | Share | Share of the multiplications |
|---|---|---|---|
| Routed experts (`kernel_m5_expert_mm`) | 840 ms | 51% | 34% |
| Dense Q8_0 projections (TensorOps, `..._nax_direct_rhs_n128`) | 340 ms | 21% | 66% |
| MoE router (`kernel_mul_mv_f32_f32_4`) | 231 ms | 14% | 0.6% |
| Attention, 8 layers (293 ms at 32k context) | 91 ms | 5% | |
| GDP scan, 32 layers | 60 ms | 3.6% | |
| Residual reads and writes, convolutions, norms | 70 ms | 4% | |

The router is the outlier: 3072 x 512 F32 weights, 8.2 ms a layer on 28
layers. It takes the "generic multi-row path" of
`ds4_gpu_matmul_f32_impl`: one threadgroup of 32 x 8 threads for every
(token, two output rows), so 524,288 threadgroups a layer, and every
token reads the whole 6.3 MiB weight matrix again (12.9 GiB of weight
loads a layer). At width 3072 a row has 96 quant blocks, so two of the
eight simdgroups own no block and only pad the reduction with zeros.

The fast kernel that exists (`kernel_mul_mm_f32_f32_full`, gated on
DeepSeek V4.1's 5120 x 384 router) changes the order of the additions.
Owner decision, 2026-12-21: output stays bit for bit, so that kernel is
out of scope here.

## What Changes

Every step keeps each router logit's arithmetic: the same 16 weights per
lane, the same four `dot` calls added in the same order, the same
`simd_sum`, the same cross-simdgroup reduction
(`helper_mv_reduce_and_write`).

1. **Four output rows per threadgroup** on that path (`nr0` 4, which the
   kernel already instantiates). Measured with probe
   `DS4_M5_ROUTER_NR0=1` in `.claude/worktrees/m5-route-hist` (branch
   `probe/m5-route-hist`, uncommitted): frontier logits byte-identical
   at 2048, 4096, 6144 and 8192; router 8.26 -> 7.19 ms a layer (-13%),
   about 30 ms a block, +1.8% prefill. Halving the launches bought only
   13%, so the launches are not the main cost: the weight reads are.
2. **A rows kernel**: the same threadgroup shape and lane-to-block
   assignment, but a threadgroup keeps its rows' weights in registers
   and walks a tile of tokens, reducing and writing one token at a time.
   The weights are then read once per tile instead of once per token.
   Precedent in this tree: `kernel_mul_mv_q8_0_f32_rows_seq4` ("each
   row's arithmetic is the single-row matvec's"). Estimate: router
   8.2 -> 3.5 to 5 ms a layer, +4% to +9% prefill; probability of at
   least +4%: about 55%. Unknowns: the cost of two threadgroup barriers
   per token inside the loop, and whether the Metal compiler keeps the
   `dot` contraction of the original kernel (the gate decides).
3. **Six simdgroups at width 3072** (not tried; the probe did not
   apply): the two idle ones contribute +0.0 lanes to a sum that already
   has 24 of them, so the result should be identical with a quarter
   fewer threads. Nano only; Flash (5632, 176 blocks) keeps eight.

Steps 2 and 3 are built only if their probe passes the gate.

## Measurement

- Gate, fixed before any speed number: `sf-m5-bench
  --dump-frontier-logits-dir`, every frontier file byte-identical to the
  base build, on a prose prompt and a code prompt, frontiers 2048 to
  32768, plus prompt lengths that are not multiples of 32 (2000 and
  5000 tokens) and one image prompt. Then the decode gate of the
  overnight work (raw greedy logprobs over 48 steps), plain and MTP.
- Flash under `--ssd-streaming`: same gate on one frontier.
- Speed: router ms a layer from the encoder timeline, and prefill
  tokens/s by A B B A at 2048, 8192 and 32768.

## Impact

- `ds4_metal.m`, generic branch of `ds4_gpu_matmul_f32_impl`; for step 2
  one kernel instance in `metal/dense.metal`. Both are upstream files
  shared by every F32 matmul with more than eight rows: in this child
  that is the router and the MTP predictor's router only. One new sync
  conflict site, marked at the cut.
- `make test` and `ds4_test --metal-kernels`; a reduction-equality test
  beside `tests/test_metal_q8_reduction.m` if step 2 lands.
- Tensor parallelism: untested, as for the decode changes.

## Results (2026-12-21)

Step 2 built as `kernel_mul_mv_f32_f32_4_tok` (`metal/dense.metal`),
reached from the generic multi-row branch of `ds4_gpu_matmul_f32_impl`
whenever a lane holds at most two blocks. Step 3 is folded in: in one
pass the simdgroups past the last block are left out (six at Nano's
width), and the final 32-lane sum still sees zeros there. Step 1 is
superseded: the old path is no longer reached by the router.

Variants on Nano (router ms a launch from the encoder timeline, frontier
logits at 2000, 5000 and 8000; all byte-identical to the base):

| Rows / blocks a lane / tokens a reduction / tokens a threadgroup | ms |
|---|---|
| base (generic path, two rows, one token) | 6.41 |
| 4 / 1 / 4 / 32 | 1.35 |
| 4 / 1 / 4 / 64 | 1.35 |
| 4 / 1 / 8 / 64 | 1.31 |
| 8 / 1 / 4 / 32 | 1.69 |
| 8 / 1 / 4 / 64 | 1.61 |
| 4 / 2 / 4 / 32 | 2.13 |
| 4 / 1 / 8 / 64, six simdgroups (kept) | 1.24 |

Kept: four rows, eight tokens a reduction, 64 a threadgroup; Flash's
5632 inputs take two blocks a lane and two rows at the same register
budget.

Gate, all byte-identical to the base build: frontier logits on prose
(2000 to 32000 every 3000, and 2048, 12288, 22528, 32768) and on C code
(2000 to 17000 every 3000), 48-step greedy logprobs (plain, `--mtp`,
image prompt). Two runs of the base gave identical files, so the gate is
deterministic. Flash under `--ssd-streaming`, 5000 tokens: logits
identical, router 10.5 -> 5.1 ms a launch, prefill 216 -> 222 tokens/s
(one run; Flash prefill is bound by expert reads).

Speed, Nano, A B B A, three quads, prose frontiers 2048 to 32768:

| | Median gain | Per quad |
|---|---|---|
| Whole sweep | +10.1% | +7.5% +10.1% +10.3% |
| At 2048 | +12.2% | +7.0% +12.2% +12.3% |
| At 8192 | +9.6% | +8.1% +9.6% +10.4% |
| At 32768 | +9.2% | +4.7% +9.2% +11.0% |

Checks: `make test` passes; `ds4_test --metal-kernels` has a new case
that compares the batched router with one-token matvecs bit for bit at
both widths, 77 tokens (it fails when the final sum is reordered);
`--metal-short-prefill`, `--long-context` (31315 tokens) and
`--streaming-decode-prefill-correctness` pass on Nano. Decode is not
touched: eight tokens or fewer take the other paths.
