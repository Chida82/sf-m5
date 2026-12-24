# Proposal

## Why

The routed experts are half of Nano's prefill: `kernel_m5_expert_mm`
takes 840 ms of a 1.65 s block of 2048 tokens (profile in
`70-prefill-router-rows`), 14.8 ms for the up product and 16.4 ms for
the down product on each of 28 layers. They run at about 8.6 TFLOPS,
against about 40 for the dense projections on TensorOps. Owner
decision, 2026-12-21: output stays bit for bit, so a TensorOps expert
kernel is out of scope here; what is left is the cost around the
products.

The kernel multiplies 32 weight rows by a tile of up to 32 routes. For
every tile and every 32 columns it dequantizes the MXFP4 weight block
again, stages the tile's inputs, and crosses two threadgroup barriers.

Routes per expert in one 2048-token block (probe `DS4_M5_ROUTE_HIST=1`
in `.claude/worktrees/m5-route-hist`, branch `probe/m5-route-hist`,
uncommitted; 56 layer-batches each):

| | Prose | C code |
|---|---|---|
| Experts used per layer, of 512 | 290 | 372 |
| Routes per used expert: median / p90 / max | 17 / 127 / 2048 | 18 / 137 / 1720 |
| Tile slots filled today | 88.2% | 85.1% |
| Slots saved by sizing the last tile to the remainder | 5.1% | 6.6% |
| Routes in experts with more than 64 routes | 81% | 76% |
| Routes in experts with more than 128 routes | 69% | 58% |

Two readings. Tiles are already nearly full, so fitting the last tile
to the remainder is closed before building: at most 2% to 3% of prefill.
And most of the work sits in a few dozen busy experts per layer, each
of which dequantizes the same weight block once per 32 routes.

## What Changes

Every step keeps each output element's arithmetic: the same
`simdgroup_multiply_accumulate` calls over the same 8-wide column
slices in the same order, per (weight row, route). The 8, 16 and 32
route variants already rely on this.

0. **Cost split of a tile step** (probe only): time the kernel with the
   32-route variant forced for every expert, and with the dequant
   replaced by a read of pre-unpacked weights for one layer. This says
   how much of a step is dequant and barriers, which is all the later
   steps can save. Stop here if that share is under 20%.
1. **64-route tiles for experts with more than 32 routes** (and 128 if
   the staging fits threadgroup memory): one dequant and one pair of
   barriers per column block then serve 64 routes. On the measured
   route counts the number of tile steps falls to 64% to 66% of today.
2. **Double-buffered weight tile**, as `kernel_mul_mm_mpp_direct_rhs`
   does: the next column block is dequantized into a second buffer while
   the current product runs, one barrier per step instead of two.

Estimate for 1 and 2 together: +3% to +8% prefill; probability of at
least +3%: about 40%. Lower confidence than `70-prefill-router-rows`:
the share step 0 measures is not known yet.

## Measurement

- Gate and speed harness as in `70-prefill-router-rows`: frontier
  logits byte-identical on prose and code from 2048 to 32768, unaligned
  prompt lengths, an image prompt, the 48-step decode gate, Flash under
  `--ssd-streaming` (the grouped path serves it too, through the slot
  pool).
- Speed: `kernel_m5_expert_mm` ms per launch from the encoder timeline,
  up and down apart, and prefill tokens/s by A B B A.
- The prefill chunk stays 2048: measured on 12288 tokens, 1024 gives
  1057 tokens/s, 2048 gives 1136, 4096 gives 1101, 6144 gives 1058, with
  identical logits in all four.

## Impact

- `metal/mistral5.metal` (`m5_expert_tile`, `kernel_m5_expert_mm`) and
  the threadgroup memory its dispatch requests in
  `ds4_gpu_m5_expert_mm_tensor`. Mistral-only code: no new conflict
  with other models' kernels at a sync.
- Decode is untouched: fewer than 64 tokens take the ungrouped path.
- `make test`, `ds4_test --metal-kernels`, and `make test-metal-moe-prefill`.

## Results (2026-12-21): closed

Built in the `perf/m5-prefill` worktree behind probes, measured,
reverted. `kernel_m5_expert_mm` ms a launch from the encoder timeline,
frontiers 2000, 5000 and 8000 (all variants gave byte-identical logits):

| Variant | ms a launch |
|---|---|
| base | 12.29 |
| C staged in B's memory (8 KiB of threadgroup memory, not 12) | 12.21 |
| 64-route tiles above 32 routes | 12.82 |
| 64-route tiles above 64 routes | 12.78 |
| 128-route tiles above 64 routes | 14.75 |
| 128-route tiles above 128 routes | 15.09 |
| route tiles split 2 / 8 / 16 ways (today 4) | 12.70 / 11.94 / 12.53 |

Halving the dequantizations and barriers per route made the kernel
slower, so step 0's question is answered without its probe: they are not
what limits it. At about 8.6 TFLOPS the FP32 `simdgroup_float8x8`
products themselves are the bound, and only half-precision operands
(TensorOps) would go past them, which changes rounding. A repeated
timeline of the 2- to 8-way splits moved between 15.0 and 16.6 ms on the
same setting as the machine warmed: none is a measurable gain. The
double-buffered weight tile (step 2) was not built, since the weight
stage is not the bound. Nothing lands.

**Superseded on 2026-12-24** by `86-prefill-register-experts`: building the
operands in SIMD-group registers, with no threadgroup memory and no barriers,
gives +14% to +20% prefill with identical logits. The bound was the staging,
not the products.
