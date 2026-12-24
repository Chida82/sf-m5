# Proposal

Takes the parts of upstream PRs #1444 (`c0bd933`) and #1453 (`78b9adf`) that
matter on an M5 Max, both open on 2026-12-24.

## Why

Nano is served with `--ctx 262144`, and decode slows as the context fills: the
sparse-attention index scores every cached key and picks the best 2,048 on one
threadgroup per row. Reported on an M5 Max 128 GB with Nano, greedy: 54.2 to
57.9 tokens/s at 60k tokens, 48.3 to 55.2 at 110k. That compares two stacks
of PRs that differ in more than #1444, one of them with F16 caches, so it is
an indication and not this change's gain. Another tester saw no effect up to
98k from a combination with #1465.

The README of this child stops at 32k: there is no baseline above it.

## What Changes

0. **Baseline**: decode and MTP speed at 32k, 64k, 128k, and the share of the
   index in a token. If it is under 5% at 128k, the change stops here.
1. **#1444, decode and MTP verify**: scoring that keeps the query in registers
   (`kernel_m5_dsa_scores_rows`), and the top-k split over many threadgroups.
   Same products, same order, same ties.
2. **#1453**: split decode attention reads each K/V row once for two heads.
   Under 1% on Flash; kept only if it shows here.

Not taken: the tiles for M5 Ultra, and the Flash prefill tile alignment at
very long context, since Flash is served with 131,072 tokens. F16 caches
(#1443) change logits and stay out.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None.

## Impact

- `metal/mistral5.metal`, `ds4_metal.m`, `tests/ds4_test.c` (textual conflict
  there only). A small shared buffer for histograms, about 49 KB on M5 Max.
- Below the split threshold of 16,384 keys only the scoring kernel changes.

## Results (2026-12-24)

Nano, plain decode, tokens/s. The first column is `main`; the next two are one
build with the index kernels switched off (A) and on (B), order A B B A:

| Context | `main` | Off | On | Change |
|---|---|---|---|---|
| 2048 | 70.1 | 72.2 | 71.8 | -0.6% (noise) |
| 8192 | 70.9 | 70.2 | 70.6 | +0.6% (noise) |
| 32768 | 66.4 | 66.0 | 69.3 | +4.9% |
| 65536 | not run | 60.2 | 68.3 | **+13.4%** |
| 131072 | 50.4, 50.9 | 50.8 | 66.0 | **+29.8%** |

Prefill does not use these kernels. 48-step logprobs and 160 tokens with
`--mtp` are byte-identical to `main` after prompts of about 20k and 64k
tokens.

Baseline and index share, measured after the port on `e23f967` and on the final
build. The share is the extra time per token when the index runs twice, which
leaves the output unchanged. `--mtp` rows cover 256 tokens in one session:

| Context | Index share, `main` | Index share, final | `--mtp`, `main` | `--mtp`, final | Change |
|---|---|---|---|---|---|
| 2048 | not run | not run | 67.9 | 69.0 | +1.6% |
| 32768 | 5.7% | 2.6% | 81.0 | 84.3 | +4.2% |
| 65536 | 16.3% | 3.4% | 56.7 | 65.5 | **+15.6%** |
| 131072 | 28.8% | about 5% | 60.1 | 78.7 | **+31.0%** |

Both builds emit the same tokens in the same number of MTP cycles. All three
lengths pass the 5% stop rule. `--mtp` speeds differ between lengths because
the text, and so the draft acceptance, differs.

`test_metal_m5_dsa_exact` checks scores and ordered positions against an
exact integer reference, ties and zeros included.

**Paired heads (#1453): left out.** +0.2% at 2048 and +0.6% at 8192 over eight
runs, inside the spread of the runs. Each token reads at most 2,048 selected
keys, so the gain does not grow with context.

Only the parts for one or two rows were taken from #1444; its wider prefill
tiles and 1024-thread selection were not measured here.
