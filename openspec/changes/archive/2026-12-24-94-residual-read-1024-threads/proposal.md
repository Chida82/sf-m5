# Proposal

Takes the second commit of upstream PR #1438 (`45e10d6`), open on 2026-12-24.

## Why

Before every block the GPU mixes the three residual rows into one and
normalises it. At decode that is one threadgroup of 256 threads, so it waits on
memory. Upstream measured +4.0% greedy and +3.4% with one draft on resident
Flash (M5 Ultra). Nano already has a register variant of this read
(`10-parallel-wide-residual-read`) and reads two residuals per launch
(`27-fused-residual-reads`), so less is left there; Flash still uses the
generic loop.

## What Changes

1. `kernel_m5_wr_read_rms3_wide`: 1024 threads mix the rows into threadgroup
   memory. The first 256 threads then add the squares in the order of the
   256-thread kernel, so the bits do not change.
2. `kernel_m5_wr_read_rms3_wide2`: the same for the two-reads-in-one launch,
   which upstream does not have.

One or two rows, three streams, widths 1024 to 6144, and only if the pipeline
allows 1024 threads. Anything else keeps the old kernels. If one logit bit
changes on Nano or Flash, the change is closed.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None.

## Impact

`metal/mistral5.metal`, `ds4_metal.m`, a kernel test in `tests/ds4_test.c`.
Conflicts with #1438 at the next sync if upstream merges it.

## Results (2026-12-24)

Raw logits identical with the kernels on and off, Nano and Flash, plain and
`--mtp`. Decode gain, alternating on and off in one process:

| Model | Prompt | plain | `--mtp` |
|---|---|---|---|
| Nano | 1500 | +1.5% | +1.3% |
| Nano | 6000 | +1.1% | +1.5% |
| Flash, source code | 1200 | +2.8% | |
| Flash, source code | 700 | +2.6% | |
| Flash, prose | 700 | | +0.8% |

Together with `96-index-skip-dense-prefix` and `98-grow-attention-caches`,
against `main` on Nano, 8 processes in mirrored order, medians: at 1500 tokens
plain +2.3%, `--mtp` +2.4%; at 12000 tokens +1.4% for both. Same logits and
tokens in every run. Parity oracle against upstream dd23541: 10 of 10.
