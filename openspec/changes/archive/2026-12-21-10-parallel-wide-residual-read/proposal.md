# Proposal

## Why

`kernel_m5_wr_read_rms` runs 101 times per token: before every MoE, every
mixer, every FFN, and the head. It is dispatched as one threadgroup of
256 threads per token, so one GPU core reads the whole 3 x 3072 wide
residual. It costs about 16.7 us per call, about 1.65 ms per token, 12%
of the token's GPU time (`05-decode-stage-profile`).
`kernel_m5_wr_write`, the same size of work on 12 threadgroups, costs
3.7 us.

Three probes on a discarded worktree build, 2026-12-20:

- Seven of the nine barriers replaced by in-SIMD-group shuffles, same
  additions: 1 us per call gained, logits no longer bit-identical. Dead.
- No reduction at all (thread-local scale): 15.2 us per call. The read on
  one core is the cost, not the barriers.
- Timing only, wrong output: the read on 12 threadgroups, no shared sum.
  3.2 us per call, greedy decode 75.0 against 69.9 tokens/s, +7.4%. This
  is the upper bound.

## What Changes

- Step 0, exact: three launches. Read on 12 threadgroups; one threadgroup
  sums the squares in today's order (per-thread strided sums, then the
  same stride tree); scale on 12 threadgroups. Estimated 11 us per call,
  about +3% to +4%. Kept only if raw logits are bit-identical.
- Step 1, needs the owner's approval before it is built: two launches,
  each threadgroup writes a partial sum and the scale launch adds the 12
  partials. Same RMS, different addition order, so output is not
  bit-identical to upstream. Up to +7.4%.

Probability of at least +3%: about 75%.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None at step 0. Step 1 changes floating-point rounding of every norm.

## Impact

- Code: `metal/mistral5.metal` (`kernel_m5_wr_read_rms`), `ds4_metal.m`
  (`ds4_gpu_m5_wr_read_rms_tensor`). Both are upstream code: a permanent
  sync site.
- Prefill uses the same kernel with one threadgroup per token, already
  parallel across tokens; it must not get slower.

## Results (2026-12-21)

Neither step 0 nor step 1 was built. A smaller change won: keep the one
threadgroup, but in the Nano shape (E 3072, three residual rows, 256
threads) issue all twelve loads per thread before any store, keep the
values in registers across the same reduction, then scale. Same
arithmetic, same order. Worktree `.claude/worktrees/m5-10`, branch
`perf/m5-10`, uncommitted.

| Variant | Raw logits | plain | mtp-code | mtp-k100 |
|---|---|---|---|---|
| registers, norm weight read at the end (kept) | identical | +3.2% | +2.3% | +2.2% |
| same plus an extra `mem_none` barrier | identical | same as kept (A/B +0.02%) | | |
| norm weight preloaded into registers | **different**, greedy text changes | +5.8% | +3.5% | 0% |
| generic 16-wide loop with a bounds test | different | -1.3% | | -4.7% |
| in-SIMD shuffles for the reduction | different | about 0 | | |

The preloaded variant is faster but changes greedy output: fast-math
contracts `a * inv * nw` differently when `nw` is in a register. Step 1
(partial sums over 12 threadgroups) stays possible but changes rounding
everywhere; it needs the owner's approval and was not attempted.

## Owner decision (2026-12-21)

No change that alters bit-for-bit output is taken for now: the levers
here that change rounding stay unbuilt. Only the bitwise part lands.
