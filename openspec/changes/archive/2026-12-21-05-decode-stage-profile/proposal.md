

## Overnight results (2026-12-21)

Every change below was judged by an A B B A harness (three quads, median
ratio with a bootstrap CI; A/A noise about 0.5%) and a gate: raw greedy
logprobs over 48 steps bit for bit. All kept changes pass the gate and
leave every output text identical, greedy and sampled with a fixed seed.

| Change | Status | Gain alone |
|---|---|---|
| 10 wide-residual read in registers | keep | +2.2% to +3.2% |
| 20 draft head on the first 131,072 rows | keep | +1% to +3.6% (MTP only) |
| 25 three GDP convolutions in one launch | keep | +1.1% to +1.3% |
| 27 two residual reads in one launch | keep (new) | +1.0% to +1.4% |
| 30 mixer projections in one launch | closed | +0.4% plain, 0% MTP |
| 35 MTP cache primed during prefill | keep | +0.7% to +3.1% (MTP, more on long prompts) |
| 40 commit every 4 layers | keep | +2.2% to +2.5% |
| 45 draft policy by confidence | closed | under 0.3% possible |
| 47 chained second draft | probe | see its proposal |
| 48 sampler (top-k blocks, min-p short list, verify buffer) | keep | +1.6% to +2.8% (sampled only) |
| 50 Q8_0 rows per threadgroup | closed | -0.5% to -1.9% |
| 60 concurrent MoE FFN | closed | 0% |

All kept changes together, `.claude/worktrees/m5-combo` (branch
`perf/m5-combo`, uncommitted, settings as defaults), against the
unmodified base:

| Kind | Base t/s | Combined t/s | Gain |
|---|---|---|---|
| plain (greedy) | 69.91 | 76.30 | +9.1% |
| plain-k100 | 69.00 | 76.52 | +10.8% |
| plain-t1 (min-p 0.05) | 65.19 | 71.88 | +10.4% |
| mtp-code (greedy) | 80.97 | 90.84 | +12.1% |
| mtp-k100 (owner's setting) | 78.00 | 88.97 | +14.1% |
| mtp-t1 | 68.84 | 77.47 | +12.7% |
| mtp-long (greedy, 170-line prompt) | 85.35 | 96.10 | +12.4% |
| mtp-long-k100 | 76.33 | 90.10 | +18.0% |

Prefill speed unchanged within noise. `make test` passes in the combined
tree (the sampling tests name every new case). Model-backed: an image
prompt gives the same text on base and combined, with and without MTP;
`ds4_test` metal-kernels, metal-short-prefill, long-context and
streaming-decode-prefill-correctness pass; session-snapshot fails the
same way on the unmodified base (Mistral snapshot save), and the two
vector tests have no Mistral fixture. The parity oracle against upstream
(`tools/parity-check.sh sf-m5`) was not run.

A review-ready version of the same changes, with the measurement
switches, probes and stage profiler removed and the decided values
fixed, is `.claude/worktrees/m5-land` (branch `perf/m5-land`,
uncommitted, 5 files, about +400 lines). It measures the same as the
combined tree (gate identical; plain +9.2%, mtp-k100 +13.8% in a
re-check), passes `make test` with only the expected build warnings,
gives the same text on the image prompt, and served two chat turns with
`--mtp --mtp-exact-sampling` and top-k 100 through `sf-m5-server` on a
development port (the second turn reused the first's prefix). The flush
and the priming are kept off under tensor parallelism, which was not
run.

Flash (`--ssd-streaming`, as sfctl serves it): raw greedy logprobs over
48 steps identical between base and `m5-land`, and the same text with
MTP at top-k 100. Speed unchanged, 14.06 against 14.08 tokens/s: Flash
decode is bound by expert reads from disk, and the flush and the fused
residual read are off under SSD streaming. The wide-residual fast path
of change 10 covers Nano's width (3072) only; Flash is 5632.


## Landed (2026-12-21)

On `main` as commits `1a8b060` (10), `bd4200b` (20), `cfaa8a6` (25),
`b11e177` (27), `3628e07` (35), `8303f67` (40) and `f0611d3` (48). The
measurement worktrees named in these proposals were deleted afterwards;
the probes they held live on only in `m5-probe` and `m5-stage-profile`.
