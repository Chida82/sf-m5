

## Results (2026-12-21)

Steps 1, 3 and 4 built in `.claude/worktrees/m5-48`, branch
`perf/m5-48`, uncommitted. No new option and no server parameter: the
top-k arrays were already fixed at 1024.

- Step 1: once the top-k list is full, a NEON maximum over 16 logits
  skips the block when it cannot enter the list; a NaN maximum never
  skips, so the per-logit test still sees every non-finite value. The
  finite test is a bit test.
- Step 3: the two-row verify buffer lives on the session (2 MB was
  allocated and freed every MTP cycle).
- Step 4: min-p with top-p 1 collects the survivors (at most 1024) in
  index order behind a raw-logit bound one scaled unit below the
  rejection boundary, so the sum and the walk see the same values in
  the same order. The bound is used only for temperature >= 0.01 and
  |max logit| < 1000, and a list that overflows falls back to the full
  pass.

`tests/test_sampling.c` gained top-k 100, skipped blocks holding inf,
NaN and -inf, min-p overflow (4096 equal logits), temperature 0.005 and
the model card's settings (temperature 2, min-p 0.005). All pass.

| Kind | Steps 1+4 | Steps 1+3+4 |
|---|---|---|
| plain-k100 (top-k 100, temperature 1) | +1.6% | |
| plain-t1 (min-p 0.05, temperature 1) | +1.7% | |
| mtp-t1 | +1.55% | +2.0% |
| mtp-k100 | +5.6% (wide CI) | +2.8% |
| mtp-long-k100 | +2.3% | |

Raw greedy logits identical and every sampled text identical to
baseline for the same seed. Step 2 (large k) not built: k above 400 is
not in use.
