

## Results (2026-12-21): step 0

Probe `DS4_M5_CHAIN=1` in `.claude/worktrees/m5-probe`: on cycles whose
draft has top probability >= 0.95, the predictor runs again with its own
final normed row (`mtp_xn`) as the hidden input and the first draft as
the token; its cache slot is rolled back. The logged second draft is
compared with the token the model actually emits two positions later.
Output texts are unchanged by the probe.

| Run (512 tokens) | High-confidence cycles | Second draft right |
|---|---|---|
| C code, greedy | 24% | 68% |
| C code, top-k 100 | 23% | 46% |
| English prose, greedy | 25% | 54% |
| English prose, top-k 100 | 23% | 56% |
| Italian prose, greedy | 26% | 51% |
| Italian prose, top-k 100 | 31% | 54% |

Step 0's bar (right at least half the time) is met in five runs of six.
Estimate for step 1, with the combined build's costs (about 17 ms a
cycle at top-k 100, about 2.6 ms per extra verify row, about 1 ms per
draft): a high-confidence cycle goes from about 1.94 to about 2.49
tokens for about 3.6 ms more, +6% on a quarter of the cycles, so about
+1.5% overall, before the cost of a GPU top-probability reduction on
every cycle. Probability of a net gain above +1%: about 35%. The verify
path for three rows (GDP snapshots after the second row, two predictor
cache entries to commit or roll back) is the largest code change of
this set; it should wait until the kept changes have landed.

## Closed (2026-12-24)

Archived by owner decision after step 0. Step 1 was not built: the estimate
above stands (about +1.5% overall, 35% odds of a net gain above +1%).
