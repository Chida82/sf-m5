

## Results (2026-12-21): closed, not worth building

Step 0 done with a probe (`DS4_M5_DRAFT_CONF`, worktree `m5-probe`): the
draft's top probability at the session temperature, logged next to
accepted or rejected, 512 tokens each, on English prose, Italian prose
and C code, at greedy, temperature 0.7 and top-k 100 at 1.0. About 320
cycles per run.

Acceptance by draft top probability, all nine runs pooled:

| top probability | share of cycles | acceptance |
|---|---|---|
| < 0.2 | 0% to 5% | 0% to 22% |
| 0.2 to 0.4 | 5% to 22% | 4% to 31% |
| 0.4 to 0.6 | 15% to 25% | 22% to 49% |
| 0.6 to 0.8 | 15% to 21% | 33% to 67% |
| 0.8 to 0.95 | 14% to 20% | 43% to 77% |
| >= 0.95 | 23% to 46% | 78% to 96% |

(Ranges are across the nine runs; acceptance only where a bucket has at
least five cycles.)

The probability is a good predictor, but the policy has little to act
on. The draft must run to know its confidence, so a skip saves only the
second verify row: 16.3 against 13.7 ms, break-even acceptance about
19%. Only the lowest bucket is clearly below it, 0% to 5% of cycles: under 0.3%
of speed, before paying a GPU reduction for the probability (the argmax
path does not read logits back). The high bucket points the other way:
see `47-mtp-chained-second-draft`.
