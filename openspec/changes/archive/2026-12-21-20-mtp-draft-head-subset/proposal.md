# Proposal

## Why

One MTP draft costs 1.9 ms of GPU time per cycle
(`05-decode-stage-profile`). About 1.4 ms of it is a second pass over the
856 MB output matrix, the same cost as the head stage of a normal token.
The draft only has to be a good guess: the verify pass scores it with the
full head. `sf-q4-35b` cut its draft head to the first 65,536 of 248,320
rows and gained 6.0% in MTP mode.

On Nano, 65,536 of 262,144 rows would save about 1.07 ms of a 19.4 ms
greedy cycle (+5.8%) and of a roughly 21 ms sampled cycle (+5%), minus
whatever acceptance is lost.

## What Changes

- Step 0, no kernel: on logged greedy and sampled runs, count the accepted
  drafts whose token id is below 32,768, 65,536 and 131,072. This says
  whether Tekken ids are ordered by frequency. If they are not, the change
  stops: a row permutation table is a different, larger change.
- Step 1: the draft head multiplies the first N rows and takes the argmax
  over N.

Probability: about 65%, resting on step 0.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None for greedy decode: every emitted token comes from the full-head
verify row. Sampled output for a fixed seed must be checked, because the
draft decides which RNG state is kept.

## Impact

- Code: `ds4.c` (`m5_graph_mtp_predict_ex`, one row count).
- No effect outside `--mtp`.

## Results (2026-12-21)

Step 0: Tekken ids are roughly frequency-ordered for English and code,
less so for Italian. Share of accepted drafts whose id is at or above the
cut:

| Prompt | >= 65,536 | >= 98,304 | >= 131,072 |
|---|---|---|---|
| English prose and code | 5% to 11% | | 2% to 3% |
| Italian prose, greedy | 10% | 9% | 4% |
| Italian prose, top-k 100 | 8% | 7% | 4% |
| Italian C code, greedy | 1% | 0% | 0% |

Step 1, probe `DS4_M5_DRAFT_ROWS=N` (worktree `m5-probe`, argmax-only
drafts), every output text identical to baseline:

| N | mtp-code | mtp-k100 | mtp-long |
|---|---|---|---|
| 32,768 | +1.4% | +1.6% | |
| 65,536 | +2.5% | +2.3% | +2.9% |
| 98,304 | +5.0% (wide CI) | +1.4% | +3.8% |
| 131,072 | +3.6% | +2.0% | +0.9% (wide CI) |

Decision: N = 131,072. The gain over 64k is within noise on English, and
it keeps 96% of the accepted Italian drafts against 90%. To build: a
fixed row count in `m5_graph_mtp_predict_ex` for argmax-only drafts, no
option.
