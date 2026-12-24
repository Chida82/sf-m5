# Proposal

Takes the index-query part of upstream PR #1468 (also in #1438), open on
2026-12-24. The joined value and index-key launch of #1468 is not taken.

## Why

Up to `dsa_top_k` (2048) cached keys the attention reads every key and ignores
the sparse selection. We still normalise and project the index query and its
weights in every attention layer, and throw the result away.

## What Changes

Skip the query norm and its two projections, in the trunk and in the MTP head,
while the batch ends within the first `dsa_top_k` keys. The index key of every
row is still stored: later sparse rows need it.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None.

## Impact

`ds4.c` (layer loop, MTP predictor). No effect past 2048 tokens.

## Results (2026-12-24)

Raw logits identical. On Nano at 1500 tokens: plain +0.8% (five rounds, all
positive, +0.3 to +1.5%), `--mtp` +1.3%. Added to change 94 on Flash with
`--mtp` at 700 tokens: +3.6% for the two, +0.8% for 94 alone.
