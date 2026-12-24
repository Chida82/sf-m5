# Proposal

Ports upstream PR #1457 (`64154f0`), open on 2026-12-24, opt-in there.

## Why

Flash prefills at 170 to 270 tokens/s under `--ssd-streaming`, bound by expert
reads. Each chunk walks all the layers, so by the time the next chunk reaches
a layer the cache has evicted the experts it needs, and they are read again.
Upstream counted 320 GiB requested against 172 GiB distinct for 8,192 tokens
with 512 slots.

## What Changes

Two consecutive chunks run at each layer before moving to the next. Chunk
shapes and token positions stay the same, so the logits do.

Measured upstream on an M5 Ultra with a **warm file cache**: +8.2% with 512
slots, +5.7% with 4,096. `sfctl` runs Flash with 5,698 slots on 128 GB, where
the file cache cannot hold the model: fewer evictions to save, but each read
costs more. The sign of the result is not obvious, so a probe comes first.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None.

## Impact

- `ds4.c`: the layer loop, the prefill loop of `ds4_session_sync_internal`,
  the retention policy of the expert cache, the memory estimate. This is the
  most invasive change of the set.
- **Conflict with this child**: the MTP predictor cache is filled after every
  prefill chunk from that chunk's residual (`35-mtp-prefill-priming`). A pair
  has two residuals, and both must be primed, in order.
- About one more residual buffer per chunk while a paired sync runs.
- Cancellation and progress become two chunks coarse.
- Do it after `90-flash-router-overlap`, which touches the same loop.

## Results (2026-12-24)

Probe, 8,192 tokens, 5,790 slots: 18,734 experts read for 13,035 distinct
ones, so 30% of the reads were repeats, against a 15% stop rule. With pairs,
a run of 8,192 plus 13,000 tokens reads 30,212 experts, not 41,506.

Flash prefill, tokens/s, one build with pairs off and on, A B B A:

| Tokens added | Off | On | Change |
|---|---|---|---|
| 8192 | 280.8 | 307.9 | **+9.7%** |
| 16384 | 302.7 | 324.3 | **+7.1%** |

- Logits are byte-identical at 8,192 and at 21,192 tokens, where the last sync
  ends with a short chunk, and against `main` at 9,500.
- Both residuals prime the MTP cache: 96 tokens with `--mtp` after a prompt of
  about 9,000 are identical. Draft acceptance is
  the same before and after: 50 of 78 cycles after a 9,938-token prompt.
- A request cancelled inside a prefill resumed from token 8,192 and gave the
  same answer as a fresh server.
- Prompts that add fewer than 8,192 tokens run as before. The second residual
  adds 0.26 GiB to the plan; the cache keeps its 5,698 slots.
