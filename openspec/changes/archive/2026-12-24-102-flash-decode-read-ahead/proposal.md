# Proposal

## Why

Flash spends about 30 ms of a 69 ms token reading missing experts (source code,
cold cache). Prefill already predicts the next routed layer's experts by
applying its router to the current residual, and reads them early. Decode does
not.

## What Changes

0. **Probe**: how often the prediction is right, and what perfect prediction
   would give.
1. Run the next router in the same command batch as the current one, and read
   its missing experts while the GPU works on the current layer. A wrong guess
   costs a read, never a different result.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None.

## Impact

None: closed after the probe.

## Results (2026-12-24): closed, not taken

Built behind a switch and measured on Flash, 62 GiB of experts, source code, 96
decoded tokens. Expert cache and file cache were emptied before every run, each
setting ran twice in mirrored order. All logits identical.

| Read early | Reads a token | Useful | Speed |
|---|---|---|---|
| every predicted expert | 46.1 | 11.1 | -18.3% |
| the 5 most likely per layer | 13.8 | 5.9 | -6.0% |
| the 3 most likely per layer | 6.0 | 3.2 | -3.1% |
| only the predictions that are right (replayed) | 11.1 | 11.1 | 0.0% |
| the real experts of the next layer (replayed) | 21.1 | 21.1 | +2.9% |

The last two rows use the routes recorded in the first run, so they bound what
any better filter or predictor could reach one layer ahead. Reading an expert
takes longer than one layer, and today's reads already overlap the mixer and the
shared expert of their own layer: starting one layer earlier mostly moves the
wait. Two layers ahead the prediction covers only 42 to 53% of the misses.

**Superseded on 2026-12-27** by `120-flash-decode-read-ahead-predictor`. The
replay of the last row read `up` and `down` one after the other; with both at once
it gives +12 to +16%. A stall that nobody had noticed, described in
`126-flash-keep-memory-locked`, probably slowed the other rows too.
