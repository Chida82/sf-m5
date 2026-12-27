# Proposal

## Why

In a follow-up turn of a chat, Flash reads the new tokens at 110 to 270 tokens/s,
and the GPU is busy only 36 to 70% of the time. For each layer it waits until
every missing expert has come from the SSD, although many of the experts it needs
are already in RAM.

## What Changes

When a prefill chunk of 64 rows or more misses some experts, the layer computes
its experts in two groups:

1. **Experts already in RAM**: sent to the GPU before the reads start.
2. **Experts read from the SSD**: sent when the reads finish.

The weighted sum of the experts runs after both groups, as today. Each expert is
still multiplied by the same rows in the same order, so the output is identical.

This applies to the trunk layers, without TP. The path that runs two chunks
together for long prompts keeps today's order: there the GPU is already busy
about 90% of the time.

## Measured on a prototype (M5 Max, 128 GB, 2026-12-26)

About 40 lines in a scratch copy. Prefill tokens/s by tokens added:

| | 256 | 512 | 1,024 | 2,048 |
|---|---:|---:|---:|---:|
| Today | 112 | 173 | 203 | 271 |
| **This change** | 119 (+6%) | 196 (+13%) | 237 (+17%) | 310 (+14%) |
| 6,400 experts (`108`) alone | 150 (+34%) | 160 (-8%) | 228 (+12%) | 294 (+8%) |
| Both | 163 (+45%) | 177 (+2%) | 260 (+28%) | 324 (+20%) |

Full logits are identical to today's at 256, 512, 1,024, 2,048 and 4,096 tokens.
"Today" and "Both" are means of two runs, the others are single runs. At 256 the
same build varied by up to 8% between runs, so its +6% proves nothing.

Decode does not change. Nor does Nano, which is served without streaming.

## Traps

- With two chunks together, `m5_ssd_retain_hot` adds the first chunk's counts to
  the second's before the reads. The split needs the counts of its own chunk
  alone; otherwise it computes experts for rows that are not there.
- A slot already assigned but still being filled belongs to the second group.

## Not here

**A larger sample for the read-ahead.** It guesses the next layer's experts from
at most 256 rows of the chunk. One run with every row gave +6% at 512 tokens and
+3% at 1,024, within the noise. Task 3.2 repeats it and keeps it only if it
holds.

## Capabilities

None.

## Impact

- `ds4.c`: the grouped expert path of the layer loop. No new kernel, no option.
- `108-flash-expert-cache-budget` is independent. This change recovers its loss
  at 512 tokens, so the two belong in the same release.
