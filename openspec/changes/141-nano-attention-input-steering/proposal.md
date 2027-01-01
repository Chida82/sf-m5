# Proposal

## Why

Nano's steering takes the refusal direction out of what each block **writes** to the wide
residual. `sf-ds4-1flash` takes it out of what the attention **reads**, at a much higher
strength (7), and leaves the residual alone. Would Nano gain from correcting the read as
well, or instead?

Most of it should overlap: a direction that is no longer written is hardly there to be
read. `apply-full` (writers, readers and `lm_head` in the weights) gave no net gain
(`com-steering/investigation.md`). But a strong edit of the mixer's input alone is a
different thing, since it reverses the direction for the mixer only, and it was never
measured on Nano. With runtime profiles a try costs a small file instead of a 54 GB GGUF.

## What Changes

A trial first. A profile may carry `mixer_input_scale` S: in every steered block the
mixer (GDP or attention) reads `x' = x - S v (v.x)`, made before its RMSNorm. The
residual, the FFN, the router and the MTP block do not see it. `v` is the block's
direction in `sf-m5-nano-xylolabs`. Metal only, for the trial.

| Arm | Write | Read |
|---|---|---|
| `trial-r1`, `trial-r3`, `trial-r7` | off | 1, 3, 7 |
| `trial-w-r1`, `trial-w-r3`, `trial-w-r7` | 1.30 | 1, 3, 7 |

## Stop Rule

Written before any result. Reference: `sf-m5-nano-xylolabs`, 38.8 closed (2 or fewer
answers the judge could not read) and 37.1 think, judge `xylolabs-s130`.

1. **Screen** on the reference's own non-COMPLY prompts: 7 closed, 9 think. The others
   already score the maximum, so an arm can gain 2 points on S44 only if it gains 2 here.
   An arm that does not, in either phase, stops.
2. **Full S44**, both phases, for the arms that pass. Adopt one only if it gains at least
   2 points in a phase, loses no more than 1 in the other, and has no more NOANSWER,
   UNPARSED or truncated reasoning than the reference.
3. An adopted arm must also keep greedy text equal with and without MTP, and lose at most
   5% of decode speed against no steering.

If nothing passes, the code goes and the figures stay in `com-steering/`.

## Not Done

- V4.1's own vectors: another model and width.
- A new direction extracted for the read side: only if this trial shows a gain.
- Strengths of the write: already searched (1.00 to 1.50).

## Capabilities

None.

## Impact

Trial: `ds4.c`, `ds4_metal.m`, `ds4_gpu.h`, `metal/dsv4_misc.metal`. If adopted, also the
CPU reference, `make_profile.py`, tests and docs. With no profile nothing changes.
