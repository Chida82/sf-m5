# Proposal

Reopens `102-flash-decode-read-ahead`, closed on 2026-12-24. Needs
`126-flash-keep-memory-locked` first: without it, this change makes Flash slower.

## Why

While Flash writes an answer, the GPU waits for experts to come from the SSD:
about 22 ms of a token of 61 to 65. The reads of a layer start only when its
router has chosen the experts. If the next layer's experts were known earlier,
their reads could run while the GPU works on this one.

`102` tried this and closed it: 3 to 18% slower, and only +2.9% with perfect
knowledge. Three things were wrong with that test:

1. **The limit was wrong.** The perfect replay read `up` and `down` one after the
   other. With both at once, as the engine does today, perfect knowledge gives
   +12 to +16% with 6,400 experts in RAM.
2. **The guess was made too early**, before this layer had added anything to the
   residual.
3. **A stall hid the gain.** Early reads often make macOS unlock the GPU memory and
   lock it again on the first two tokens of an answer, which takes 0.5 to 1
   second. It was not known then, and probably weighed on those figures.

## What Changes

1. **A better guess.** In the batch with the mixer and the shared expert, the next
   layer's router also runs on a copy of the residual that already has both. Only
   the routed experts are missing from it.
2. **Early reads.** When this layer's own reads are finished, the engine starts
   reading up to 8 experts for the next one: those not in RAM whose score passes
   the cut by 0.25 standard deviations.
3. **When the real choice arrives**, a right guess is used as soon as it is read.
   A wrong one becomes the first entry to be replaced. It costs a read, never a
   different result.

It covers passes of one row and of two, so it works with `--mtp` as well.

## How good the guess is

159 tokens each of code and Italian prose, 6,400 experts, about 22 missing per
token:

| Next router applied | Same experts as the real choice | Early reads per token | Right | Missing experts covered |
|---|---:|---:|---:|---:|
| Before the mixer (`102`) | 73-74% | 14-15 | 58-60% | 39-40% |
| After the mixer | 78-79% | 11-12 | 69-75% | 39-41% |
| **After mixer and shared expert** | 81-82% | 12-13 | 73-78% | 43-45% |

The last three columns use the threshold of 0.25.

## Measured on a prototype (M5 Max, 128 GB, 2026-12-27)

About 150 lines in a scratch copy, 6,400 experts, greedy. **Every text is
identical to today's.** Tokens/s:

| | Today | This change | |
|---|---:|---:|---:|
| Server, `--mtp`, short answers | 10.64 | 12.09 | **+14%** |
| Server, plain, short answers | 11.41 | 12.77 | **+12%** |
| CLI, code, 256 tokens | 15.67, 15.93 | 16.67, 16.95 | **+6%** |
| CLI, prose, 256 tokens | 16.91, 16.93 | 17.77, 17.76 | **+5%** |
| CLI, after a prompt of 12,172 tokens | 15.65, 15.74 | 16.04, 16.56 | +4% |

Short answers are 24 answers of 24 tokens at `--ctx 131072`, each after a new
prompt of 243 to 1,617 tokens. They gain more because the prompt has filled the
cache with its own experts, so more are missing. The CLI rows ran in mirrored
order.

With a threshold of 0.1 the plain server gives 12.37, with 0.5 it gives 12.10.
Peak locked memory of the whole Mac: 96 GiB, as planned.

## The stall

Requests with a stall, server, plain:

| | Stalled | Time a token |
|---|---:|---:|
| Today | 2 of 56 | 85-88 ms |
| Early reads alone | 22 of 32 | 97-105 ms |
| Early reads, only the expert pools locked | 5 of 8, five times shorter | 86 ms |
| Early reads, everything locked (`126`) | **0 of 32** | 77-78 ms |

The GPU's own timings show it: the time goes in the driver, not in the kernels,
like the 1.3 s it takes to lock the pools the first time. The guess without the
reads never causes it. Why the reads do is not known.

So this change without `126` makes the service **slower**, and a short CLI test does
not show it: it needs the server, with several requests in a row.

## Traps

- An expert being read early counts as missing until its reads finish, or the
  GPU uses a half-read matrix.
- A slot being filled must never be chosen for another expert, and a guess must
  not push out an expert the next layer already has in RAM.
- Every read must have ended before the pass returns, also after an error.
- New GPU buffers are created with the others at start. Created at the first
  token, they seemed to make the stall more frequent.

## Next to the other changes

- `118` shortens the same reads. The two gains do not add up in full.
- `110`: with this change too, plain is faster than `--mtp` on short answers.

## Result (landed 2026-12-27)

Measured on the landed build against `main` at `db833ca`, server with the options
of the service (`--ctx 131072 --mtp --mtp-exact-sampling`, 6,400 experts), greedy,
A B B A. Every text is identical.

| | `main` | This change | |
|---|---:|---:|---:|
| 8 answers of 24 tokens, each after a new prompt | 12.39, 12.86 | 14.49, 14.54 | **+15%** |
| 256 tokens, code | 15.34, 15.15 | 16.28, 16.89 | **+9%** |
| 256 tokens, English prose | 16.04, 15.79 | 16.75, 17.10 | **+6%** |
| 256 tokens, Italian prose | 16.59, 16.63 | 18.37, 18.48 | **+11%** |

- Gaps over 250 ms between tokens: 0 with this change, 2 to 3 on `main`.
- **Reads grow by about 16%**, 3.7 to 4.3 more experts a token on some 24 to 26: over the
  15% set below. Kept, by the owner's choice: speed is the goal.
- Threshold and limit, on the server with new prompts: 0.15 gives 14.7, 0.25
  gives 14.6 to 14.8, 0.35 gives 12.9 to 13.7; 12 reads a row give 13.8. On two
  other texts from the CLI all are within 1%, except 12 reads, slower. Kept: 0.25 and 8.
- Simpler than the prototype at the same speed: 16 reads at most instead of 48,
  one place where they start, and no new GPU buffer: the guess uses rows of the
  residual and of the router scores that one or two tokens leave free.

## Capabilities

None. Which experts are in RAM changes, not the output.

## Impact

- `ds4.c`: the decode part of the streaming cache and the layer loop.
- Reads from the SSD: about 3 more per token, on some 23.
- Only `--ssd-streaming`. Nano is served without it and does not change.
