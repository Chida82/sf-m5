# Proposal

## Result (2026-12-27, built)

Steps 2 and 3 were built together, with the file as the only switch: without it
the cache works as before. Step 1 comes with them. Flash, 70 GB of experts,
greedy, off / on / on / off, same texts:

| | Off | On | |
|---|---:|---:|---:|
| Experts in RAM | 6,425 | 6,881 | +7% |
| Code, `--mtp`, 700 tokens | 18.66 | 20.56 | +10% |
| Italian, `--mtp`, 700 tokens | 19.34 | 21.09 | +9% |
| Code, 400 tokens | 16.90 | 18.11 | +7% |
| Follow-up turn of 256 tokens | 78 | 91 | +17% |
| of 512 | 109 | 124 | +13% |
| of 1,024 | 186 | 211 | +14% |
| of 2,048 | 287 | 321 | +12% |
| Prompt of 10,000 tokens, seconds | 34.8 | 33.0 | -5% |

Full logits are identical after 3,001 tokens read in one go or stopped at 64, 65,
321, 833 and 1,857; after 10,000; after each turn above; and after each `--mtp`
cycle with caches of 1,900, 2,100 and 3,000 experts.

Before building, the gain of a larger cache was measured instead of simulated:
6,930 plain experts gave +6% over 6,425, twice the estimate below.

Different from the plan: pages of 1,024 rows, not 512, because 1,024 rows are a
whole number of 16 KiB blocks; the file is written by the engine
(`--write-live-experts`), which already knows the GGUF, not by a separate tool;
it is 11.5 GB because the MTP layer is counted too.

## Why

An expert has two matrices, `up` and then `down`. In Flash, 16.8% of the columns
of `down` hold only zeros, so the matching rows of `up` cannot affect the result.
Today those rows are read from the SSD, kept in RAM, computed, and then
multiplied by zero.

Upstream PR #1454 skips only the computation, and only when the model fits in
RAM: +1.0% to +1.4%. Here Flash is streamed, and the reads are what an answer
waits for most: 20 of the 61 ms of a token.

`100-sparse-expert-rows` closed this idea for Nano, which has 2.09% of such
columns. This change is for Flash only.

## Where the zeros are

Counted over all 18,432 experts: 94% of the zero columns are in 12 of the 36
expert layers (5-7, 9-11, 13-15 and 17-19). One expert in four has at least 25%
zero columns, and 58% on average.

## What Changes

Three steps. Each is measured before the next one starts, and each is useful
alone.

1. **Do not compute the dead rows.** The PR's kernel, brought to the streaming
   path. The list of live rows is made when an expert is first read, which costs
   0.1 ms of CPU.
2. **Do not keep them in RAM.** Experts with at least 25% dead rows occupy only
   the space of their live ones. The same 70 GB hold about 6,930 experts instead
   of 6,400.
3. **Do not read them.** An extra file of 11.4 GB holds the live `up` rows of
   those experts, packed one after the other. See below.

## The extra file

**Why the GGUF is not enough.** An SSD reads whole 16 KiB pages, about 20 rows of
`up`. In a sample of 294 of these experts, 58% of the rows are dead but only 0.1%
of the pages are: the live rows of one expert sit in about 1,500 pieces of two
rows each. To skip the dead ones they must be stored together somewhere else.

**What it is.** A copy of rows that are already in the GGUF, bit for bit, plus the
list of which rows they are. It is not a model and cannot run alone: `down` and
all the other experts are still read from the GGUF.

**How it is used.** A tool writes it once, in `~/.sf/m5/models`, where the steered
Nano already lives, and never touches the GGUF. The engine looks for it at start:
if it is there and belongs to that GGUF, those experts are read from it; if not,
everything is read as today. Deleting it is always safe. A new GGUF needs a new
file.

The owner approved creating it on 2026-12-26, as part of this change.

## What it should give

SSD time per token, from replaying the missing experts of two recorded answers
(120 tokens each, 70 GB of cache) with real reads:

| | Code | Prose |
|---|---:|---:|
| Today | 20.1 ms | 20.6 ms |
| **Steps 2 and 3** | 16.9 ms (-16%) | 17.4 ms (-15%) |
| The same with the `down` columns too | 13.9 ms (-31%) | 14.1 ms (-32%) |

Step 1 should save another 0.7 ms on the GPU. Together, a token goes from 61 to
about 57 ms, **about +7%**: roughly 1% from step 1 and 3% from each of the
others. This is an estimate. Nothing has been built.

For follow-up turns, the file alone cuts the read time by 6 to 10% (measured).
With the larger cache a simulation gives 21% fewer bytes, but it replaces experts
with a simpler rule than the engine's, so the real figure is open.

## Costs and risks

- 11.4 GB more on disk, beside a GGUF of 243 GB, and a tool to run once.
- Cache entries no longer have one size, so both the decode and the prefill
  expert kernels must learn to read them. It is the largest change to the
  streaming cache so far, and a mistake there gives wrong text, not an error.
- The streaming cache is upstream code, so every sync gets harder.

## Order

After `108`, `110` and `112`, which gain more for less work. Then step 1 and
step 2; the file is made only if they keep what they promise.

## Not here

**The zero columns of `down`.** They would double the gain, but the weights would
have to be unpacked again: on the GPU, where upstream's author found it slower on
most layers, or on the CPU during the read. To be reconsidered only if step 3
pays.

## Capabilities

None. The output must stay byte-identical.

## Impact

- `ds4.c`: the expert cache and its reads. `metal/mistral5.metal`,
  `ds4_metal.m`: the expert kernels.
- Step 3 adds a tool, a file in `~/.sf/m5/models` and a line in the README.
- Nano does not change.
