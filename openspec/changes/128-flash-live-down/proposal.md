# Proposal

## Why

One Flash expert in four has at least 25% of its `down` columns filled with
zeros. `118` stopped reading, keeping and computing the `up` rows that feed those
columns, but `down` itself is still whole: the zeros are read from the SSD, kept
in RAM and multiplied. `118` left this out because unpacking the columns was
expected to cost the GPU more than it saves.

## Measured before building (2026-12-27)

- **The GPU.** A test program with 120 real experts of layers 11, 14 and 30, and
  37 launches as in one token. Bits are the same.

  | Of the 10 experts of a layer | One token | Two tokens (`--mtp`) |
  |---|---:|---:|
  | 3 with many zeros | -2% | -9% |
  | all 10 | -32% | -30% |

  This holds only if `up` leaves its products packed. With the products in their
  usual places the same kernel saves 11% instead of 32%, and with 3 experts of 10
  it loses 6% on one token.
- **More experts in RAM.** About 7% more of them, by enlarging the cache of
  today's build: +4% on code, +6% on Italian.
- **Reads.** 28 to 30% of the experts read during an answer have many zeros. With
  `down` packed, 8% fewer bytes are read.

## What Changes

- The live-expert file also holds the packed `down` of its 4,697 experts: for
  every four rows, the scales of each block and one 16-bit word per live column.
  It goes from 11.5 to 23.9 GB. The file of `118` has another name and is not
  used any more.
- One pool of pages holds both matrices, so what one saves the other can use. A
  page is an eighth of a matrix.
- The kernels of an answer and of a prompt read the packed form. The terms that
  are not zero are added in the same order, so the output keeps its bits.
- `up` writes its products one after the other, in the order `down` reads them.
  The list of row numbers no longer goes to the GPU.

## Tried and dropped

- **Products of `up` in their usual places**: see above.
- **Skipping blocks of eight zero columns in the prompt kernel**: 342, 341 and 341
  tokens/s with it, 347, 343 and 343 without.

## Not here

**One GGUF without the zeros**, instead of the GGUF plus a file: about 212 GB
against 267. It is not faster, because the same bytes are read. The owner is
interested (a repository on Hugging Face, as for Qwen4), but it needs 212 GB of
free space to be written, and upstream could not read it.

## Capabilities

None. The output must stay byte-identical.

## Impact

- `ds4.c`: the live-expert file, the paged cache and its reads.
- `ds4_metal.m`, `ds4_gpu.h`, `metal/mistral5.metal`: the paged kernels.
- `README.md`, `docs/SSD_STREAMING.md`, `sfctl/sf-m5.conf`.
- Nano does not change. Without the file nothing changes.
