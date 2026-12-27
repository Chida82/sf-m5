# Proposal

Takes upstream PR #1464 (`ee69bb4`, open on 2026-12-26) and adds a faster CPU
step.

## Why

An image makes the user wait before the model reads a single token: 25 seconds
for 1600x1000 on an M5 Max, 38 for 2000x1500. Nano and Flash use the same
encoder; `82` measured 26.4 s on Nano.

Where the 25.2 s go, for the 7,480 patches of a 1600x1000 image:

| Stage | s |
|---|---:|
| Attention, GPU | 17.2 |
| Projector, CPU | 3.8 |
| Matrix products, GPU | 1.7 |
| Merging of the patches, CPU | 1.5 |
| Everything else | 1.0 |

- **Attention.** `kernel_m5_vis_attend` handles one patch and one head at a time,
  and reads every key and value from memory again for each of them.
- **Merging and projector.** They run through `qwen4_ref_matvec`, the reference
  code. It unpacks the BF16 matrix again for every token, on 8 of the 18 cores.

## What Changes

1. **Attention from #1464.** Four neighbouring patches share each key and value.
   From 2,048 patches on an M5 Max, 16 share a threadgroup. Each patch keeps its
   own sums, in the same order.
2. **CPU matrix products.** `m5_vis_mm_mt` unpacks the matrix once, then works on
   blocks of eight tokens on every core. The dot product stays the same function.

## Measured (scratch copy, Flash, 2026-12-26)

| Image | Today | This change |
|---|---:|---:|
| 800x600 | 4.2 s | 1.9 s |
| 1600x1000 | 25.2 s | 7.5 s |

For 1600x1000, attention goes from 17.2 to 4.0 s, merging and projector from 5.3
to 0.9. **The embeddings are identical to today's, bit for bit** (compared by
hash) on both images, so the rule that output does not change holds, with no new
exception. Nano was not run.

## Not here

- **Upstream #1430** moves merging and projector to the GPU. It would save less
  than one more second and changes the embeddings (relative difference up to
  4e-4).
- **The tiled kernel of `sf-ds4-1flash`** (`950`) would shorten attention further
  but changes the last bits. It would need a new decision from the owner.
- **Our own attempts at the kernel**: grouping 32 patches over a copy of the keys
  ordered by head took 8.4 s, and working on four keys at a time was slower still
  and changed the bits.

## Capabilities

None.

## Impact

- `metal/mistral5.metal`, `ds4_metal.m` and `ds4.c` (`m5_vis_mm_mt`).
- Memory: up to 121 MiB on Flash for the unpacked matrix, freed at the end of
  each step.
- If upstream merges #1464, the next sync brings the same kernel.
- Text-only prompts never reach this code.
