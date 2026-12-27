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

## Measured (M5 Max, 2026-12-27)

| Image | Before | This change |
|---|---:|---:|
| Flash, 800x600 | 3.7-4.1 s | 1.3 s |
| Flash, 1600x1000 | 25.7 s | 7.3 s |
| Flash, 2000x1500 | 36.7 s | 10.5 s |
| Nano, 800x600 | 2.9 s | 1.1 s |
| Nano, 1600x1000 | 23.6 s | 6.9 s |

Small images gain too: 448x896 goes from 2.9 to 1.0 s. **The embeddings are
identical to those of `main`, bit for bit** (compared by hash), on every image and
on both models, so the rule that output does not change holds, with no new
exception.

## Found on the way

**An image sent while another chat was answering made one of the two fail**, on
`main` too: `Mistral 5 GPU decode failed`, or an error 400 for the image. The
image is encoded by the client's thread under `inference_mu`, but the decode with
MTP did not take that lock. It does now, in its own commit. The chat waits while
the image is read, then goes on with the same text. Upstream `859d538` has the
same code (read, not run).

**`--batched-session 2` fails with any two chats** (`metal batched decode
failed`), here and on upstream `859d538`. The service does not use it. Not
touched.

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
