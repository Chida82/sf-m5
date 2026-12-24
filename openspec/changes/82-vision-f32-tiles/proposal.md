# Proposal

Ports upstream PR #1440 (`fa09c82`), open on 2026-12-24.

## Why

Some screenshots make the model answer `<unk>` until `max_tokens`, and the
session stays poisoned. The last SwiGLU of the image encoder peaks near
66,000 on ordinary screenshots, while `kernel_glm53_mul_mm_bf16_f32` holds
activations in `half`, which stops at 65,504. The row becomes NaN. Reported
on two M5 Max machines with Nano. This child instantiates the same kernel
with `half` tiles.

## What Changes

The kernel is instantiated with F32 tiles, and its dispatch reserves 12,288
bytes of threadgroup memory instead of 8,192 or 6,144.

## Decision

Accepted by the owner on 2026-12-24: the bit-for-bit rule now has this one
exception, for image input only.

**Image embeddings change in their last bits for every image, not only the
broken ones**, so answers to image prompts may differ from ds4 at the
merge-base. Text-only prompts do not touch this kernel. This is an exception
to the bit-for-bit rule, for a correctness fix. If accepted, README "Speed
without changing the output" must say so. Alternative: use the F32 tiles only
for `ffn_down`, the one projection that overflows. The change is smaller, but
image output still differs.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None.

## Impact

- `metal/glm53_bf16.metal` and one line in `ds4_metal.m`. Reached from
  `m5_vis_gpu` and from the shared `glm53_graph_matmul_rows`.
- Upstream's test is in `tests/test_glm53_kda.c`, which this child deleted:
  the overflow check moves to a Mistral or `--metal-kernels` test.
- Image encoding may get slower: not measured upstream.

## Results (2026-12-24)

Reproduced on this machine with upstream's `glm53/screenshot.png`, resized.
Peak of the last SwiGLU: 59,072 at the original 1400x900, 65,190 at 1280x800,
65,465 at 1000x640 and **71,643 at 1220x780**, over the limit.

- At 1220x780 `main` refuses the image: "Mistral 5 vision encoder produced a
  non-finite value". This child does not reach the `<unk>` answers of the
  upstream report, because that check stops them first. With this change the
  model describes the screenshot.
- `test_metal_bf16_matmul_wide_activations` (in `ds4_test --metal-kernels`):
  141 of 2,880 values wrong before, none after.
- Text-only output is byte-identical to `main` on the whole gate.
- Of four synthetic screenshots, the visible start of the answer changed on
  one. This is the accepted exception.
- Cost: none measurable. A one-token request with a 1600x1000 image takes
  26.4 s in both builds (A B B A twice, runs spread over 1 s).
