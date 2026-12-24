# Proposal

Takes part of upstream PRs #1488 (`aaa8120`) and #1435, both open on
2026-12-24.

## Why

The routed experts are about half of Nano's prefill (`70-prefill-router-rows`).
`75-prefill-expert-wide-tiles` closed that front, concluding that the FP32
`simdgroup_float8x8` products are the bound. #1488 contradicts it: it builds
the 8x8 operands directly in SIMD-group registers, with no threadgroup memory
and no barriers, and stays byte-identical. `75` never tried that; it only
changed the tile width around the same staging.

Measured by a third party on an M5 Max 128 GB with resident Nano
Q8_0/MXFP4, prefill of 15,360 tokens: **+20.2%** from the expert kernel alone,
logits byte-identical.

## What Changes

1. **`kernel_m5_expert_mm_reg`** (#1488), MXFP4 only: 32 rows by 16 routes per
   SIMD group, for the up and down products, resident Nano.
2. **`kernel_m5_attn_quad`** (#1435): prefill attention reads each K/V row once
   for four query heads instead of two. Attention is about 5% of a block at
   short context and grows with it.
3. **Flash under `--ssd-streaming`**: upstream leaves the expert kernel off on
   M5 Max because nobody timed it. Measure it here, then decide.

Not taken:
- **Both router kernels** (`..._f32_4_tok`, `..._tok_r4`): this child has its
  own, which also covers Flash's width. A plain merge is textually clean but
  would put upstream's in front of ours.
- **`kernel_m5_expert_mm64`**: `75` measured 64-route tiles slower here
  (12.8 against 12.3 ms).
- The Q2_K instance (no such GGUF is served) and the `DS4_M5_*` switches, once
  the measurement is over.

Expected: +15% to +20% prefill on Nano over today's `main`.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None.

## Impact

- `metal/mistral5.metal`, `ds4_metal.m` (`ds4_gpu_m5_expert_mm_tensor`,
  `ds4_gpu_m5_attn_nope_mqa_tensor`), `tests/test_mxfp4_metal.c`.
- If upstream merges #1488 later, the kernels left out become a permanent
  `sf-ablate` site.
- #1465 is a rival with +29% over ds4 on the same machine and model, but it is
  far larger and conflicts here. Reconsider it only if this one fails.

## Results (2026-12-24)

Prefill tokens/s on this M5 Max, one build with the kernels switched off (A)
and on (B), order A B B A:

| Tokens added, to context | Off | On | Change |
|---|---|---|---|
| Nano, expert kernel, 2048 | 1333.6 | 1600.4 | +20.0% |
| Nano, expert kernel, 8192 | 1147.7 | 1310.0 | +14.1% |
| Nano, expert kernel, 32768 | 1060.8 | 1227.0 | +15.7% |
| Nano, quad attention on top, 8192 (8 runs) | 1408.3 | 1464.4 | +4.0% |
| Nano, quad attention on top, 32768 (8 runs) | 1242.0 | 1311.0 | +5.6% |
| Flash streamed, both, 2048 | 158.6 | 169.9 | +7.1% |
| Flash streamed, both, 8192 | 231.9 | 282.6 | +21.9% |

The Flash rows are one A B B A, and the first is within reach of SSD noise
(152.8 to 171.1); the second is not (230.3, 233.5 against 286.3, 278.9). Both
kernels are therefore on for Flash too, which upstream leaves off.

Frontier logits are byte-identical to `main`: Nano on prose at 2000 to 14000
in steps of 3000, on code at 2048, 7168 and 12288, on prose at 32768; Flash at
2048 and 7000. So are the 48-step logprobs and the greedy and fixed-seed
texts, plain and `--mtp`.

`75-prefill-expert-wide-tiles` concluded that the FP32 products were the
bound. They were not: staging the operands through threadgroup memory was.
