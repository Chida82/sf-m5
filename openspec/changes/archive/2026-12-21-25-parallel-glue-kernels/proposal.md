# Proposal

## Why

After the wide-residual read (`10-parallel-wide-residual-read`), the
other stages that read few or no weights still cost about 2 ms per token,
14% (`05-decode-stage-profile`): GDP convolutions, scan and gated RMS
606 us (18.9 us per GDP layer, five launches); router 727 us for a 6 MB
F32 gate and a top-k over 512 (26 us per layer); MoE norm, up projection
and write 418 us; attention index 215 us; argmax 94 us.

`sf-ds4-1flash` change 70 fused such launches one by one, +0.4% to +1.3%
each, +5.7% together.

## What Changes

- Step 0: profile masks fine enough to time each kernel alone, with its
  threadgroup count.
- Then one step per kernel, largest first: spread a one-threadgroup
  kernel over more threadgroups, or merge it into its neighbour. A step
  is kept only if raw logits are bit-identical and the A/B gain is real.

Expected +2% to +4% in total, probability about 50%. The first attempt
of this kind (fewer barriers in `kernel_m5_wr_read_rms`) gained nothing
and broke bit identity, so each step starts with a timing-only probe.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None.

## Impact

- Code: `metal/mistral5.metal`, the matching host functions in
  `ds4_metal.m`.

## Results (2026-12-21)

Step 0 done: finer profile marks (`r_gemv`, `conv3`, `scan`, `p_norm`,
`p_up`, `sh_norm`, `sh_up`, `sh_sqrelu`). A dispatch probe
(`DS4_M5_EXTRA_DISPATCH`, 10 tiny dependent launches per layer) cost
3.5%, about 1.1 us per launch boundary.

Kept: the three GDP convolutions (q, k, v) of a layer in one launch at
T <= 2, `kernel_m5_conv1d_silu3`, the same per-channel body as the
single kernel. Raw logits identical; plain +1.34%, mtp-code +1.17%,
mtp-k100 +1.12%, all CIs above +1%. Worktree `.claude/worktrees/m5-25`,
branch `perf/m5-25`, uncommitted (it also carries the probes, which
would not land).

Dropped: fixed-size RMSNorm specialisations for D 768 and 3072 (not
bit-identical, +1.2% only), and a concurrent-encoder FFN (see
`60-moe-ffn-concurrent-encoder`, 0%).

Next candidates by the same pattern (independent launches merged, same
per-element body): the two wide-residual reads at the start of a MoE
layer, built as `27-fused-residual-reads` (+1.0% to +1.4%); squared ReLU
folded into the next projection's input, not built: Nano's clamp scale
is 16, so each element costs a `tanh`, and the down projection would
recompute it in every one of its 1536 threadgroups.
