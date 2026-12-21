# Proposal

## Why

Every MoE layer with a mixer starts with two wide-residual reads of the
same R: the shortcut MoE read (`moe_sc_read`, `moe_sc_norm`) and the
mixer read (`attn_read`, `attn_norm`). At T <= 2 each is one 256-thread
threadgroup per token, latency-bound, and the second waits for the
router and the latent projection only because it is encoded after them.
Merging independent launches paid for the GDP convolutions
(`25-parallel-glue-kernels`, +1.2%).

## What Changes

- The body of `kernel_m5_wr_read_rms` becomes an inline function with
  the threadgroup scratch passed in; the kernel calls it unchanged.
- `kernel_m5_wr_read_rms2` runs it twice in one launch, grid row y
  picking the pair of weights and the output.
- `m5_graph_forward_tokens_ex` uses it at the start of a MoE layer with
  a mixer when nothing between the two reads writes `normed`: T <= 2,
  no next-layer router prediction, no calibration dump, not SSD
  streaming, not profiling. The mixer then skips its read.

Built on top of `10-parallel-wide-residual-read` in
`.claude/worktrees/m5-10`, branch `perf/m5-10`, uncommitted
(`DS4_M5_WR2=0` turns it off for the measurement).

## Results (2026-12-21)

Raw greedy logits identical to the unmodified base and to the same build
with the fusion off; output texts identical.

| Kind | Gain over change 10 alone |
|---|---|
| plain | +1.36% |
| mtp-code | +1.15% |
| mtp-k100 | +1.01% |

Tried and dropped the same night: the mixer's residual write and the
FFN's read in one single-threadgroup launch (`kernel_m5_wr_write_read_rms`,
in the combined tree, now removed). Bit-identical but slower: plain
-1.2%, mtp-code -0.8%, mtp-k100 -0.8%. The write spreads over 12
threadgroups on its own; on one it costs more than the launch it saves.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None.

## Impact

- Code: `metal/mistral5.metal`, `ds4_metal.m`, `ds4_gpu.h`, `ds4.c`
  (`m5_graph_forward_tokens_ex`). The kernel and the forward are
  upstream code: a sync site.
