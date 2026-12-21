# Proposal

## Why

In a MoE layer the shared expert, the routed experts and the up
projection are independent until the final residual write, but the
decode command buffer runs them one after another in a serial encoder.
Running them side by side could hide the small launches' fill and drain.

## What Changes

Probe only, `.claude/worktrees/m5-60`, branch `perf/m5-60`, uncommitted:
`ds4_gpu_m5_concurrent_begin/_barrier/_end`, and with `DS4_M5_CONC=1`
the MoE FFN at T == 1 runs in one concurrent encoder in four steps
separated by barriers (wide read with expert up; shared up with expert
down; squared ReLU with the routed norm; shared down with the up
projection), then the residual write.

## Results (2026-12-21): closed, not taken

Raw logits identical. plain -0.16%, mtp-code +0.05%, mtp-k100 +0.15%,
all CIs across zero. Merging independent launches into one kernel did
pay (`25-parallel-glue-kernels`, the three convolutions, +1.2%); letting
Metal overlap them did not.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None.

## Impact

None: nothing to land.
