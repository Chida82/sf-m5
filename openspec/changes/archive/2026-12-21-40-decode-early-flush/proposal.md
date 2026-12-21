

## Results (2026-12-21)

Probe in `.claude/worktrees/m5-40`, branch `perf/m5-40`, uncommitted:
`DS4_M5_FLUSH_FIRST=<layer>` and `DS4_M5_FLUSH_EVERY=<n>` commit the
command buffer inside the decode layer loop (T <= 2, not SSD, not while
profiling). Raw logits identical in every setting.

| Setting | plain | mtp-code | mtp-k100 |
|---|---|---|---|
| after layer 0 only | +0.8% | | |
| every layer | -0.8% | +2.1% | +1.9% |
| every 2 | +1.9% | +2.0% | +2.1% |
| every 4 | +2.2% | +2.5% | +2.3% |
| every 11 | +2.0% | +2.15% | |

Decision: every 4 layers, fixed, no option.
