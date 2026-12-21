

## Results (2026-12-21): closed, not taken

Built in `.claude/worktrees/m5-30` (`kernel_m5_q8_multi`, up to six Q8_0
projections in one launch, each through the standalone row kernel).
Raw logits identical; plain +0.37%, MTP 0%. The stage went from 4078 to
4030 us. Per pair the profile shows q+k at 520 GB/s, v+decay 453,
beta+gate 367: the small outputs (24, 72, 1536 rows) are what runs slow,
and they stay small inside a merged launch. What is left there is
geometry, `50-q8-kernel-geometry`.
