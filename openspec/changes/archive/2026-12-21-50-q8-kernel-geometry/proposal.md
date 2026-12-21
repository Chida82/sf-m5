

## Results (2026-12-21)

Step 1, the bit-identical part: more output rows per threadgroup, with
every row keeping the NSG=4 K walk and reduction (upstream's
`kernel_mul_mv_q8_0_f32_nr4` and `_rows8`, which instantiate the same
implementation). Probe `DS4_M5_Q8_NR=4|8` in
`.claude/worktrees/m5-50`, branch `perf/m5-50`, uncommitted, applied to
every single-matrix Q8_0 projection with NSG 4 (not the vocabulary head,
not the paired mixer launches).

| Rows per threadgroup | Raw logits | plain | mtp-k100 |
|---|---|---|---|
| 4 | identical | -0.5% | 0% |
| 8 | identical | -1.9% | -0.2% |

Closed for row tiling. The other levers (simdgroups per row, quants per
thread, the width of the quant loads) all change the addition order,
so they change rounding: per this proposal they need the owner's
approval first, and none was built.

## Owner decision (2026-12-21)

No change that alters bit-for-bit output is taken for now: the levers
here that change rounding stay unbuilt. Only the bitwise part lands.
