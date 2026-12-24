# Proposal

Takes one of the three parts of upstream PR #1426 (`a5a1491`), open on
2026-12-24.

## Why

Flash decodes at about 14 tokens/s under `--ssd-streaming`, and none of the
Nano work moved that. In every routed layer the GPU stops after the router
while the CPU reads the expert ids and prepares the slots. The mixer and the
shared expert do not need those ids, yet they are encoded only afterwards.

Measured upstream with Nano streamed on an M4 Pro: 35.6 to 41.8 tokens/s from
this part alone. Flash on an M5 Max was never measured. If its time goes
mostly to reading missing experts, the gain will be smaller.

## What Changes

0. **Probe**: how much of a Flash token is spent waiting for the router, and
   how much reading experts.
1. The router batch is committed with a mark; mixer and shared expert are
   committed right after it; the CPU waits only for the marked batch. This
   adds `ds4_gpu_flush_commands_mark` and `ds4_gpu_wait_mark`. The prefill
   read-ahead keeps the synchronous wait.

Not taken: the concurrent encoder sections (`60-moe-ffn-concurrent-encoder`
measured 0% for the MoE part on resident Nano) and the snapshot size fix
(already here, `e355731`).

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None.

## Impact

- `ds4.c` (layer loop), `ds4_gpu.h`, `ds4_metal.m`. Only `--ssd-streaming`;
  resident Nano does not enter this path.
- Conflicts with this child's fused convolutions and residual reads in the
  same loop.

## Results (2026-12-24)

Probe: about 24 of the 69 ms of a plain decode token were spent waiting for the
router, and 28 ms preparing slots and reading experts.

Flash decode, tokens/s, one build with the overlap off and on, A B B A:

| | Off | On | Change |
|---|---|---|---|
| plain, 8 runs | 13.15 | 13.76 | **+4.7%** |
| `--mtp`, 12 runs | 13.43 | 13.57 | +1.0% |

All 28 outputs of 256 tokens, counting an earlier 8-run `--mtp` round (+1.5%),
are identical within their mode.

**The `--mtp` row misses the +2% rule of task 3.1.** The gain is small but the
runs barely overlap. `sfctl` serves Flash with `--mtp`, so that is the figure
that counts there. **Kept by owner decision, 2026-12-24**: small gain, same output.

Full logits of every step are byte-identical to `e23f967` over 96 tokens after
a 1,500-token prompt, plain and `--mtp`, on the first run of a process and on
a second run with its expert cache warm.

A router batch made to fail (a GPU wait on an event nobody signals, Nano under
`--ssd-streaming`) is reported: Metal's timeout is printed, the decode returns
an error at that position and the CLI exits with 1, plain and `--mtp`.
