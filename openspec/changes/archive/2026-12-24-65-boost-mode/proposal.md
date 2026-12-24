# Proposal

## Why

Nano keeps the GPU busy at 75-90 tokens/s for as long as a session
lasts. On the DeepSeek V4.1 child, `--boost` (fans at maximum through
fanboost, plus a GPU keep-alive under SSD streaming) kept the machine
out of the Heavy thermal state over 30 minutes of typical requests and
made them about 4-5% faster. Nothing in this child does that today.

## What Changes

Parked by the owner on 2026-12-21. When it is picked up:

- **One option, `--boost`, covering everything.** No
  `--boost-on-max-effort`: the owner wants a single switch.
- **Fans**: port the fanboost check at start (refuse with an install
  hint when fanboost is missing or its daemon is down) and the
  once-a-second `fanboost max` while generating, from `sf-ds4-1flash`
  (spec `boost-mode` there).
- **Faster arithmetic allowed under boost.** Outside boost, output stays
  bit-for-bit identical to upstream. Under boost, levers that change
  floating-point rounding are acceptable, starting with
  `10-parallel-wide-residual-read` step 1 (the read and its sum of
  squares split over 12 threadgroups; estimated +2% to +3% on top of
  today, up to +4%). The rounding levers of `50-q8-kernel-geometry` are
  candidates too.
- **GPU keep-alive**: only for Flash under SSD streaming, worth tenths
  of a percent; last, if at all.

## Measurement

- Fans: a 30-minute session of typical requests on Nano, with and
  without boost, reading the thermal state and tokens/s over time. The
  usual A B B A harness does not apply: one run's fans cool the next.
- Rounding levers: speed by A B B A with boost off for both sides; the
  gate changes from bitwise to a drift bound (mean KL and top-1
  agreement over a few thousand tokens against the bitwise build),
  fixed before any number is seen.

## Impact

- Engine options in CLI, server and bench; `sfctl/README.md` already
  documents that `start` checks fanboost when the config asks for boost.
- Code reached only under `--boost` for the rounding levers, so the
  default path keeps its bitwise gate.

## Closed (2026-12-24)

Archived by owner decision, never started. Nothing of it is in the code. To
pick it up, open a new change from this text.
