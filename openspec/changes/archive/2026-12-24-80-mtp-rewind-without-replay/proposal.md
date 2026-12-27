# Proposal

Ports upstream PRs #1432 (`42466df`) and #1497 (`1b99da6`), both open on
2026-12-24.

## Why

With `--mtp`, a turn can end inside an accepted two-token pair: the draft is
a stop token, or a tool or thinking boundary keeps only the first token. The
server then asks for a rewind of one token. `ds4_session_rewind` cannot step
a Mistral 5 session back, so it marks the checkpoint invalid and
`server_generation_rewind` evaluates the whole retained prompt again.

Reported cost: on an M5 Max with Nano, a short answer after a 5.7k-token
prompt took 13.4 s instead of 7.7 s (#1432); on an M4 Max, about a third of
the tool-call replies stalled, about 2 minutes at 66k tokens. The same code
is in this child, and `sfctl` serves every variant with `--mtp`.

## What Changes

- **#1432**: `ds4_session_m5_spec_cycle` takes the single-token step when the
  draft is a stop token. The caller samples the stop token itself.
- **#1497**: after an accepted pair the verifier's snapshot of the first token
  is still there. A one-token rewind swaps it back, reads the first logit row
  and restores the predictor cursor. A new forward, a reset or a payload load
  invalidates the pair. Any other rewind distance keeps today's path.

#1432 merges cleanly. #1497 conflicts in `ds4.c`: this child compiles the
Mistral GPU code under `#ifndef DS4_NO_GPU`, not `DS4_HAS_MISTRAL5_GPU`, and
does not carry the DeepSeek V4.1 branch next to it.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None.

## Impact

- `ds4.c` (speculative cycle, snapshot restore, rewind, payload load, reset)
  and one model-backed test in `tests/ds4_test.c`.
- Two behaviours change on purpose: with `ignore_eos` a confirmed drafted stop
  token no longer ends the request, and a cycle whose draft is a stop token is
  not counted in the MTP statistics.
- Risk: the last step of a turn now runs on one row instead of two, and the
  two shapes can differ in the last bits of the logits. The gate checks that
  texts stay identical.

## Results (2026-12-24)

Six greedy requests over a prompt of about 5,000 tokens, Nano, `--mtp`:

| | `main` | This change |
|---|---|---|
| Requests that replayed the prompt | 3 of 6 | 0 of 6 |
| Replay time | 4.6 to 4.8 s each | none |
| Slowest request | 9.9 s | 5.2 s |

Text, reasoning, tool calls, finish reasons and token counts are identical.
`--mistral5-pair-rewind` passes on Nano. Prefill logits, 48-step logprobs and
greedy and fixed-seed texts, plain and `--mtp`, are byte-identical to `main`.

Two older faults surfaced and are fixed here:
- `make test-mistral5` had never run in this child: it looked for `./ds4` and
  `./ds4-server`. It now uses `sf-m5` and `sf-m5-server`.
- Once running, it failed on the Minis: the fused residual read
  (`27-fused-residual-reads`) needs 256 columns and they have fewer. The
  condition now says so. Nano and Flash are not affected.

Still failing, on `main` too, and not touched here: the last case,
`tensor_parallel_parity`. `ds4_engine_tp_bind` is a stub that refuses, so
`--tensor-parallel` cannot start in this child, although `AGENTS.md` says the
TP plumbing is kept.

## Superseded by the 859d538 sync (2026-12-27)

Upstream fixed the rewind in `6cb0936`; its version replaces the #1497 port
above. The #1432 part is gone too: without it a drafted stop token costs one
rewind and no replay. On Nano, twelve greedy requests with `--mtp` gave the same
text with and without it, in 42.5 and 43.0 s.
