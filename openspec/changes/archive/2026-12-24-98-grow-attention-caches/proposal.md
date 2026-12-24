# Proposal

Takes the KV part of upstream PR #1465 (`a16f111`), open on 2026-12-24. Its
kernel changes are for M1 Max and are not taken.

## Why

Metal wires a whole buffer as soon as a command uses it. The attention caches
are allocated for the full `--ctx`, so with the 262144 tokens that `sfctl` uses
for Nano a 1500-token prompt already costs 5.5 GiB more than with 8192.

Streaming a few experts from SSD was measured as the other way to free memory
(Nano, 2026-12-24, single runs) and rejected: 5% less memory costs 2 to 5% of
the speed, 10% costs 3 to 8%, 20% costs 12 to 15%.

## What Changes

1. The attention caches (K, V, index keys) start at 8192 rows and double when a
   batch, a draft or a restored checkpoint needs more, up to `--ctx`.
2. Unlike the PR, the MTP head's cache grows too.
3. Unlike the PR, the caches go back to the smallest size that fits when a new
   conversation starts or a checkpoint is restored. Otherwise one long
   conversation would cancel the saving until the server restarts.
4. A long prompt sizes the caches once, before its first chunk.

One tensor is replaced at a time, so growth needs at most one extra buffer. The
memory plan printed at startup still counts the full context: it is the most the
session can reach.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None.

## Impact

`ds4.c`: graph allocation, forward, MTP predictor and priming, checkpoint
restore. A test in `tests/ds4_test.c`, run by `tests/test_mistral5_parity.py`.
Running out of memory can now show up while a conversation grows, as a failed
eval, instead of when the session is created.

## Results (2026-12-24)

Nano, `--ctx 262144`, after a 1500-token prompt and 64 decoded tokens:

| | Process footprint |
|---|---|
| before | 6.65 GiB |
| after | 1.20 GiB |

Raw logits identical to full-size caches when decoding across 8192 rows, when a
prompt and `--mtp` cross 16384, and after restoring a checkpoint. The step that
grows from 8192 to 16384 rows takes about 20 ms more; the last doubling, to
262144, copies about 3 GiB and was not timed. Flash at `--ctx 131072` was not measured.

With `--ctx 262144`, one session and one process: 1.05 GiB at 1500 tokens, 2.50
at 40000, 1.27 after starting a new 1500-token conversation, 1.65 right after
restoring one from a snapshot and 1.30 a few steps later.

The new test runs on a dense and a sparse Mini. It fails on each bug tried on
purpose: half the rows copied, index keys not copied, no resize on restore.
`make test`, `./ds4_test --metal-kernels`, `make test-mistral5` (47 pass, 1 skip
without NumPy) and the parity oracle (10 of 10) pass.
