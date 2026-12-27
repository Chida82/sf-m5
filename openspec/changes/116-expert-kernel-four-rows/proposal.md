# Proposal

Takes upstream PR #1486 (`75b3af81`), open on 2026-12-26.

## Result (2026-12-27, built)

Greedy, switch off and on in mirrored order, tokens/s, same texts and same full
logits:

| | Off | On | |
|---|---:|---:|---:|
| Nano, 1,500 tokens of context | 76.7 | 77.3 | +0.7% |
| Nano `--mtp`, 1,500 | 93.7 | 95.9 | +2.3% |
| Nano, 12,000 | 62.6 | 63.7 | +1.8% |
| Nano `--mtp`, 12,000 | 78.7 | 81.9 | +4.1% |
| Flash `--mtp`, 1,500 | 14.68 | 14.78 | +0.6% |

## Why

While an answer is generated, the GPU multiplies the weights of each chosen
expert two rows at a time. Upstream wrote kernels that take four rows at a time
and turns them on only for M4: on an M5 Ultra, with Flash in RAM, they were 2.4%
slower. They had not been tried on an M5 Max, nor on Flash read from the SSD.

## Measured here (M5 Max, 128 GB, 2026-12-26)

The PR in a scratch copy, switched on and off in one binary, runs in mirrored
order, greedy. The text was identical in every run. Tokens/s:

| | Today | Four rows | Change | Runs per side |
|---|---:|---:|---:|---:|
| Nano | 78.0-78.3 | 78.8-78.9 | **+0.9%** | 4 |
| Nano, `--mtp` | 91.1, 91.2 | 92.8, 93.1 | **+2.0%** | 2 |
| Flash, `--mtp`, prose | 15.60, 15.67 | 15.88, 15.91 | +1.7% | 2 |
| Flash, `--mtp`, code | 15.68, 15.69 | 15.83, 15.92 | +1.2% | 2 |
| Flash | 15.58, 15.69 | 15.62, 15.67 | none | 2 |

Flash ran with 6,400 experts in the cache and 64-token answers.

## What Changes

The four kernel calls of decode, `up` and `down`, in RAM and streamed, use the
four-row kernels on M5 Max as well as on M4. Other chips keep today's kernels.
The PR's switch `DS4_M5_EXPERT_ROWS4=0|1` stays.

## Why no more than this

On Flash the experts take 9.5 ms of GPU time in a token of 61 ms. Alone, on real
weights, today's kernels read 504 GB/s and the four-row ones 518, out of the 614
that Apple states for this memory. Even a perfect kernel would gain about 3%.

Also tried in the kernel benchmark, and dropped:

- **Metal 4.1's own 4-bit unpack**: 2.3 times slower on this GPU, and the bits
  change.
- **Decoding by bit pattern instead of a table**: no faster, and the bits change.
- **Eight rows**: 1.4% slower than today on Nano's experts; on Flash's, under 1%
  better than four.
- **Keeping the GPU awake during SSD reads**: during an answer it is already in
  its highest clock state 93 to 98% of the time. GPU time per token did not
  change (41.1 and 41.3 ms).

Other upstream work, tried on Flash the same day with 6,400 experts in the cache.
The text never changed:

- **Launches side by side (#1426)**: 15.89 and 15.87 tokens/s with them, 15.94
  and 15.90 without.
- **Cached experts queued behind the router (#1489)**: in the layers with every
  expert in RAM the GPU waits 0.26 ms in a token of 65, so at most 0.4%.
- **#1465, all of it**: a 12,172-token prompt reads at 291 and 295 tokens/s, and
  at 337 and 333 with this child. Answers run at 15.1 with its switch on or off,
  with as many reads: its own eviction rule changes nothing here.

## Traps

The PR does not apply cleanly here. Two hunks fail, one of them in the test, and
`patch` puts a third in the wrong function, because the same lines appear twice.
Check the four calls by hand.

## Capabilities

None.

## Impact

- `metal/mistral5.metal`, `ds4_metal.m`, `tests/test_mxfp4_metal.c`: the PR, plus
  one device name. If upstream merges it, only that name differs at the sync.
- Output, RAM and disk do not change.
