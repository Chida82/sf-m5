# Proposal

After `108-flash-expert-cache-budget`: more experts in RAM change what a cycle
costs.

## Step 1, built on 2026-12-27

Greedy, mirrored order, tokens/s, same texts; same full logits after each of 120
`--mtp` cycles, Flash with 800 and 3,000 experts and Nano:

| | Before | After | |
|---|---:|---:|---:|
| Reads used as they arrive: Flash `--mtp`, code | 18.57 | 19.50 | +5% |
| English prose | 19.11 | 19.87 | +4% |
| Italian prose | 16.57 | 16.98 | +2% |
| Joined projections (#1491): Flash, code | 16.62 | 16.70 | +0.5% |
| Flash `--mtp`, code | 19.49 | 19.63 | +0.7% |
| Nano, code | 78.50 | 80.25 | +2.2% |
| Nano `--mtp`, code | 102.58 | 107.02 | +4.3% |
| Nano `--mtp`, 12,000 tokens of context | 95.00 | 98.51 | +3.7% |

Step 2 is dropped: it would change the last bits, and `--mtp` gains without it.

Step 0 repeated on the final build, `118` included (service options, 400 tokens,
mean of three seeds): the service keeps `--mtp`.

| | Plain | `--mtp` | |
|---|---:|---:|---:|
| Code | 17.38 | 20.90 | +20% |
| English prose | 18.35 | 21.27 | +16% |
| Italian prose | 17.64 | 20.13 | +14% |
| After a prompt of 7,000 tokens | 14.87 | 17.54 | +18% |

## Step 0, measured on 2026-12-27

After `108`, `112` and `120`, on the server with the options of `m5-flash` and
its sampling (temperature 1.0, exact sampling). Answers of 400 tokens, tokens/s,
mean of three seeds, and one greedy:

| | Plain | `--mtp` | | Plain, greedy | `--mtp`, greedy |
|---|---:|---:|---:|---:|---:|
| Code | 15.98 | 17.59 | +10% | 16.1 | 17.2 |
| English prose | 17.28 | 18.03 | +4% | 17.7 | 17.5 |
| Italian prose | 16.77 | 17.05 | +2% | 17.0 | 18.0 |
| After a prompt of 7,000 tokens | 14.18 | 14.69 | +4% | 14.5 | 15.4 |

67.5% of the drafts were accepted. **`--mtp` no longer slows Flash down, so the
service keeps it** (step 3). The figures below are from before those changes.

One run of the server per side, not in mirrored order. The probe of each cycle
(tasks 1.2 and 1.3) was not written: step 2 needs it, and step 2 is not worth
asking for now that `--mtp` gains.

## Why

MTP drafts one token, then checks it by running two rows instead of one. On
Flash the second row brings in more experts from the SSD, and that eats the gain.

Measured on 2026-12-26 (M5 Max, 128 GB, CLI, greedy, 256 tokens, tokens/s):

| | Drafts accepted | Plain | `--mtp` |
|---|---:|---:|---:|
| Code, 5,423 experts in RAM (today's default) | 65% | 14.4 | 14.0 (-3%) |
| Prose, 5,423 | 62% | 15.8 | 15.4 (-3%) |
| Code, 6,948 | 65% | 16.5 | 16.6 (+1%) |
| Prose, 6,948 | 62% | 17.3 | 18.1 (+4%) |

A check takes 112 ms and misses 62 experts at 5,423; 94 ms and 40 at 6,948. To
break even, 70% of the drafts must be accepted on code at 5,423, 63% at 6,948,
and 55% on prose at 6,948.

At 6,400 experts, the size `108` proposes, on the server at `--ctx 131072`: 24
short answers of 24 tokens, each after a new prompt of 243 to 1,617 tokens,
greedy (2026-12-27). Right after a prompt the cache is full of the prompt's
experts, so answers start slower than in the table above.

| | Plain | `--mtp` |
|---|---:|---:|
| Answers, tokens/s | 11.4 | 10.6 (-7%) |
| Prompts, seconds in all | 170 | 184 (+8%) |
| Answers with `120`, tokens/s | 12.8 | 12.1 (-5%) |

The service samples at temperature 1.0 by default, and Flash's acceptance there
was never measured. Nano's table in `45` averages about 56%. At that rate, on
code, `--mtp` would be about 8% slower than plain today and about 4% slower at
6,948. **It is probably slowing the service down.**

## What Changes

0. **Measure**, no code to land: with and without `--mtp`, at the service's
   sampling and expert cache. A temporary probe logs, per cycle, the draft's
   probability, whether it was accepted, and the time of draft and check.
1. **Cheaper cycles, same bits.**
   - *Check:* use each `up` matrix as it arrives, while `down` is still being
     read. Today only one-row passes do this.
   - *Draft:* the same, and keep encoding while the router runs (`90`). Today it
     waits for both.
   - *Projections:* join adjacent ones for two rows as well (upstream PR #1491,
     +4.9% with Flash resident on an M5 Ultra).
2. **Check only likely drafts**, if the owner agrees (see below).
3. **The service keeps `--mtp` on Flash only if it is faster there than
   without.** Otherwise the two options move from `SF_ARGS` to the Nano
   variants.

Estimate for step 1, not measured: +5 to +8% on the `--mtp` speed.

## Decision for the owner: step 2

The draft would still run, but a doubtful one would be dropped and the token
decoded alone. One-row and two-row passes differ in the last bits on Metal (PR
#1470: 166 rows of 166). Logits with `--mtp` would then no longer match today's
bit for bit, which this child's rule forbids without a decision. The mix already
exists: after a drafted stop token the next token is decoded alone.

It may not be worth asking. An estimate with Nano's acceptance and older costs
put the best threshold between 3% slower and 3% faster than plain. Turning
`--mtp` off gets about the same with no code. Step 2 is built only if replaying
the log of step 0 shows at least +2% over the better of plain and step 1.

## Trap in step 1

With two rows, the second may need an expert the first is still reading. The
lookup already counts it as cached. It must count as missing in both rows, or
the GPU uses a half-read matrix.

## Capabilities

None.

## Impact

- `ds4.c`: `m5_ssd_decode`, `m5_ssd_up_ready`, `m5_ssd_prepare_layer_from_host`,
  `m5_mixer_input`, `m5_graph_mtp_predict_ex`. For the projections also
  `ds4_metal.m` and `metal/mistral5.metal`.
- The joined projections run on Nano too, so its speed must be checked.
- `sfctl/sf-m5.conf` if step 3 turns `--mtp` off. The installed service changes
  only with the owner's go-ahead.
