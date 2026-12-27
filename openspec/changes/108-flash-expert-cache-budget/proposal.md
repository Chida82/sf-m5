# Proposal

## Result (2026-12-27, built)

| 700 greedy tokens, automatic plan, `--ctx 131072` | Before, 5,423 experts | Built, 6,447 |
|---|---:|---:|
| Code | 14.5 t/s | 15.9 (+9%) |
| Italian prose | 15.4 t/s | 17.4 (+13%) |

One run each, same texts. The service already passed 6,400 experts, so its speed
does not change; it gains the check on memory.

With the service's options, 125,014 tokens of context, the KV cache in RAM full
and one image, the whole Mac peaked at 101.1 GiB wired, out of 108.8.

A plan that does not fit is refused before anything is locked, and the message
gives each part and the largest cache that fits.

## Why

On a 128 GB Mac, Flash keeps about 30% of its experts in RAM and reads the rest
from the SSD. A token takes 69 ms, and 34 of them go into preparing slots and
reading experts (a slot holds one expert, 11.16 MiB). With every expert already
in RAM it would take 40.

**The automatic plan gives away memory it has.** At the service's
`--ctx 131072`:

| | GiB |
|---|---:|
| Limit for fixed weights + experts (7/8 of Metal's 107.52, less 7.03 of context, rounded down) | 87.00 |
| Fixed weights | 16.76 |
| Prefill reserve, two layers of experts | 11.16 |
| Experts: 5,423 slots | 59.08 |

Nothing uses the reserve. It belongs to the streaming cache of the other model
families; Mistral 5 reads straight into its own slots, in prefill too.

**`NGB` is misleading.** `76GB` gives 64.8 GiB of experts, because the reserve
comes out of it. The reserve also counts when the engine decides whether to lock
the fixed weights in RAM, so they stay pageable: 14.3-14.5 tokens/s at
`--ctx 262144`, against 15.7 for the same 5,951 experts given as a number.

**A number of experts is not checked against the RAM.** `18432` asks for 200 GiB
and is accepted, while `docs/SSD_STREAMING.md` says it is limited. In
`sf-ds4-1flash`, going over the wired-memory limit froze and restarted the Mac
(`795`).

## Measured (M5 Max, 128 GB, 2026-12-26, greedy, `--ctx 131072`)

| Experts in RAM | CLI, code | CLI, prose | Server, `--mtp` | Peak wired, whole machine |
|---|---:|---:|---:|---:|
| 5,423 (default, 59 GiB) | 14.4 t/s | 15.8 | 13.6 | 85 GiB, context not filled |
| 6,400-6,447 (70 GiB) | 16.0 (+11%) | not run | 14.6 (+8%) | 99 |
| 6,948 (76 GiB) | 16.5 (+15%) | 17.3 (+9%) | 15.2 (+12%) | 105 |

The CLI texts are identical at every size. Mostly single runs.

Follow-up turns, prefill tokens/s by tokens added:

| | 256 | 512 | 1,024 | 2,048 |
|---|---:|---:|---:|---:|
| 5,423 | 112 | 173 | 203 | 271 |
| 6,400 | 150 (+34%) | 160 (-8%) | 228 (+12%) | 294 (+8%) |

The loss at 512 came back with the file cache emptied before each run. The likely
cause is that the larger pool takes memory from the file cache, which still holds
experts just evicted. Not proven. `112-flash-cached-experts-first` recovers it.

## What Changes

1. **No reserve.** `DS4_STREAMING_PREFILL_HEADROOM_LAYERS` goes from 2 to 0.
   `NGB` then means N GiB of experts, and the default rises to about 6,447 slots
   at 131072.
2. **Refuse a plan that does not fit.** At start, if the memory already wired,
   plus the whole plan, plus a 6 GiB margin, passes `vm.global_user_wire_limit`
   (108.8 GiB here), the engine stops with an error that names both sides. Same
   rule and margin as `795`. It covers a number of experts and `NGB`.
3. **The service states its size in GB.** `m5-flash` already passes `6400`; it
   becomes `70GB`.

| | `--ctx 131072` (service) | `--ctx 262144` |
|---|---:|---:|
| Expert cache | `70GB`, 6,425 slots | `65GB`, 5,966 slots |
| Peak wired, whole machine | 99 GiB | 99 GiB |
| KV cache in RAM (ordinary memory) | 4 | 4 |
| Left for macOS and apps | about 25 | about 25 |
| Server decode, `--mtp` | 14.6 t/s | 13.7-14.0 |

In these runs the context and the 4 GB of KV cache were filled artificially, not
by a real conversation. Nothing was swapped out.

## Not here

- **A higher limit (6,948 slots).** Another 3.5% for 6 GiB, with a peak 3.5 GiB
  under the limit that froze the Mac.
- **Which expert to evict.** Thirteen rules replayed on four recorded answers:
  frequency with seven memory lengths, LRU-2, segmented LRU, and one trained on
  another answer. The best reads 8, 6 and 2% less on three and 1% more on the
  fourth. Knowing the future would read 30 to 64% less, but past use alone does
  not tell which expert comes back.
- **Loading popular experts at start.** Replayed: it saves about 2,000 of the
  5,187 reads of a short first message, some 2 s, once per start.
- **Reads split in pieces** changed nothing; bypassing the file cache was 6%
  slower.

## Capabilities

None.

## Impact

- `ds4.c`: one constant, and the check where the engine opens.
- Output: unchanged. The cache size decides where an expert is read from, not
  its bytes.
- Memory: 11 GiB more by default. Whoever needs them back passes a smaller `NGB`.
- Existing commands with `NGB` get 11 GiB more experts than before.
- Nano is served without streaming and does not change.
- Texts to correct: `ds4_help.c`, `docs/SSD_STREAMING.md`, `docs/SERVER.md` (the
  KV cache in RAM is not GPU memory), `README.md`, `sfctl/sf-m5.conf`.
