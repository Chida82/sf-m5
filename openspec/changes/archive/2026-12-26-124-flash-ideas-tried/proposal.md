# Proposal

Not a change to build: a record of the ideas for streamed Flash that were tried
here and not taken, with the figure that closed each one.

## Why

On 2026-12-26 the open upstream PRs and our own ideas for Flash were tried on
this Mac. The ones that paid became `108` to `126`. The others left only numbers
in a scratch folder, which a restart deletes. Without them, someone will try the
same things again.

## How they were tried

M5 Max, 128 GB, Flash `flash-best` (MXFP4), `--ssd-streaming`, greedy, 6,400
experts in RAM (70 GiB) unless a row says otherwise. Speeds are tokens/s.

- **Run**: built in a scratch copy and run. The text was always identical.
- **Replayed**: computed from the experts recorded in real answers, without the
  engine. This gives reads, not speed.

Two runs of the same build differ by about 0.5%.

## Results (2026-12-26): closed, not taken

### While an answer is written

| Idea | How | Result | Why it was dropped |
|---|---|---|---|
| GPU launches side by side (upstream #1426) | Run, twice | 15.89, 15.87 with; 15.94, 15.90 without | No gain. `60` found the same on Nano, in RAM |
| Experts in RAM queued behind the router (#1489) | GPU timings of 4 runs | The GPU waits 0.26-0.30 ms in a token of 65 | At most +0.4% |
| The eviction rule of #1465 | Run, twice | 15.12, 15.10 on; 15.12, 15.13 off; same reads | It changes nothing here |
| Another eviction rule | Replayed: 13 rules, 4 answers | The best one reads 8, 6 and 2% less on three answers, 1% more on the fourth | Worth 1-2% of speed. Past use does not tell which expert comes back: knowing the future would read 30-64% less |
| Popular experts loaded at start (from #1487) | Replayed | First short message: 5,187 reads become 3,167 on code, 5,156 become 3,109 on prose. Then nothing | About 2 s, once per start |
| Each read split in four | Run, 5,423 experts | 14.36, against 14.35-14.45 | Two reads together already get all the SSD gives, 13-17 GB/s |
| Experts packed in one file (#848) | Read test of `130`, 2026-12-27 | 12.3-14.1 GB/s in any order | Order on disk is not what limits |
| Reads that skip the file cache | Run, 5,423 experts | 13.59 (-6%) | The file cache still holds some of the experts just evicted |
| Packing the experts with fewer zeros too, from 10 or 15% of dead columns instead of 25 (2026-12-27, after `128`) | Counted on the weights | 5,634 or 6,169 packed experts instead of 4,697, 0.7-0.8% fewer pages | About 60 more experts in the 7,378 of RAM |
| Experts compressed without loss | Measured on the weights | 3.87-3.90 bits of information in every 4 | 92-95% of the size at best, and they would have to be unpacked |
| 6,948 experts in RAM (76 GiB) | Run | +3.5% over 6,400 | 6 GiB more, and a peak of 105.3 GiB. Going over 108.8 froze the Mac in `sf-ds4-1flash` (`795`) |

### While a prompt is read

| Idea | How | Result | Why it was dropped |
|---|---|---|---|
| #1465, all of it | Run, 12,172 tokens, both orders | 291, 295 with the PR; 337, 333 here | `86` and `92` already make this child 14-15% faster |

### Kernels and images

Kept next to the change they belong to: other expert kernels in
`116-expert-kernel-four-rows`, the zero columns of `down` in
`118-flash-compact-experts`, other image kernels in `114-image-encoder-speed`.

## Closed before, open again

`102-flash-decode-read-ahead` was closed because even perfect knowledge of the
next layer's experts gave only +2.9%. That figure was wrong. Variants tried again
on 2026-12-26 and 27, tokens/s on code:

| Reading early | Result | Outcome |
|---|---|---|
| The guess of `102`, every expert, 5,423 in RAM | 11.68 against 14.40 (-19%) | Closed: too many wrong reads |
| The guess of `102`, the first 5 of each layer | 14.30 against 14.40 | Closed: no gain |
| A better guess, on the server, memory not kept locked | 97-105 ms a token against 85-88 | Closed: macOS keeps unlocking the memory |
| The same with the memory kept locked | +12% on short answers, +5-6% on long ones | Taken: `126`, then `120` |

## Not tried here

- **A second SSD** to read from two at once. There was no disk to try it on, and
  it needs 216 GB free.
- **A smaller KV cache in half precision (#1443)**. It changes the output bits,
  which this child does not allow.

## Flash in 2 bits, "trellis" (`flash-tq2`): tried on 2026-12-27, not taken

133.75 GiB instead of 226.32. Against the 4-bit file with change `128`, 70 GB of
experts, on this Mac:

| | 4 bits | 2 bits |
|---|---:|---:|
| Experts in RAM | 7,378 | 11,650 |
| Code, `--mtp`, 400 tokens, two runs each | 23.7 tokens/s | 26.8 (+13%) |
| Italian, the same | 23.2 | 24.8 (+7%) |
| Prompt of 8,192 tokens (one run / two) | 328 | 279 (-15%) |
| Mean NLL, unseen code, 1,197 tokens | 1.195 | 1.246 |
| Unseen English, 643 tokens | 2.338 | 2.435 |
| Unseen Italian, 450 tokens | 1.494 | 1.735 |

Lower NLL is better: Italian loses the most. The 2-bit tables have no zero, so
the columns that are empty in the original hold small random values. Putting the
zeros back was being tried when the owner decided not to work on 2 bits.
