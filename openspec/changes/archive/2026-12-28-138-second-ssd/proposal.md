# Read Flash's experts from two drives

## Why

Flash keeps 7,378 of its 18,432 experts in 70 GB of RAM and reads the others from
the SSD. The internal SSD gives at most 13.8 GB/s, and that is the limit: in a turn
of 255 to 557 tokens it is busy 97% of the time and the GPU 35 to 44%. An external
one adds up to 6.4 GB/s, and the two do not slow each other.

## What changes

- `--ssd-streaming-copy FILE` (CLI, server, bench, eval) names a copy of the GGUF on
  a second drive.
- **No share to set.** All reads go through one queue, in pieces of 1 MiB. Eight
  threads read from the model and four from the copy, and each takes the next piece
  as soon as it is free. So the two drives finish together, whatever their speed.
- **What the GPU waits for goes first.** The experts the router asked for go before
  those guessed for the next layer. A guess that turns out right and has already
  begun goes to the front; a wrong one, or one nobody has started, is dropped.
  All the guesses of a layer are judged under one lock. The first version did it one by
  one: a thread could start a guess right after the one in front of it was dropped, and
  with the cache still filling up two experts got the same slot. A random test covers it.
- With one drive the same queue replaces three ways of reading: a thread for each
  matrix, `dispatch_apply` and the eight threads that read ahead.
- If the expert cache takes more than half of the GPU's memory, reads skip macOS's file
  cache, with one drive too.
- At start the copy must have the size of the model and 64 equal blocks of 1 MiB,
  spread over the file. If not, the log says so and Flash runs from one drive.
- macOS can ask the user before a background service opens an external drive, and the
  call waits for the answer. After 5 seconds the model starts from one drive.
- If the drive goes away later, its pieces are read from the model.

A first version cut every matrix, three quarters from the model and one from the copy
(`DS4_M5_COPY`). It also read from the copy when the experts were in the separate file
of `118`, where the copy has other bytes: wrong weights. Now that file is read only
from its own drive, and a test covers it.

## How to divide the reads

Drives alone, without the model: GB/s against how many experts are read together,
two matrices of 5.85 MB each, never read before.

| | 1 | 2 | 4 | 12 | 60 | 200 |
|---|---:|---:|---:|---:|---:|---:|
| One drive, before | 11.0 | 12.0 | 12.7 | 13.1 | 13.8 | 13.8 |
| One drive, queue | 11.2 | 12.3 | 13.0 | 13.5 | 13.8 | 13.8 |
| Two, a quarter of each matrix from the copy | 13.8 | 15.7 | 16.8 | 15.2 | 18.1 | 18.4 |
| Two, the copy starts from the other end | 14.7 | 17.0 | 17.9 | 19.1 | 19.9 | 19.7 |
| **Two, one queue** | **14.7** | **16.4** | **18.0** | **19.4** | **20.1** | **20.2** |
| the same, 512 KiB, 12 + 6 threads | 14.7 | 16.8 | 18.4 | 19.4 | 20.0 | 20.1 |
| the same, 2 MiB, 4 + 2 threads | 15.2 | 16.2 | 17.5 | 19.2 | 19.9 | 20.1 |

A fixed share can be right for one number of experts only: with a quarter, at 12
experts the copy finished 1.4 ms after the model. Size of the pieces and threads
change little.

## The file cache, and memory pages

macOS keeps a copy of every file it reads in the RAM that is free. With 70 GB of
experts there is little of it, so for each new expert it had to free some. Reads that
skip that cache (`F_NOCACHE`), in a chat on the server, with the same binary and the
same text:

| | Turns of 250 to 550 tokens | of 1,070 | of 2,077 | Answers |
|---|---:|---:|---:|---:|
| One drive | +13 to +15% | +11% | +8% | +2% |
| Two drives | +14 to +22% | +7 to +10% | +9% | +4% |

(One run each, two for the last row without the cache: they agree within 3%.)

Drives alone do not show it, because there the RAM is empty.

With a small expert cache it is the opposite: the file cache keeps in the free RAM what
the expert cache drops. The same chat with 43 GB, one drive, the RAM filled with another
file before every run (without a size the engine takes 70 to 72 GB on this Mac):

| | Turns of 255 to 277 tokens | of 539 to 557 | of 1,065 | of 2,077 | Answers |
|---|---:|---:|---:|---:|---:|
| With the file cache, against without | +7 to +9% | +1 to +3% | +2 to +3% | -1% | 22.4 against 19.4 tokens/s, +15% |

(Two pairs of runs in mirrored order: they agree within 4%.)

So the reads skip it only if the expert cache takes more than half of the GPU's memory,
here 54 of 109 GiB, between the two sizes tried. Where exactly the two are equal was not
looked for.

A read that skips the cache goes straight to its place in RAM only if it starts on a
multiple of 4 KiB, in the file and in RAM. Every matrix and every piece does in the
file. In RAM the blocks of 714 KiB do not, so about half of the reads still pass
through a copy. Blocks on 4 KiB were tried:

| | 1 | 4 | 12 | 200 | CPU, ms per GB |
|---|---:|---:|---:|---:|---:|
| Drives alone, GB/s: two, with the file cache | 14.6 | 17.1 | 18.7 | 20.1 | 84 |
| two, without | 14.7 | 17.9 | 19.2 | 20.0 | 73 |
| two, without, all on 4 KiB | 14.8 | 17.9 | 19.3 | 20.0 | 25 |

In a warm chat they gave nothing: two pairs of runs, alternated, turns -4 to 0%,
answers 26.3 against 26.5 tokens/s. Only the first message, with an empty cache,
gained 9%. So the blocks stay as they are.

## Bolder guesses

In an answer up to eight experts per row are read before the router asks for them, if
they score 0.25 standard deviations above the cut. A guess nobody has started now costs
nothing, so more of them were tried, with two drives, on the chat of short questions:

| Threshold, guesses per row | Read ahead | Useful | Time spent waiting for reads | Answers, tokens/s |
|---|---:|---:|---:|---:|
| 0.25, 8 (**kept**), before and after the others | 20,803, 21,311 | 14,903, 15,659 | 23.0, 22.4 s | 24.8, 21.9 |
| 0.1, 10 | 28,684 | 17,651 | 23.2 s | 21.8 |
| 0, 10 | 38,555 | 18,115 | 22.9 s | 22.5 |

The wait is the same. With one drive it grew from 33.0 to 37.2 seconds, and the answers
went from 20.6 to 18.9 tokens/s.

## Measured (M5 Max, 2026-12-28)

`flash-live` on the server, 70 GB of experts, `--mtp`, greedy. Second drive: Samsung
9100 PRO in a Thunderbolt 5 case. **Every text is identical**, and the copy is equal to
the model byte for byte. `139` (which experts stay in RAM) is in the two columns on the
right.

A chat about a novel, answers of 64 tokens; tokens/s, mean of two runs in mirrored
order:

| New tokens in the turn | Before | One drive | | Two drives | |
|---|---:|---:|---:|---:|---:|
| 2,077, RAM empty | 181 | 191 | +6% | 247 | +36% |
| 255 | 74 | 137 | +85% | 172 | +131% |
| 277 | 80 | 140 | +75% | 176 | +120% |
| 539 | 124 | 208 | +68% | 237 | +91% |
| 557 | 118 | 184 | +56% | 219 | +85% |
| 1,063 | 203 | 258 | +27% | 255 | +25% |
| 1,067 | 204 | 257 | +26% | 255 | +25% |
| 2,077 | 290 | 315 | +8% | 309 | +7% |
| **Answers** | **20.0** | **28.4** | **+42%** | **29.1** | **+46%** |

Three more cases, one run each:

| | Before | One drive | Two drives |
|---|---:|---:|---:|
| Source files and notes, 260 to 817 tokens: messages | 84 | 119 | 151 |
| answers | 16.7 | 23.1 | 24.8 |
| Short questions on new subjects, answers of 160 tokens: answers | 18.9 | 20.3 | 21.5 |
| A prompt of 10,230 tokens | 255 | 264 | 266 |
| its answer, 150 tokens | 19.7 | 23.1 | 24.2 |

Time spent waiting for reads in the whole chat, before, with one drive and with two:
44.1, 24.9 and 15.2 seconds for the novel; 66.0, 45.3 and 29.3 for the source files.

So the second drive counts in turns of 250 to 800 tokens and with the RAM empty. The
answers gain 2 to 7% from it and longer turns nothing: there the GPU sets the pace.

A Mac that has worked for a quarter of an hour is 5 to 15% slower: compare only runs
made one after the other.

## Limits

- 212 GB on a second fast drive. A slow one (USB, hard disk) would make every layer
  wait for its last piece: not tried.
- 64 blocks show another file or a cut copy, not one damaged byte. After copying,
  compare the two files once with `cmp`.
- Only what is in the GGUF: `flash-live` whole. With `flash-best` and the separate
  file of `118`, the packed experts come from one drive.
- After 11 minutes without reads, one more than macOS waits before it lets a disk sleep,
  the external drive answered in 1.4 ms: a pause does not slow the next message.
- Not measured: battery, and an hour of continuous use.

## Impact

`ds4.c` and one option in the four programs. The output is the same bit for bit. The
`m5-flash` service stays on one drive (owner's decision, 2026-12-28): the second one is
for work on this engine.
