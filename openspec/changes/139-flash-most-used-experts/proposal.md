# Keep the experts of Flash used most lately

## Why

Flash keeps 7,378 of its 18,432 experts in 70 GB of RAM. When it reads a new one,
it has to forget another. The rule was: the one not used for the longest time,
plus a correction inside each prompt (`m5_ssd_retain_hot`). It forgets an expert
used a hundred times in the chat as soon as a long message does not touch it.

In a warm chat this is what costs time. A turn of 255 to 557 tokens keeps the SSD
busy 97% of the time and the GPU 35 to 44%; in an answer the GPU waits for the SSD
35% of the time.

## What changes

The expert to forget is the one used least in a window that fades:

- each use of an expert counts, and its count halves every 4,000 tokens;
- a token of an answer counts as 64 of a prompt, for the uses and for the time,
  because an answer waits for every single read. So in an answer the count halves
  every 62 tokens;
- the messages and the answers of a chat, and one chat after another, feed the
  same counts. Nothing is reset.

It is one number per layer and expert, updated only when the expert is used. The
order in which slots are replaced is recomputed once per layer in a prompt and
once per pass in an answer: 0.04 to 0.05 ms, timed alone with 7,378 slots.

## How the numbers were chosen

The experts used in five chats were recorded, and over 200 rules replayed on them
without the GPU: 30 seconds for all. Reads of experts against the old rule:

| Rule | Prompts | Answers |
|---|---:|---:|
| Fading window of 4,000 tokens, answers x64 (**taken**) | -15% | -29% |
| the same, 1,000 tokens | -7 to -11% | -26 to -27% |
| the same, 16,000 tokens | -19% | -17% |
| Two windows together, short and long | -14 to -16% | -28 to -29% |
| A few layers favoured | -15% | -30% |
| Window with a sharp edge, 4,000 tokens, answers x16 (three chats) | -22% | -37% |
| Fading window, the same three chats | -23% | -37% |

A sharp window does as well, but has to remember when each use happened.

`124` had closed "another eviction rule" at 1-2%: it was tried on four single
answers. The gain is between the messages of a chat, which that test did not have.

## Measured (M5 Max, 2026-12-28)

The server with 70 GB of experts, `--mtp`, one drive, greedy, one run each (the first
"before" is the mean of two). The first message only fills the RAM and is left out.
**Every text is identical.**

| Chat, new tokens of each turn | Messages, tokens/s | | Answers, tokens/s | | Experts read |
|---|---:|---:|---:|---:|---:|
| Pages of a novel, 255 to 2,077 | 174 -> 203 | +17% | 20.0 -> 26.0 | +30% | -36% |
| A novel, then source files, 206 to 481 | 78 -> 102 | +31% | 18.3 -> 24.6 | +34% | -27% |
| Source files and notes, 260 to 817 | 88 -> 108 | +23% | 18.0 -> 22.1 | +23% | -19% |
| Long answers (230 tokens), 198 to 515 | 72 -> 81 | +13% | 20.1 -> 21.5 | +7% | -8% |
| Short questions, 14 to 22, answers of 160 | 14 -> 16 | +14% | 21.7 -> 21.0 | -3% | +1% |

A chat of short questions on new subjects gains nothing: there every rule reads the
same experts.

## Not done

- Counts are not saved: after a restart the first messages fill the RAM as before.
- Experts that upstream's rules would favour (`ssd_freq`, one answer only) are
  covered by these counts.

## Impact

`ds4.c`, about 25 lines more. Which experts are in RAM never changes the result,
only the time. It works with one drive and with any model that streams.
