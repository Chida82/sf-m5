# Proposal

## Why

**With Flash, a pause of two seconds makes the next answer start 8 to 20 seconds
later.** In a chat this happens at nearly every message.

A new prompt of about 570 tokens, seconds until its first token, by the pause
before it (M5 Max, 128 GB, server, 6,400 experts, `--ctx 131072`, 2026-12-27):

| Pause | Today | Memory kept locked |
|---|---:|---:|
| none | 4.1-4.4 | 4.1-4.3 |
| 1 s | 5.3 | |
| 2, 3, 5 s | 12.0, 13.2, 16.0 | |
| 10 s | 24.0, 14.0 | 4.1, 4.0 |
| 60 s | 14.9, 12.1 | 4.1, 4.3 |
| 180 s | 12.1 | 4.2 |

The GPU can only use memory that is locked in RAM. When the GPU stops, macOS
unlocks it: the locked memory of the whole Mac falls from 93 to 20 GiB within
two seconds. At the next request it all has to be locked again. Nothing is
swapped out and almost nothing is compressed in between: the time goes in the
locking.

Metal has a tool for this, the residency set: a list of buffers that stay locked.
The engine already uses it for the weights, and that is why Nano does not have the
problem (0.4-0.5 s after pauses of up to 30 s). With `--ssd-streaming` it skips it
(`ds4_gpu_model_residency_request_views`), to avoid locking the whole GGUF. The
expert pools, the fixed weights and the context are then left out too.

It also happens, rarely, at the start of an answer: 2 requests of 56 lost 0.1 to
0.7 seconds on their first tokens.

## What Changes

1. With `--ssd-streaming`, the expert pools, the views of the fixed weights and
   the context and work buffers go in one residency set, attached to the queue.
   The views cover the fixed weights only, never the experts in the GGUF.
2. **After 60 seconds without GPU work the memory is released**, and it is locked
   again at the next request. The Mac gets back what it gets back today, only a
   minute later.

Releasing costs little. On the prototype, with a release after 20 seconds:

| Pause | Locked memory | Seconds until the first token |
|---|---:|---:|
| 10 s, still locked | 96 GiB | 4.1, 4.1 |
| 40 and 60 s, released | 96, then 20 | 4.9, 5.1 |

Locking everything at once takes 0.8 s. Today it is locked again a piece at a
time, as each layer needs it, probably many times over: that part was not
measured.

## Memory

The peak does not grow: 96 GiB locked in the whole Mac in these tests, what the
plan already counts, against a limit of 108.8. The start-up check of `108` must
count the same buffers.

The difference is in the first minute after an answer: those 96 GiB stay locked,
and about 25 are left for macOS and apps, as while it answers.

## Not here

**Speed inside an answer.** Alone, this changes nothing there (24 answers: 87.5
and 89.5 ms a token, within the noise). It is what makes
`120-flash-decode-read-ahead-predictor` possible.

## Capabilities

None. The output does not change: 24 answers of 24 tokens were identical.

## Impact

- `ds4_metal.m`: the set, its release and its return. `ds4.c`: nothing, or one
  call when the graph is created.
- macOS 15 or later. On older systems everything stays as today.
- Nano is served without streaming and does not change.
- The code belongs to the streaming cache shared by upstream's other models. They
  probably have the same problem, not tried.
