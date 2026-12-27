# Proposal

Fixes the defect that upstream PR #1429 (`4221456`, open on 2026-12-26) also
addresses, with a smaller change.

## Result (2026-12-27, built)

A prompt of 27,680 tokens, then the same with one word changed at 92%, 64 tokens
of answer, `--mtp`. Same texts as before in every case.

| | Today | Built |
|---|---:|---:|
| Nano, second request | 19.4 s, nothing reused | 5.8 s, 20,480 reused |
| Flash, second request | 95.2 s, nothing reused | 42.7 s, 16,384 reused |
| Nano, first request | 18.5 s | 18.8 s |
| Flash, first request | 97.8 s | 98.2 s |

After a restart of the server the second request reuses the same checkpoint from
disk and gives the same text (Nano 5.7 s, Flash 44.7 s).

Two rules differ from the plan below:

- **Stops are counted from the last stop**, not at the multiples of the interval.
  The chunks stay those of today from any starting length, so a prompt resumed
  at 9,437 tokens gets its checkpoints too.
- **Fewer writes to the SSD.** Every checkpoint holds the whole prompt up to
  there. Written as planned, a new prompt of 120,000 tokens on Flash would put
  13 GB on the SSD. Now a periodic checkpoint that a longer one continues leaves
  the RAM tier without being written, and of those larger than half the tier only
  the last one of the prompt is saved: 3.4 GB (computed from 29 MiB per 1,000
  tokens). Checked on Nano, 46,516 tokens with a 1 GB tier: one periodic
  checkpoint of 831 MiB written out of three saved.

## Why

While it reads a long prompt, the server should save a checkpoint every 10,240
tokens. If the prompt then changes near its end, it can restart from the last
checkpoint before the change. **For Mistral 5 those checkpoints are never
saved.** Every change means reading the whole prompt again.

Reproduced on 2026-12-27 (M5 Max, 128 GB), a prompt of 26,874 tokens sent twice,
the second time with one word changed at 80%:

| Second request | Today | With this change |
|---|---:|---:|
| Nano | 21.2 s, nothing reused | 5.2 s, 20,480 tokens reused |
| Flash | 80.2 s, nothing reused | 32.3 s, 16,384 tokens reused |

There are two causes:

1. **The session is marked as not valid until the whole prompt is read.** The
   save is tried and refused. The log says `KV payload staging failed: session
   has no valid checkpoint to stage`, at 10,240 and again at 20,480.
2. **On Flash the save is not even tried.** It needs a length that is an exact
   multiple of 10,240, and Flash reads 8,192 tokens at a time.

There is a third problem behind the first. In the middle of a prompt the session
still holds the logits of an earlier position. When a prompt extends a valid
session the flag is not reset, so a save there would store the wrong logits.
Found by reading the code, not seen happening.

**It has cost nothing so far.** The service's log since 20 December holds 5,410
prompts, the longest of 6,284 tokens. It matters for coding agents and long
documents.

## What Changes

The server already stops inside a prompt to save its `cold` checkpoint: it reads
up to there, saves, and goes on. The same stop now serves the periodic
checkpoints.

1. The server reads the prompt up to each multiple of the interval, saves, and
   goes on. A finished read leaves a valid session with its own logits, so all
   three problems go away.
2. The progress callback only reports progress. It no longer saves.
3. `m5-flash` passes `--kv-cache-continued-interval-tokens 16384`, two of its
   reads. With 10,240 the first reading of the prompt took 7% longer, with
   16,384 no longer than today (82.0 and 82.9 s).

About 30 lines in `ds4_server.c`. The engine does not change. PR #1429 changes
the engine instead (231 lines), and on streamed Flash, reading 4,096 tokens at a
time, it would save every 20,480 tokens at best.

## Same output

Where a prompt is cut can change the last bits. Full logits after 12,172 tokens,
compared by hash:

| | Same as today's |
|---|---|
| Nano, cut every 512, 1,024 or 2,048 | yes |
| Nano, cut every 1,000 or 1,500 | **no** |
| Flash, cut every 2,048 or 4,096 | yes |

So the server stops only while every cut so far is a multiple of 2,048. A prompt
that resumes from any other length is read as today, without periodic
checkpoints. The output stays identical in every case.

## Cost

One more checkpoint for every 10,240 tokens of a new prompt on Nano (231 MiB the
first, 431 the second) and every 16,384 on Flash (544 MiB). They start in the RAM
tier; the rules above decide which ones reach the SSD. Prompts under the interval save nothing
more.

## Not here

**The rest of PR #1429**: the CPU path, the logits of a greedy answer saved half
way, the MTP state after a load. The last two do not exist here: a save first
reads the logits back from the GPU (`m5_ensure_logits`), and a load clears the
greedy token and the MTP state. The CPU path was not checked.

## Capabilities

None.

## Impact

- `ds4_server.c`; `ds4_kvstore.c` and `.h`: one function made visible and the two
  rules on writes.
- `sfctl/sf-m5.conf`: one option for Flash. The installed service changes only
  with the owner's go-ahead.
- If upstream merges #1429, the sync keeps its engine part and this server part;
  the two do not touch the same lines.
