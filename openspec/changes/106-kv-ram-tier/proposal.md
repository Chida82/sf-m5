# Proposal

## Why

Almost nothing the server saves is ever read again. From the service logs:

| Service | Written | Hits | Files hit |
|---|---:|---:|---:|
| `m5` | 209 GiB | 1447 | 4 |
| `q4-35b` | 3842 GiB | 19071 | 27 |
| `ds4-1flash` | 18 GiB | 159 | 95 |

About 90% of the volume on the first two is the conversation saved before
another request takes its place; none of about 23000 was read back. SSDs wear
with writes, not reads.

Replaying the logs with "RAM first, disk on the first hit": 0.1-0.2% of the
writes and no lost hit with 2 GiB on `m5` and `q4-35b`. `ds4-1flash` reuses
after hundreds of saves and needs 16 GiB. The replay ignores restarts.

## What Changes

`--kv-ram-space 0|<N>MB|<N>GB` on the server, 0 by default: nothing changes
without it. It needs `--kv-disk-dir`.

1. New checkpoints stay in RAM, least recently used out first.
2. On its first hit a checkpoint is loaded, the request goes on, and a
   low-priority thread writes the file. The RAM copy is then released.
3. One that leaves RAM without a hit is dropped, unless it has 20000 tokens or
   more: computing that again takes over 10 seconds, so it goes to disk.
4. Straight to disk: the checkpoint saved at shutdown, one larger than half of
   the RAM space, and one that finds the space still being written out.
5. A normal stop finishes the pending writes. A crash loses what was only in
   RAM, never leaving a broken file.

An entry in RAM is the content of its `.kv` file, so saving and loading use the
same code for both. Memory is taken as entries arrive, not at start.

The thread uses macOS's throttled disk priority, so expert reads of a model
streamed from the same SSD go first. This replaces waiting for an idle moment,
which back-to-back requests may never leave.

Not done: an option for the `sf-m5` CLI. It holds one live conversation and has
no KV store to put in RAM.

## Capabilities

None.

## Impact

`ds4_kvstore.{c,h}` hold all the logic and know nothing of the model;
`ds4_server.c` parses the option and `ds4_help.c` describes it.

The patch of both changes, tried on copies of the siblings on 2026-12-25, needs
hand work: 2 of its 14 parts in `ds4_kvstore.c` do not apply on `sf-q3-8flash`
and `sf-q4-35b`, where saving also protects the entry about to be loaded, and 6
on `sf-ds4-1flash`. The help line has to be placed by hand in all three.

The RAM is the same the GPU uses: with a streamed model it competes with the
expert cache.

## Results

Measured on 2026-12-25 on an M5 Max with 128 GB, tier of 8 GB. Answers
are identical with the tier on and off, and hits are the same. Written while
serving, saves at shutdown excluded:

| Traffic | Tier off | Tier on |
|---|---:|---:|
| Nano, 12 requests over 18000-token documents | 3165 MiB | 927 MiB |
| Nano, one 94000-token conversation, 7 requests | 3753 MiB | 1875 MiB |
| Flash, 8 requests over 5000-token documents | 1325 MiB | 437 MiB |

- Decode while a file is written in the background: 83.2 t/s against 83.4 with
  1.9 GB (0.27 s) on Nano, 13.7 against 13.7 with 234 MB (0.30 s) on Flash.
- A 94000-token checkpoint is loaded in 137 ms from RAM and 160 ms from disk:
  the tier saves writes, not time.
- The gain shrinks when conversations of 20000 tokens or more dominate: they
  reach the disk anyway, at most later.
- Parity oracle on Nano: 10 of 10 prompts identical to upstream.

Two defects found on the way and fixed: a conversation saved at shutdown was
written again from its RAM copy, and the two writers shared a temporary name.
