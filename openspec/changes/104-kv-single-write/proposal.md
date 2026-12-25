# Proposal

## Why

Every KV checkpoint is written to the SSD twice: first to a temporary file in
`/tmp`, then to its `.kv` file. The temporary copy came with upstream's
distributed checkpoints (`4844d55`): when the layers are split across machines
the size is known only after gathering them. In every other case the engine
knows the size to the byte.

Measured with the same pattern, 4 files of 110 MB: the device wrote 464 MB for
the temporary copy alone and 925 MB for both.

## What Changes

1. `ds4_kvstore.c` asks `ds4_session_payload_bytes()` first. It returns 0 when
   the layers are split across machines, and only then the `/tmp` copy is made.
2. Otherwise the payload goes straight into the file. A file whose payload is
   not exactly as long as its header says is dropped.

The `.tmp` file next to the final one stays: it is renamed, not copied, and
keeps half-written files out of the cache. Tensor parallel needs no copy: the
leader saves its own state.

## Capabilities

None.

## Impact

`ds4_kvstore.c` only, shared by every child. The files are unchanged, so old
ones still load. A failed save now shows up after old entries were evicted to
make room, not before.

## Results

Nano on Metal, 12 requests over three 18000-token documents and three short
questions, 2026-12-25: `main` wrote 6329 MiB, this change 3165 MiB, with
identical answers. Logits after a restore are bit-identical to a replay.
