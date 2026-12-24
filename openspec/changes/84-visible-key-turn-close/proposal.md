# Proposal

Ports upstream PR #1433 (`d3b21a5`), open on 2026-12-24.

## Why

Generation stops before the closing `</s>` is evaluated. When the next request
leaves out the earlier reasoning, the server matches it by its visible text,
and the suffix it evaluates starts after the `</s>`. The session then holds
`...answer[INST]...` where the prompt says `...answer</s>[INST]...`. The model
sees a malformed conversation from the second turn on, in live reuse and in
entries reloaded from the disk cache.

This child has the three affected sites: two in `slot_probe_reuse_locked`
(`ds4_server.c`) and one in `ds4_kvstore_try_load_text`.

## What Changes

The match still covers the whole key; the suffix now starts at the key's
closing `</s>`. One helper, `ds4_kvstore_visible_suffix_offset`, holds the
rule for the three sites. This child serves only Mistral 5, so the helper
loses the `mistral5` argument if no removed syntax still calls it.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None.

## Impact

- `ds4_kvstore.c`, `ds4_kvstore.h`, `ds4_server.c`. Merges cleanly.
- Multi-turn answers of clients that omit reasoning can change: the session
  now matches the prompt. Single-turn output and the CLI are untouched.
- Not covered: a tool-result turn without reasoning still misses the cache.
  That is upstream #1477, not proposed here.

## Results (2026-12-24)

`test_mistral5_visible_eos` failed on the old code (two assertions in
`ds4_test --server`) and passes now. The parity suite runs upstream's version
against a real server on the Mini: the second turn reuses the first one live
and, after a restart, from the disk cache, with `</s>` evaluated.

On Nano a two-turn chat gave the same answers before and after the change,
live and after a restart. It does **not** prove the fix there: both builds
reused the plain 2,048-token prefix, so the affected path was not taken. The
proof is the Mini test.
