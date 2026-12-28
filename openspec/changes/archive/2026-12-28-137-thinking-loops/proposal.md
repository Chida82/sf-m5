# Close a reasoning that repeats itself

## Why

A model can fall into a cycle while it reasons and write the same passage until
the output limit. The installed service allows 65,536 tokens: on streamed Flash,
at 18 to 22 tokens per second, that is 50 to 60 minutes of GPU for no answer.

Upstream added a way out to `ds4-agent` (859d538). This child has no agent, and
the server has nothing: neither here nor in ds4.

**How often it happens.** Service logs on the owner's Mac, 2026-12-28:

| Service | Finished answers | Reached 65,536 tokens |
|---|---|---|
| m5 | 5,415 | 0. The longest, 37,193 tokens, ended by itself |
| q4-35b | 21,762 | 1, after 520 s. The log does not say if it was a loop |

So this is a safety net: no loop of Mistral 5 has been seen here yet.

## What changes

- Every 32 tokens the server looks at the open reasoning only. A passage of up
  to 2,048 tokens that repeats word for word, three times and for at least 384
  tokens, is a loop. Same rule as ds4-agent.
- It then emits ds4-agent's sentence and the closing token in place of sampled
  ones. They take the same path as any token: streaming, stop strings, caches,
  usage and log need no special case. MTP pauses for those tokens.
- On by default; `--no-loop-escaping` switches it off, as in ds4-agent.

## Cost

The check takes 0.6 us, 120 us on a text built to be the worst case, measured
on an M5 Max. Without a loop every token is the same as before.

## Not done

- **Upstream PR #1319**, a guard for the server: it also acts on answers, by
  banning tokens from sampling, and one of its author's four runs still ended
  without an answer.
- Loops in the answer or in tool arguments, and circles in different words.
- A reasoning that rightly copies 384 equal tokens, such as a dump of zeros, is
  closed too.
- Raw completions and `ignore_eos` requests, which benchmarks use.

## Impact

`ds4_server.c`, one option, tests and docs. Built on `136-literal-control-markers`:
the closing token must be the real one, and the same words written by the model
must not count. If it proves useful, port it to `sf-q4-35b`.
