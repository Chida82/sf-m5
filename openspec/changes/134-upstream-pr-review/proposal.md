# Upstream pull requests on Mistral 5 never looked at here

## Why

On 2026-12-28 upstream had 21 open pull requests on Mistral 5 or on code it
uses with no trace in this repository. This change reads all of them, takes
the ones that help, and records why the others stay out, so that nobody has to
read them again.

## What changes

**Taken. The model computes the same bits.**

| PR | What it repairs | Check |
|---|---|---|
| #1437 | A streamed chat whose tool call does not parse ended with `stop` and no call. It now takes the retry a buffered request already had | 32 seeds on the Mini, streamed against buffered; 8 take the retry |
| #1446 | Appending the tool error dropped the images of the session and read the whole prompt again as text | By reading; no test |
| #1481 | `--prefix-file` closed every assistant turn twice | `--prompt-prefix-mistral5` |
| #1500 | `sf-m5-eval` spelled `</think>` as text, which used up the tokens kept for the answer | The new Mini case failed before (`...</th`) and passes now |
| #1469, first commit | Finding the largest logit | Sampler alone, 262,144 logits: 0.98 to 0.23 ms, same tokens. Its short list was already here |

**Taken by the owner's decision: it changes answers about images.**

- **#1452, image size and resampling** as `mistral-common` does them. Images
  are no longer bit-identical to ds4 until it takes the PR. The parity check
  has no images, so it does not see this.

**Its own change.** #1431, control tokens against text that only looks like
them: `136`.

**Not taken.**

| PR | Why |
|---|---|
| #1472 | Owner's decision, 2026-12-28: a client can steer this from its own message. It works (tasks 2.1), but both models then miscount the letters of a word they counted right while reasoning |
| #1434, #1461 | Already here in another form |
| #1471 | Already here: one write per checkpoint (`106`) |
| #1499 | Refuses SSD streaming and the disk KV cache; the service uses both |
| #1466 | Faster only beyond 256K tokens; saves 0.3 GB |
| #1493 | Tokenizing 256 KB takes 10 ms, reading them takes minutes |
| #1439 | Repairs values its author never saw in use; no speed gained in generation |
| #1447 | Resident models only, on top of #1426, which gained nothing here (`124`) |
| #1456 | Refuses SSD streaming and sampling |
| #1458 | Answers HTTP 400 where clients now get a reply |
| #1475 | Needs the half-precision KV cache, which changes the output bits (`124`) |
| #1462 | Steering for one-shot Nano runs only, a draft |
| #1423, #1427, #1428, #1492 | ROCm, CUDA or the converter |
| #1442, #1476 | DeepSeek V4.1 and Qwen4 |
| #1463 | A test for a kernel this repository has changed (`114`) |

`upstream/main` is 15 commits ahead of the last sync. They are mostly #1465,
already run here: its eviction rule changed nothing and its prefill was slower
than ours, 291 and 295 tokens/s against 337 and 333 (`124`). They come in with
the next sync.
