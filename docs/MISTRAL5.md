# Mistral 5 conversion notes

See [Models](MODELS.md#mistral-5) for the commands to convert and run
[Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
and [Flash](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview).
The measurements here apply to the December 2026 preview checkpoints.

For the smallest downloads we now recommend `nano-tq2` and
`flash-tq2`. They take exactly as much space as the IQ2_XXS and
Q2_K files measured here. See [upstream's trellis tests](https://github.com/antirez/ds4/blob/main/gguf-tools/ds41-fit/README.md)
for perplexity and agreement with MXFP4. The IQ2_XXS numbers below refer
to the original files.

## Where the bits matter

The experts have two matrices. The first projects a small input up to a
larger dimension. Then the model squares the positive activations and
projects them back down. An error in the first multiplication can get
amplified before the second one sees it.

On the first 256 tokens of the Redis sample, Nano scored 0.636 in log
perplexity with Mistral's MXFP4 experts. With IQ2_XXS up and Q2_K down
it scored 1.643. Restoring just the **down** matrix to MXFP4 barely
helped (1.610). Restoring just the **up** matrix got us back to 0.701.
This is why we added `mxfp4-q2_k`.

If we have to quantize both matrices, there is another way to help.
The inputs to the first matrix are strongly correlated. Rounding a few
weights in the same direction can give a large error in the dot product
even if each individual weight is close. During conversion we measure
the four strongest directions of the input and penalize errors along
them. For IQ2_XXS we adjust the scale of each group of 32 weights.
For Q2_K we adjust the individual two-bit codes. Both files still use the
ordinary GGUF formats. Nothing extra runs during inference.

## Calibrating the two-bit files

First convert the MXFP4 file. Put a few thousand tokens of typical input
in `sample.txt`. Keep the text you will use to test the result separate.
For Nano change `name`
and drop the two SSD options if the weights fit. Only the calibration
step of the Python converter needs NumPy.

```sh
name=NemoChonk-Flash-422B-A24B-Preview
mkdir -p "calibration/$name"
DS4_M5_CALIBRATE_DIR="calibration/$name" ./sf-m5 \
    --ssd-streaming --ssd-streaming-cache-experts 4096 \
    -m "gguf/$name-Q8_0-MXFP4.gguf" --ctx 8192 --prefill-chunk 2048 \
    --raw --prompt-file sample.txt -n 1

python3 gguf-tools/mistral5_convert.py --src "$name" --quant q8_0 \
    --expert-quant q2_k --calibration-dir "calibration/$name" \
    --out "gguf/$name-Q8_0-Q2_K.gguf"
```

For the original two-bit file use `--expert-quant iq2_xxs` and name the output
`$name-Q8_0-IQ2_XXS-Q2_K.gguf`. You can reuse the same traces for both.
A fresh prefill overwrites the previous traces. These are raw activations,
one `.act` file per routed block. Keep them private and remove them when
you are done. The MTP predictor does not run during ordinary prefill, so
its matrices use the requested formats without this correction.

## Files with vision

The sizes in the experiments below are for the language GGUF, including
MTP. The [release files](MODELS.md#mistral-5) also include the original
BF16 encoder, adding 3.11 GiB for Nano and 3.16 GiB for Flash. Pass
`--embed-vision` when converting from the checkpoint to make this layout.

The encoder starts at the next 64 KiB boundary after the last language
tensor. It has its own GGUF directory. This lets us keep the language
weights and the calibrated experts byte for byte and map the encoder
separately. The two encoders project to different widths, 3,072 for Nano
and 5,632 for Flash.

## Quality checks

The numbers are mean negative log probabilities in nats per token
(log perplexity). Lower is better. The baseline uses the original packed
experts and Q8_0 dense projections. We changed only the expert recipe
within each model. We used 7,521 tokens of documentation and C for
calibration, disjoint from the two code excerpts below.

| Nano | GiB | Redis | Agent code | Mistral continuations | Answers only |
| --- | ---: | ---: | ---: | ---: | ---: |
| MXFP4 | 51.38 | 0.3983 | 0.7992 | 0.3744 | 0.1542 |
| MXFP4 up, Q2_K down | 42.54 | 0.4342 | 0.8065 | 0.3883 | 0.1678 |
| Q2_K | 33.71 | 0.8116 | 0.8590 | 0.5900 | 0.2407 |
| Q2_K calibrated | 33.71 | 0.5714 | 0.8268 | 0.4472 | 0.2060 |
| IQ2_XXS up, Q2_K down | 30.65 | 0.8680 | 0.9138 | 0.7551 | 0.3252 |
| Same, calibrated | 30.65 | 0.6058 | 0.8307 | 0.4672 | 0.2076 |

| Flash | GiB | Redis | Agent code | Mistral continuations | Answers only |
| --- | ---: | ---: | ---: | ---: | ---: |
| MXFP4 | 223.16 | 0.1935 | 0.7310 | 0.3246 | 0.0578 |
| Q2_K calibrated | 144.24 | 0.3179 | 0.7517 | 0.3691 | 0.0614 |
| IQ2_XXS up, Q2_K down | 130.58 | 0.5362 | 0.8556 | 0.5059 | 0.1262 |
| Same, calibrated | 130.58 | 0.3480 | 0.7561 | 0.3751 | 0.0692 |

We scored the same target tokens on DGX Spark. The code samples start
with 32 tokens of context, leaving 2,016 targets from Redis and 867 from
`ds4_agent.c`. To reconstruct them, run the following in the DwarfStar
checkout with `REDIS` pointing at a Redis checkout containing that commit.

```sh
model=gguf/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf
git -C "$REDIS" show 6a5fee67583480de1fec323649f43fd000001b49:src/t_zset.c |
    dd bs=1 skip=30612 count=6986 >redis.txt
git show 94b1ca84:ds4_agent.c | dd bs=1 skip=379202 count=3426 >agent.txt
./sf-m5 --ctx 4096 -m "$model" --perplexity-file redis.txt
./sf-m5 --ctx 4096 -m "$model" --perplexity-file agent.txt
```

For Nano we used `--perplexity-file`. For Flash we scored all rows in a
batched prefill with a 4,096-expert SSD cache. The two paths can differ
slightly because the GPU uses different matrix kernels for a batch and
a single token. Compare recipes within a table.

We also asked Mistral via OpenRouter for nine completions per model at
low reasoning effort, including code, translation, arithmetic and a lookup
in a 1,828-token prompt. We replayed the same completions locally with each
file. The full continuation includes reasoning, delimiters and EOS (844
targets for Nano and 759 for Flash). The last column isolates the visible
answer (157 and 140 targets). The endpoint declined requests for log
probabilities, so these numbers measure the local probability of the
provider's text. A handful of answers is too small to rank models.

## Prompt processing

The old code had a funny property. If you asked for a million tokens
of context, even a short prompt would be read 64 tokens at a time.
The attention index needed a temporary matrix with one row per token
in the batch and one column per position in the context. Now we fill
that matrix a few rows at a time. Each query can still look at the whole
prefix. We select the same number of keys as before.

By default we process up to 2,048 tokens at a time with the model in
memory and 4,096 with SSD streaming. You can change this with
`--prefill-chunk`. On a single GPU we try smaller batches if the default
allocation fails. The context and the expert cache stay the same. An
explicit batch size disables this retry.

Big batches are particularly useful with the SSD. Once we read an expert
we can use it for all the tokens in the batch that need it. We also keep
in memory the experts used most lately, for the next batch and the next
messages of a chat.
On a Mac we read directly into the GPU buffers.

Here is what changed on Nano with MXFP4 experts in memory. We used the
same Redis source files, GGUF and 131,072-token context allocation on
a 128 GB M5 Max. Each cell gives tokens per second before and
after the prefill changes. The old version is commit `7b66cc36`. We let
both versions pick their defaults. These are individual runs, so small
differences, especially on the first few tokens, can be timing noise.

| Tokens read | M5 Max, Metal |
| ---: | ---: |
| 32 | 165 → 215 |
| 64 | 187 → 265 |
| 128 | 213 → 344 |
| 256 | 234 → 446 |
| 512 | 252 → 583 |
| 1,024 | 261 → 751 |
| 2,048 | 263 → 909 |
| 4,096 | 262 → 1,026 |
| 8,192 | 259 → 1,103 |
| 16,384 | 256 → 1,122 |
| 32,768 | 249 → 1,109 |
| 65,536 | 237 → 1,070 |

We started with 32 tokens, doubled the prefix at each step and kept
the session alive. The table gives the average rate **from the start**
up to each point, excluding model loading. To get it, add up the times
for the individual steps. The rate printed by `sf-m5-bench` on each line
is just for the new tokens. A single 2,048-token prompt will usually
run faster than getting to 2,048 in seven small steps.

```sh
rev=ad0a9df77a2ccf3fdf309dcdd1b54cf350fcbe3c
git -C "$REDIS" show "$rev":src/t_zset.c "$rev":src/db.c "$rev":src/dict.c \
    "$rev":src/networking.c "$rev":src/rdb.c "$rev":src/aof.c "$rev":src/server.c >code.txt
./sf-m5-bench --metal -m gguf/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf \
    --prompt-file code.txt --ctx-start 32 --step-mul 2 --ctx-max 65536 \
    --ctx-alloc 131072 --gen-tokens 0
```

A common case for the agent is adding a small tool reply to a long
conversation. We also started with 8,192 tokens in one go and added
128 tokens eight times. We timed the initial prompt and the additions
separately. To repeat this, set `--ctx-start 8192` and `--ctx-max 9216`,
and replace `--step-mul 2` with `--step-incr 128` in the command above.

| Nano MXFP4 | M5 Max |
| --- | ---: |
| Initial 8,192 tokens | 260 → 1,187 |
| 128 tokens at a time | 242 → 610 |

We tried longer prompts too. With a million tokens of context allocated
and starting with a 32K prompt, the M5 Max averaged 777 tokens/s over
524,288 tokens.

### Flash with SSD streaming

This first comparison predates the [read-ahead and direct I/O
changes](#ssd-streaming-on-nano-and-flash).

This is the calibrated IQ2_XXS up, Q2_K down file. We started each
run with an empty expert cache, allocated 32K of context and doubled
the prefix from 256 tokens. The input was Redis and agent code. We
cached 11,983 experts (72 GiB). The rates include all the
steps up to the indicated length.

| Backend | 256 tokens | 1,024 tokens | 2,048 tokens | 4,096 tokens |
| --- | ---: | ---: | ---: | ---: |
| Metal | 31.7 → 40.1 | 58.7 → 99.4 | 68.9 → 146.5 | 73.5 → 190.1 |

We started from scratch with 4,096 tokens, then added 4,096 and
8,192 tokens of the Redis source used for Nano. Over all 16,384 tokens
we got 259 tokens/s on the M5 Max.

### Did the answers change?

We changed batch sizes and the order in which the GPU adds numbers.
That can change the logits. We scored the same 3,727 target tokens on
Nano, including the nine provider completions above and two samples of
code. These are batched log perplexities in nats per token. Lower is
better.

| Nano MXFP4 | Before | After |
| --- | ---: | ---: |
| Metal | 0.48699 | 0.48683 |

The most likely next token agreed at all 36 checkpoints in the Nano
table. On the Mac we also read 65,536 tokens of the same source, then
scored the next 2,048 one at a time. Log perplexity went from 0.05299
to 0.05292.

For Flash we checked both code samples and one 224-token provider
continuation. We also replayed the other eight continuations on the Mac
with IQ2. Each row compares exactly the same targets on both builds.

| Flash | Targets | Before | After |
| --- | ---: | ---: | ---: |
| Metal, IQ2_XXS up and Q2_K down | 3,642 | 0.44983 | 0.45050 |

The small differences go in both directions. These tests can catch a
broken kernel but can't establish that two builds will always give the
same answer.

## Generating text with Nano

The 51.38 GiB MXFP4 file includes the predictor. Add `--mtp` to use it
and `--mtp-timing` to see how often it guessed the next token. You can try
it on the first 256 tokens of the Redis sample above.

```sh
head -c 921 redis.txt >short.txt
./sf-m5 --metal --ctx 16384 -m "$model" --raw --prompt-file short.txt \
    --temp 0 -n 256 --mtp --mtp-timing
```

We used one 128 GB machine at a time with the whole model in memory.
These are generation speeds in tokens per second. Each pair is ordinary
decode followed by MTP. The first pair is the same code test on
`9c69517f`, before the decode changes.

| Machine | Code, before | Code, now | Story, now | Long code, now |
| --- | ---: | ---: | ---: | ---: |
| M5 Max, 40 GPU cores | 55.2 / 67.0 | 69.5 / 83.3 | 69.6 / 77.5 | 65.6 / 79.5 |

These are individual runs. Repeating the two code tests on the Mac
gave 68.2 / 79.0 on the short prompt and 66.4 / 81.7 on the long one.
To measure the last small change on Metal we alternated 12 pairs of
96-token runs in the same process. Launching two projections together
won all 12 comparisons, going from a median of 68.43 to 69.25 tokens/s.

The story was a 256-token reply to a writing prompt with `--think-low`.
For long code we generated 192 tokens after the first 30,916 bytes
(8,856 tokens) of `src/t_zset.c` at Redis commit
`ad0a9df77a2ccf3fdf309dcdd1b54cf350fcbe3c`. On this prompt we started
at 51.7 / 66.0 on the Mac.

### How close are we to the memory limit?

Counting one embedding row, the full vocabulary output and ten of the
512 routed experts per MoE layer gives 5.53 GB of weights per token.
Dividing peak bandwidth by that number gives an optimistic limit for
ordinary decode. We also timed the GPU reading a 2 GiB buffer, taking
the median of nine runs. The last column divides the weight traffic
implied by the short code test by that measured read rate.

| GPU | Rated GB/s | Measured GB/s | Peak tokens/s | At measured GB/s | Weight traffic |
| --- | ---: | ---: | ---: | ---: | ---: |
| [M5 Max](https://support.apple.com/en-tm/148302) | 614 | 540 | 111 | 98 | 71% |

These estimates leave out activations, recurrent state, the KV cache,
unpacking, synchronization and time spent doing arithmetic. The GPU can
also reuse data in cache. MTP has a different limit. The two rows can
share dense weights but can select different experts. The predictor
itself reads about 122 MB of weights plus another pass over the 856 MB
vocabulary matrix.

### Checking decode quality

We replayed the same 3,727 targets as in the prefill test, scoring each
token separately. We also asked the model to predict the next 1,536
tokens of DwarfStar's own source after 8,192 tokens of context. That
sample starts at line 74575 of `ds4.c` in `9c69517f`. Each pair below
is log perplexity before and after the changes.

| Backend | Code and Mistral continuations | Long DwarfStar sample |
| --- | ---: | ---: |
| Metal | 0.486805 / 0.486803 | 0.250421 / 0.250422 |

We scored another 1,024 tokens after 8,192 tokens of Redis. Nano knew
this passage almost by heart, getting at least 1,023 tokens right in
each run. Across all 6,287 tokens, log perplexity went from 0.350137
to 0.350137 on Metal.

The top choice stayed the same for every one of the 844
tokens from Mistral. It agreed with 146 of the 157 visible answer tokens
before and after the changes. Changing the order of the attention sum
can change later predictions. The new build gave
byte-identical output with and without MTP on all three prompts, an
8,095-token lookup and a 128-token sample with temperature 0.65, top-p
0.95 and seed 1369.

## SSD streaming on Nano and Flash

Use `--ssd-streaming` on Metal. With these models we
know which experts a layer needs before we run its mixer. This gives us
time to fetch the missing weights while the GPU runs the mixer and the
shared expert.

We can start even earlier. During prefill we run the *next* router on
up to 256 rows of the current residual. We use its own normalization
and weights. On the M5 Max, reading 2,048 tokens with Flash, we started
7,433 expert reads this way. The model ended up using 7,232 of them.
Once we have the actual input to that layer we run its router again,
cancel the reads we haven't started and fetch anything we missed.

On Metal the SSD can write straight into cache slots the GPU isn't
using.

Guessing was much less useful when generating one token at a time.
This child does it there too, later in the layer: the next router runs on a
copy of the residual that already has the mixer and the shared expert, and up
to eight likely misses are read while the GPU runs the routed experts. About
three in four turn out to be needed.

We start computing the experts we already have while the missing ones are
read, in pieces of 1 MiB from a single queue. Once all the up matrices
arrive we can run the remaining up projections while the SSD is still
reading the last down matrix. The same queue can feed a second drive
([A second drive](SSD_STREAMING.md#a-second-drive)). We add the results in the original router order.
Launching each expert separately as soon as it arrived gave us about
the same speed as these two groups.

### How much did this help?

We used Flash with calibrated IQ2_XXS up and Q2_K down (10,240 slots,
61.5 GiB) and Nano with its original MXFP4 experts (12,000 slots,
37.4 GiB). Each prompt started with an empty expert cache and 8,192
tokens of context allocated. We used the Redis sample above, cloning
the GGUF on APFS between runs. For decode we took the 256-token prompt, fed in the next
32 tokens of code and timed 48 greedy tokens with MTP off.

These are individual runs in tokens/s. We started from `709b8344`
and measured again at `51bef0dc`. For the 32-token column we included
the later changes for short prompts through `76e96f2b`.

| Model | GPU | 32 prefill | 256 prefill | 2,048 prefill | Decode |
| --- | --- | ---: | ---: | ---: | ---: |
| Flash | M5 Max | 10.4 → 11.5 | 40.1 → 50.2 | 169 → 234 | 17.8 → 18.4 |
| Nano | M5 Max | 19.6 → 21.4 | 86.6 → 104 | 431 → 614 | 47.3 → 49.4 |

Looking ahead on a short addition to an existing chat can cost more
than it saves. On the M5 Max, forcing it on for a 32-token follow-up
with Flash slowed us down from 79 to 73 tokens/s. On one GPU with
room for at least two layers of experts, we start looking ahead at
8 tokens with an empty cache, 64 once it has warmed up, and 512 if
the warm cache can retain at least three quarters of each layer.

To see what the SSD is doing, set `DS4_M5_PROFILE=1`. At session close
`prefetched` counts the expert reads we started ahead of time and
`useful` counts those the next layer actually used. A useful prediction
counts as a hit. The hit rate includes repeated uses of the same expert
by different tokens, so it can be very high even when we read many
gigabytes.

### Checking the streaming path

We used the first 256 tokens of the Redis sample above to check the
CLI. It uses the first 32 as context and scores the following 224. For
example, to repeat the Nano run, use the same `model` and
`redis.txt` as in [Quality checks](#quality-checks).

```sh
./sf-m5 --ctx 8192 -m "$model" --ssd-streaming \
    --ssd-streaming-cache-experts 12000 --perplexity-file redis.txt -n 224
```

The old and new binaries printed the same log perplexity to nine
decimal places.

| GPU | Flash | Nano |
| --- | ---: | ---: |
| M5 Max | 0.375567163 | 0.637781545 |

The scores matched when we replayed one recorded
Mistral continuation per model, including reasoning (224 targets for
Flash, 157 for Nano). On the Macs we checked all nine prompts, including
the 1,828-token lookup. All 759 Flash and 844 Nano token scores and
top choices matched the old build.

In a separate test we processed 256 tokens of Redis in one batch, then
scored the next 192 one at a time. We got the same top token at every
position. Log perplexity was identical.

To check the cache independently, `make test-mistral5` includes a
small model with four MoE layers and room for just two. It compares all
the logits with a resident run across three prompt chunks and a final
single token.

## Simulating a smaller Mac

We made this comparison **before the decode optimizations above** to
see what happens when we reduce the expert cache. The 128 GB M5 Max
used a 32K context and read each prompt in one batch. We generated
160 tokens greedily, with vision and MTP off. Memory is what DwarfStar
planned to allocate. Speeds are in tokens per second.

| Nano | Memory | 256 prefill | Decode | 2,048 prefill | Decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| MXFP4 in memory | 52.96 GiB | 773 | 55.3 | 1,250 | 52.6 |
| MXFP4 up, Q2_K down in memory | 44.12 GiB | 785 | 55.5 | 1,260 | 52.7 |
| MXFP4, 12,000 experts cached | 44.78 GiB | 82 | 40.4 | 429 | 40.0 |

For the last row we limited the cache on the 128 GB Mac to see how
much quality we could keep at about the memory cost of the mixed file.
We made a fresh APFS clone for each run. The disk read about 32 GB
and 39 GB respectively. A real 64 GB Mac may behave differently under
memory pressure. To try the same cache size add
`--ssd-streaming --ssd-streaming-cache-experts 12000`.

## Checks for implementation errors

* We compared 40,756 token IDs from code, multilingual text and Unicode
  edge cases with Mistral's Tekken tokenizer. All matched. We also checked
  the low, high and max chat settings against `mistral-common`.
* We independently decoded both matrices of five experts per model
  scattered across the layers. All 141,557,760 sampled MXFP4 values
  matched the checkpoint. Re-encoding the same samples with the CPU
  quantizer also matched the initial two-bit conversion byte for byte.
* We used an accelerated conversion for the big files and repeated the
  calibration with the portable converter on four up matrices per model
  in both formats. The two builds differed in 182 of 33,177,600 bytes.
  Floating-point rounding can change a quantization decision.
* On real Nano IQ2 weights, CPU and Metal agreed on the top token
  at 16 consecutive positions. With the same batch size, switching SSD
  streaming on or off gave identical GPU logits on these positions.
* The HTTP server completed a tool call, accepted the result and used it in
  the answer, with streaming on and off.
* We ran both full models on Metal, using SSD streaming
  for Flash. With their own BF16 vision encoders, both models read the
  word and four digits in the image fixture.
* Run `python3 tests/test_mistral5_parity.py` for the small offline tests.
  They cover the converter, both router conventions, attention, the SSD
  cache, snapshot restore, MTP, vision and two-rank execution on supported
  backends. They do not download the full models.
