# sf-m5

`sf-m5` is a specialized fork of [ds4 / DwarfStar](https://github.com/antirez/ds4)
by Salvatore Sanfilippo and contributors, reduced to **Mistral 5 Nano and
Flash** on **Apple Metal**. The upstream commit this fork sits on is not
written here: ask git, which cannot go stale --
`git describe --tags --match 'sync-*' --abbrev=0` for the last sync, or
`git merge-base HEAD upstream/main` for the base itself.
Everything that works here works because of ds4, llama.cpp and GGML; see
`LICENSE` and the acknowledgements below.

The code is self-contained and deliberately narrow, not a general GGUF runner:
it loads the Mistral 5 GGUF files listed below and refuses anything whose
`general.architecture` is not `mistral5`.

We test things in integration: model loading, prompt rendering, tool calls,
KV state, vision and the HTTP server are built and tested together. The
repository also includes tools and data for quality and speed measurement.

> **Use at your own risk.** This project is provided as is, without warranty
> of any kind (see `LICENSE`). Whoever builds, runs or changes it does so at
> their own risk and is solely responsible for the consequences.

## Why this fork exists

ds4 is built around a few models rather than as a general GGUF runner, and it
is meant to be read and changed with a coding agent: a working template to
adapt to your model and hardware, not a product that covers every setup. This
fork pushes both ideas to the end: one model family, one backend, and nothing
else in the tree. Code for other models, other GPU backends and the bundled
agent is deleted, not hidden behind flags. At the merge-base upstream tracks
3,560 files and about 357,000 lines of C, Objective-C and Metal; this tree
tracks 379 files, 127 of them notes on past changes in `openspec/`, and about
225,000 lines. The result is a source tree small
enough that a person, or an LLM, can load it and see how Mistral 5 actually
runs, which makes it cheap to try an idea, measure it and keep or drop it.

Metal is the only GPU backend because the only hardware this fork is developed
and tested on is an Apple M5 Max.

The work on Nano went into its decode, its built-in MTP draft, its prefill and
its speed at long context. Flash shares every kernel with Nano, so it inherits
whatever helps a shared kernel; its own work went into SSD streaming: which
weights to read, when, and which to keep in RAM. None of it changed what the
model writes: every speed-up keeps the output bit for bit identical (see "Speed
without changing the output" below).

## Speed

> **Hardware.** Every performance number in this repository was measured on
> one machine: an Apple **M5 Max with 128 GB** of unified memory, with the
> GGUFs on its internal SSD. Other Macs will give different absolute numbers.

Both models have Q8_0 dense weights and MXFP4 routed experts. Nano is `nano-best`
and stays in RAM. Flash is `flash-live`: it does not fit in 128 GB, so it runs with
`--ssd-streaming` and the automatic expert cache, 72-73 GiB here.

### Nano, against ds4

Same GGUF, same flags, upstream's own bench and CLI:

| tokens/s | ds4 `f2593ef` | sf `0a0363c` | sf vs ds4 |
|---|---:|---:|---:|
| prefill, first 2,048 tokens | 1,490 | 1,704 | +14% |
| prefill, +2,048 to context 4,096 | 1,444 | 1,634 | +13% |
| prefill, +4,096 to context 8,192 | 1,438 | 1,595 | +11% |
| prefill, +8,192 to context 16,384 | 1,379 | 1,515 | +10% |
| prefill, +16,384 to context 32,768 | 1,316 | 1,455 | +11% |
| prefill of a 119,385-token prompt | 1,235 | 1,366 | +11% |
| answer after a 1,843-token prompt | 67.4 | 78.7 | +17% |
| answer after 7,346 tokens | 66.7 | 76.0 | +14% |
| the same with `--mtp` | 77.5 | 95.2 | +23% |
| answer after 29,599 tokens | 65.8 | 74.4 | +13% |
| answer after 60,080 tokens | 65.3 | 74.2 | +14% |
| answer after 119,385 tokens | 63.0 | 71.5 | +13% |
| the same with `--mtp` | 70.4 | 85.0 | +21% |
| short question, code | 69.8 | 80.5 | +15% |
| the same with `--mtp` | 82.5 | 102.1 | +24% |
| short question, prose | 69.9 | 80.6 | +15% |
| the same with `--mtp` | 84.1 | 102.2 | +22% |

Where it comes from (numbers in brackets are changes in
`openspec/changes/archive`):
- **Answers, +13 to +17%.** Fewer launches and fewer passes over memory per token: the q, k
  and v convolutions of the gated delta layers in one launch, the MoE shortcut and the
  mixer residual read in one launch, the residual read with 1024 threads (`94`), the
  command buffer committed every fourth layer, the expert weights multiplied four rows
  at a time (`116`), and a cheaper sampler. Below 2048 tokens the unused queries of the
  sparse attention index are skipped (`96`).
- **Answers with `--mtp`, +21 to +24%.** On top of that, the draft scores only the first
  131072 vocabulary rows for its argmax, and the MTP predictor cache is filled during
  prefill instead of after it.
- **Prefill, +10 to +14%.** The routed experts build their operands in SIMD-group registers,
  attention reads each K/V row once for four heads (`86`), and the MoE router is read
  once for 64 tokens instead of once per token (`70`).
- **Long context.** The sparse attention index scores every past token for each new one:
  scoring and top-k use the whole GPU (`88`).

### Flash, against ds4

Same model, same flags, one drive. ds4 reads the whole GGUF, `flash-best`. This child
reads `flash-live`, the same model without the weights that cannot matter, which ds4 does
not read. In this table both write the same text:

| tokens/s | ds4 `f2593ef` | sf `0a0363c` | sf vs ds4 |
|---|---:|---:|---:|
| prefill, first 2,048 tokens | 191.0 | 200.9 | +5% |
| prefill, +2,048 to context 4,096 | 293.7 | 401.3 | +37% |
| prefill, +4,096 to context 8,192 | 327.9 | 389.2 | +19% |
| prefill, +8,192 to context 16,384 | 329.8 | 375.4 | +14% |
| prefill, +16,384 to context 32,768 | 323.2 | 371.1 | +15% |
| answer after a 1,843-token prompt | 14.9 | 21.0 | +41% |
| answer after 7,346 tokens | 14.7 | 20.5 | +39% |
| short question, code | 13.9 | 18.8 | +35% |
| the same with `--mtp` | 14.0 | 22.7 | +62% |
| short question, prose | 14.2 | 19.0 | +34% |
| the same with `--mtp` | 14.5 | 23.5 | +62% |

A chat on the server (`--mtp`, 70 GB of experts, a 32K context): eight messages, answers
of 64 tokens. The speed of a message counts everything up to the first token of the
answer:

| tokens/s | ds4 `f2593ef` | sf `0a0363c` | sf vs ds4 |
|---|---:|---:|---:|
| first message, 2,077 tokens, RAM empty | 169.5 | 183.0 | +8% |
| messages of 255 to 277 tokens | 62.2 | 134.3 | +116% |
| messages of 539 to 557 tokens | 102.2 | 192.6 | +88% |
| messages of 1,063 to 2,077 tokens | 187.5 | 306.0 | +63% |
| answers | 13.0 | 28.1 | +116% |

Here the first two answers are the same, then some words change. The two programs guess
different words with `--mtp`, and a wrong guess at the end of an answer can change the
last bits of the numbers from which the next message starts, in ds4 too. When we forced
the same wrong guess, each program gave the numbers of the other, bit for bit.

One thing is slower: with the RAM empty, the first word of the answer to a short question
comes after 4.9-5.2 s, in ds4 after 4.7-4.9.

Where it comes from, with what each change gave when it was made:
- **A file without the weights that cannot matter** (`118`, `128`, `130`). One expert in
  four has many weights that are zero, or are later multiplied by zero. In `flash-live`
  they are not there: they are neither read, nor kept, nor computed. The rows of `up`
  (`118`): answers +7 to +10%, follow-up turns +12 to +17%. The columns of `down` too
  (`128`): another +7 to +8% and +11 to +17%.
- **The experts used most stay in RAM** (`139`). When the RAM is full, the expert to
  forget is the one used least in a window that fades, over all the messages and answers
  of a chat.
- **Reads from one queue, without the file cache of macOS** (`138`). macOS kept a second
  copy of what the engine read, in RAM it then had to free. With a small expert cache the
  reads still use it. `138` and `139` together, on the server in a warm chat: messages
  of 255 to 277 tokens +81%, of 539 to 557 +61%, answers +42%.
- **Reading ahead** (`120`). While the GPU runs a layer, the experts the next one will
  probably choose are already being read: answers +6 to +15%.
- **Experts used as they arrive** (`110`, `112`). The GPU starts from the experts already
  in RAM, also when it checks an MTP draft: follow-up turns +3 to +20%. Here `--mtp`
  makes an answer 21 to 24% faster, in ds4 1 to 2%.
- **Larger default cache** (`108`). 11 GiB kept aside for a prefill path that Mistral 5
  does not use now hold experts: answers +9 to +13%.
- **Prompts.** The kernels of Nano's prefill. When a prompt adds 8192 tokens or more, two
  chunks run at each layer before the next one, so fewer experts are read twice (`92`).
  While the CPU waits for the router, the GPU keeps working (`90`).

### Flash, with a second drive

With a copy of `flash-live` on an external SSD the experts are read from both drives
(`--ssd-streaming-copy`, `docs/SSD_STREAMING.md`, "A second drive"). The internal SSD
alone gives 13.8 GB/s, with a PCIe 5 SSD in a Thunderbolt 5 case 20.2. The output is the
same bit for bit.

| tokens/s | sf `0a0363c`, one drive | sf `0a0363c`, two drives | |
|---|---:|---:|---:|
| prefill, first 2,048 tokens | 200.7 | 275.5 | +37% |
| prefill, +2,048 to context 4,096 | 390.6 | 378.3 | -3% |
| prefill, +4,096 to context 8,192 | 382.8 | 385.7 | +1% |
| prefill, +8,192 to context 16,384 | 376.1 | 379.8 | +1% |
| prefill, +16,384 to context 32,768 | 368.8 | 372.5 | +1% |
| answer after a 1,843-token prompt | 20.7 | 21.6 | +4% |
| answer after 7,346 tokens | 20.1 | 20.6 | +2% |
| short question, code | 18.5 | 20.4 | +10% |
| the same with `--mtp` | 22.3 | 25.1 | +13% |
| short question, prose | 18.6 | 20.4 | +10% |
| the same with `--mtp` | 23.3 | 26.2 | +12% |

The same chat on the server:

| tokens/s | sf `0a0363c`, one drive | sf `0a0363c`, two drives | |
|---|---:|---:|---:|
| first message, 2,077 tokens, RAM empty | 183.0 | 241.5 | +32% |
| messages of 255 to 277 tokens | 133.8 | 181.0 | +35% |
| messages of 539 to 557 tokens | 190.9 | 251.5 | +32% |
| messages of 1,063 to 2,077 tokens | 289.4 | 314.8 | +9% |
| answers | 27.9 | 29.9 | +7% |

The second drive counts while the experts are not in RAM yet: the first message, short
messages, an answer on a new subject. With the RAM empty, the first word of the answer to
a short question comes after 3.7-3.8 s instead of 4.6-4.9. Long prompts gain nothing,
because there the GPU sets the pace. The `m5-flash` service reads from one drive.

### Memory for the context

The attention caches start at 8192 tokens, double when the conversation needs
it and shrink when a new one starts (`98`). With `--ctx 262144`, Nano's process
memory after a 1500-token prompt, model not included, went from 6.65 to 1.20
GiB. A conversation that fills the context still needs all of it.

Each doubling copies the caches once. The token that crosses 65536 took about
0.2 s and the one that crosses 131072 about 0.3 s; the other tokens are not
affected. The decode rows above do not cross a doubling.

### How it was measured

On 2026-12-28, this child at `0a0363c` and ds4 at the merge-base `f2593ef`, both
built with `make`. `speed-bench/readme-20261228/measure.sh` has every command:
- The prefill rows up to 32768 use the bench (`ds4-bench`, `sf-m5-bench`) on
  *I Promessi Sposi*, with frontiers from 2048 to 32768 doubling and
  `--gen-tokens 0`. Each row is the speed of the tokens added since the
  previous frontier.
- The answer rows use the CLI (`--nothink --temp 0 -n 256 --ctx 40960`, and
  `--ctx 140000` for the two longest prompts): the first 6.8, 27, 108, 219 and
  438 KB of the same text as prompts, and two short questions, an LRU cache in C
  for code and a B-tree explanation for prose. The rows give the CLI's own
  speed. The 119,385-token prefill row comes from the same runs.
- For Flash, ds4 ran on a file made by `whole.py` from `flash-live`: the size and
  the layout of `flash-best`, zeros where `flash-live` leaves weights out.
- macOS keeps in RAM a part of the files that a program reads. It was emptied before
  every run of Flash against ds4 and before every chat.
- Runs alternate: ds4, sf, sf, ds4, and one drive, two, two, one. The two drives
  are another series: its one-drive column can differ from the one next to ds4.
  Every row is the mean of two runs, except those of the prompts of 60,080
  and 119,385 tokens, which have one run per program. The two runs agreed within
  4% on every prefill row and within 5% on every answer row.
- The chat is `speed-bench/readme-20261228/chat.py`, in the same order; its runs
  agreed within 14%.
- `fanboost` was running with its thermal protection active, so the fans go
  to full speed above 85 °C and back to Apple's curve below 75 °C, as in the
  other StarForge children. Runs followed each other with no cool-down; after
  the first of a series, each started with the chip at 60-100 °C.
- The text of every CLI run is identical: between ds4 and this child, with and
  without `--mtp`, with one drive and with two. The chat is identical in every run
  of the same program, with one drive and with two.

The scripts, the bench CSVs, the summary and the starting temperatures are in
`speed-bench/readme-20261228`. The two runs that timed the doublings of the context
are in `speed-bench/readme-20261224/first-token-pause`. `docs/PERFORMANCE.md` gives
the bench commands.

## Speed without changing the output

**Every performance change so far has left the model's output bit for bit
identical.** No precision is traded for speed: no lower-precision KV cache, no
approximate kernel, no route that changes a single logit.

Three bug fixes and a safety net are the exceptions.

- **Images** (`82-vision-f32-tiles`, `134-upstream-pr-review`): the image
  encoder multiplies in F32, because a 16-bit float overflowed on some
  screenshots and the image was refused. Large images are resized as Mistral's
  own code does, which reads small text better. An answer about an image can
  differ from ds4's.
- **Server requests that spell a control token**, such as `[INST]` in a file
  (`136-literal-control-markers`): the model now reads them as words, where ds4
  takes them as commands. Every other text prompt is unchanged.
- **A reasoning stuck in a loop** (`137-thinking-loops`): the server closes it
  and lets the model answer. ds4's server goes on until the output limit.

| Path | Guarantee |
|---|---|
| Prefill and decode | logits **byte-identical** to the build before each step, on prose and code prompts at frontiers up to 32768, plus greedy logprobs plain, with `--mtp` and with an image |
| Against upstream ds4 | greedy output **token-identical** to ds4 at the merge-base (every CLI run above). In a chat with `--mtp` some words can differ, for the reason given under the chat table of Flash |

**How it is checked.** Every change goes through:
- `make test`, whose output must name the tests that ran, and
  `ds4_test --metal-kernels`, where each optimized kernel is compared with
  the path it replaces (the router tile, for example, must match the
  one-token matvec byte for byte at Nano's and Flash's widths);
- the model-backed gate: prefill logits dumped at every frontier
  (`sf-m5-bench --dump-frontier-logits-dir`) and greedy logprobs
  (`sf-m5 --dump-logprobs`) compared byte for byte with the previous build;
- an A B B A timing run, kept only when the target gains and no other metric
  loses;
- the StarForge parity oracle (`tools/parity-check.sh sf-m5`) against
  upstream ds4 at the merge-base.

## Scope

Two models, one code path: Mistral 5 Nano (95B parameters, 7B active) and
Mistral 5 Flash (422B, 24B active) share the `mistral5` architecture and
every kernel; they differ only in shape numbers. One process serves one of
them. The CPU implementation remains for reference and tests. Vision, built-in
MTP, the HTTP server, the disk KV cache, SSD streaming and the inherited
TP/RDMA/pipeline plumbing are kept. There is no bundled agent binary; connect
an external client to the server (`docs/CLIENTS.md`). Other architectures are
refused at load time.

## Build

```sh
make            # sf-m5, sf-m5-server, sf-m5-bench, sf-m5-eval
make test       # model-less tests, seconds
make cpu        # CPU-reference binaries under their own names (sf-m5-cpu*)
```

## Models

GGUFs live once in the shared Hugging Face cache; `download.sh` runs
`hf download`, links the file under `gguf/` and verifies its SHA-256. It never
copies a GGUF into the repository.

```sh
./download.sh                 # list the files
./download.sh nano-best       # 54.49 GiB, also links ./mistral5.gguf (the default -m)
./download.sh flash-live      # 197.43 GiB, for sf-m5 only, with --ssd-streaming
./download.sh flash-best      # 226.32 GiB, antirez's original
./download.sh flash-balanced  # 147.41 GiB
```

| Component | Experts | Size |
|---|---|---:|
| `nano-best` | MXFP4 | 54.49 GiB |
| `nano-balanced` | MXFP4 up, Q2_K down | 45.66 GiB |
| `nano-compact` | Q2_K | 36.82 GiB |
| `nano-smallest` | IQ2_XXS up, Q2_K down | 33.76 GiB |
| `flash-live` | MXFP4, without the weights that cannot matter | 197.43 GiB |
| `flash-best` | MXFP4 | 226.32 GiB |
| `flash-balanced` | calibrated Q2_K | 147.41 GiB |
| `flash-smallest` | IQ2_XXS up, Q2_K down | 133.75 GiB |

Every file carries the MTP layer and the BF16 vision encoder.

## Running

```sh
./sf-m5 -p "Explain the CAP theorem in three sentences."
./sf-m5 --mtp -p "..."                      # built-in MTP speculative decoding
./sf-m5 -m gguf/NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4-live.gguf \
        --ssd-streaming -p "..."            # Flash on a 128 GB Mac
./sf-m5-server --ctx 262144 --mtp           # OpenAI/Anthropic-compatible server, port 8006
```

Flash does not fit in 128 GB of RAM: `--ssd-streaming` keeps the dense
weights resident and reads routed experts from the SSD into a GPU cache
(about 70 GiB by default on a 128 GB Mac with `--ctx 131072`;
`--ssd-streaming-cache-experts` changes it). `docs/SSD_STREAMING.md` and `docs/MISTRAL5.md` explain the
mechanism. `flash-live` is `flash-best` without the expert weights that cannot
matter: same output, about 18% faster (`docs/SSD_STREAMING.md`, "Flash without its
dead expert weights").

## Vision

Images go through the encoder built into the GGUF:

```sh
./sf-m5 --image photo.png -p "Describe this image."
```

`--vision FILE` overrides the built-in encoder.

Reading an image takes the same time on Nano and Flash, before the model starts
on the prompt (M5 Max):

| Image | Tokens | Time |
|---|---:|---:|
| 800x600 | 609 | 1.3 s |
| 1600x1000 | 1,870 | 7 s |
| 2000x1500 | 2,255 | 10.5 s |

On the server, a chat that is answering waits while another one's image is read.

## Directional steering

The steering options (`--dir-steering-file`, `--dir-steering-ffn`,
`--dir-steering-attn`, `/steer`, `dir-steering/`) are kept, as in every
StarForge child, but the Mistral 5 Metal graph does not apply them: a vector
file is accepted and the output is unchanged. The steering hooks live in the
DeepSeek V4 graph, which Mistral never runs; this is upstream's behaviour,
not a cut made here.

What steers Nano is a profile. The CLI and the eval apply it to every prompt:

```sh
./sf-m5 -m gguf/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf \
  --steering-profile sf-m5-nano-xylolabs -p "..."
```

The server loads it switched off, and a request turns it on with a model id that
ends in `-steering`, such as `mistral-5-nano-steering`
(`docs/SERVER.md`, "Steering per request"). The profile makes Nano refuse less,
costs 3 to 4% of the generation speed, and works with MTP. How it is made:
`com-steering/README.md`.

## Serving (sfctl)

`sfctl/` runs the server as an on-demand launchd service on port 8914 with two
variants, one at a time: `m5-nano` and `m5-flash`, both with MTP. On `m5-nano` a
request chooses steering with its model id; `sfctl info m5-nano` lists the ids and
prints examples. See `sfctl/README.md`.

## Development and verification

`AGENTS.md` is the entry point for work in this tree. Every change passes
`make test` (the output must name the tests that ran), then the model-backed
gate: greedy output of Nano, plain and with `--mtp`, and an image prompt must
stay byte-identical to upstream at the merge-base, at the same speed. The
StarForge orchestrator runs the same comparison as `tools/parity-check.sh sf-m5`.

## Acknowledgements to llama.cpp and GGML

`ds4.c` does not link against GGML, but it **exists thanks to the path opened by the
llama.cpp project and the kernels, quantization formats, GGUF ecosystem, and hard-won
engineering knowledge developed there**.
We are thankful and indebted to [`llama.cpp`](https://github.com/ggml-org/llama.cpp)
and its contributors. Their implementation, kernels, tests, and design choices were
an essential reference while building this DeepSeek V4 specific inference path.
Some source-level pieces are retained or adapted here under the MIT license: GGUF
quant layouts and tables, CPU quant/dot logic, and certain kernels. For this
reason, and because we are genuinely grateful, we keep the GGML authors copyright
notice in our `LICENSE` file.

## Licence

MIT. `LICENSE` is inherited unchanged from ds4 and includes the GGML notice.
