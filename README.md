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
3,537 files and about 352,000 lines of C, Objective-C and Metal; this tree
tracks 225 files and about 217,000 lines. The result is a source tree small
enough that a person, or an LLM, can load it and see how Mistral 5 actually
runs, which makes it cheap to try an idea, measure it and keep or drop it.

Metal is the only GPU backend because the only hardware this fork is developed
and tested on is an Apple M5 Max.

Most of the work has gone into Nano: its decode, its built-in MTP draft, its
prefill and its speed at long context. Flash shares every kernel with Nano, so
it inherits whatever helps a shared kernel, and its SSD streaming path has
changes of its own. None of it changed what the model writes: every speed-up keeps the output bit for bit identical
(see "Speed without changing the output" below).

## Speed

> **Hardware.** Every performance number in this repository was measured on
> one machine: an Apple **M5 Max with 128 GB** of unified memory, with the
> GGUFs on its internal SSD. Other Macs will give different absolute numbers.

Both models are the `-best` files (Q8_0 dense weights, MXFP4 routed experts).
Nano runs resident; Flash runs with `--ssd-streaming` and the automatic expert
cache (62.08 GiB, 5698 experts), as `sfctl` serves it.

### Nano, against ds4

Same GGUF, same flags, upstream's own bench and CLI:

| Measurement | ds4 t/s | sf t/s | sf vs ds4 |
|---|---:|---:|---:|
| *commit* | `dd23541` | `4ac0e84` | *+ is better* |
| prefill, first 2048 tokens | 1232.8 | 1710.0 | +38.7% |
| prefill, +2048 to context 4096 | 1151.2 | 1632.8 | +41.8% |
| prefill, +4096 to context 8192 | 1119.5 | 1589.2 | +41.9% |
| prefill, +8192 to context 16384 | 1096.7 | 1511.1 | +37.8% |
| prefill, +16384 to context 32768 | 1056.7 | 1456.3 | +37.8% |
| prefill of a 119,385-token prompt | 956.0 | 1331.6 | +39.3% |
| decode after a 1,843-token prompt | 68.5 | 76.4 | +11.6% |
| decode after a 7,346-token prompt | 66.8 | 74.3 | +11.1% |
| decode after a 7,346-token prompt with `--mtp` | 77.2 | 89.5 | +15.9% |
| decode after a 29,599-token prompt | 63.2 | 73.1 | +15.6% |
| decode after a 60,080-token prompt | 54.3 | 67.6 | +24.3% |
| decode after a 119,385-token prompt | 50.1 | 69.0 | +37.9% |
| decode after a 119,385-token prompt with `--mtp` | 55.8 | 79.0 | +41.5% |
| short code prompt, decode | 69.7 | 78.3 | +12.4% |
| short code prompt, decode with `--mtp` | 80.7 | 94.4 | +16.9% |
| short prose prompt, decode | 69.6 | 78.2 | +12.2% |
| short prose prompt, decode with `--mtp` | 79.7 | 93.2 | +16.9% |

Where it comes from (numbers in brackets are changes in
`openspec/changes/archive`):
- **Prefill, about +40%.** The routed experts, about half of the prefill,
  build their operands in SIMD-group registers, and attention reads each K/V
  row once for four heads (`86`). The MoE router, an F32 3072x512 matrix in
  every layer, is read once for 64 tokens instead of once per token (`70`).
- **Decode, +11-12% up to 8K tokens.** Fewer launches and fewer passes over
  memory per token: the q, k and v convolutions of the gated delta layers in
  one launch, the MoE shortcut and the mixer residual read in one launch, the
  residual read with 1024 threads (`94`), the command buffer committed every
  fourth layer, and a cheaper sampler (top-k walk, min-p short list). Below
  2048 tokens the unused queries of the sparse attention index are skipped
  (`96`).
- **Long context, up to +38%.** The sparse attention index scores every past
  token for each new one, so its cost grows with the context. Scoring and
  top-k now use the whole GPU (`88`).
- **MTP, +16-17%, and +42% at 119K tokens.** On top of the decode gains, the
  draft scores only the first 131072 vocabulary rows for its argmax, and the
  MTP predictor cache is filled during prefill instead of after it.

### Flash, against ds4

| Measurement | ds4 t/s | sf t/s | sf vs ds4 |
|---|---:|---:|---:|
| *commit* | `dd23541` | `4ac0e84` | *+ is better* |
| prefill, first 2048 tokens | 171.3 | 185.3 | +8.2% |
| prefill, +2048 to context 4096 | 240.8 | 289.0 | +20.0% |
| prefill, +4096 to context 8192 | 261.9 | 332.2 | +26.8% |
| prefill, +8192 to context 16384 | 260.8 | 358.7 | +37.5% |
| prefill, +16384 to context 32768 | 252.7 | 351.8 | +39.2% |
| decode after a 1,843-token prompt | 14.1 | 15.1 | +7.0% |
| decode after a 7,346-token prompt | 13.8 | 14.6 | +5.7% |
| short code prompt, decode | 13.5 | 14.0 | +4.1% |
| short code prompt, decode with `--mtp` | 13.5 | 13.9 | +2.7% |

- **Prefill.** Flash gets the kernels of Nano's prefill. When a prompt adds
  8192 tokens or more, as in the last two prefill rows, two chunks run at each
  layer before the next one, so fewer experts are read twice from the SSD
  (`92`).
- **Decode.** The GPU keeps working while the CPU waits for the router (`90`),
  and the residual is read with 1024 threads (`94`). Most of the time still
  goes into reading missing experts from the SSD, which hides much of what the
  shared kernels save.
- **MTP** (`110`, after the table's commit). The check of a draft uses each expert
  as it arrives from the SSD, instead of waiting for all of them. On the server
  with the options of `sfctl` and the live-expert file of `118`, at the default
  sampling, 400 tokens, mean of three seeds:

  | Answer | plain t/s | `--mtp` t/s | |
  |---|---:|---:|---:|
  | code | 17.4 | 20.9 | +20% |
  | English prose | 18.4 | 21.3 | +16% |
  | Italian prose | 17.6 | 20.1 | +14% |
  | after a prompt of 7,000 tokens | 14.9 | 17.5 | +18% |
- **Live-expert file** (`118` and `128`, after the table's commit). One expert in
  four has many weights that are zero, or are later multiplied by zero. With a
  file made once (`docs/SSD_STREAMING.md`) they are neither read, nor kept, nor
  computed. `118` skips the rows of `up`: +7 to +10% on answers, +12 to +17% on
  follow-up turns. `128` skips the columns of `down` too: another +7 to +8% on
  answers and +11 to +17% on follow-up turns. On the server with `--mtp`, two
  seeds: code 19.7 -> 22.3 tokens/s, English prose 20.5 -> 22.6, Italian
  20.5 -> 22.6.
- **Larger default cache** (`108`, after the table's commit). 11 GiB kept aside
  for a prefill path that Mistral 5 does not use now hold experts: 70 GiB instead
  of 59 at `--ctx 131072`. Answers of 700 tokens, one run each: code 14.5 -> 15.9
  tokens/s, prose 15.4 -> 17.4, same texts.
- **Follow-up turns** (`112`, after the table's commit). The GPU computes the
  experts already in RAM while the others are read. Turns added to a warm chat,
  mean of two runs: 256 tokens +4%, 512 +3%, 1,024 +11%, 2,048 +20%.
- **Reading ahead** (`120`, after the table's commit). While the GPU runs a
  layer, the experts the next one will probably choose are already being read.
  On the server with the options of `sfctl` (6400 experts, `--mtp`, 128K
  context), greedy, the same text before and after, two runs each way:

  | Answer | before t/s | after t/s | |
  |---|---:|---:|---:|
  | 24 tokens after a new prompt (8 prompts) | 12.6 | 14.5 | +15% |
  | 256 tokens, code | 15.2 | 16.6 | +9% |
  | 256 tokens, English prose | 15.9 | 16.9 | +6% |
  | 256 tokens, Italian prose | 16.6 | 18.4 | +11% |
- **Which experts stay in RAM** (`139`, after the table's commit). When the RAM is
  full, the expert to forget is the one used least in a window that fades, over all
  the messages and answers of a chat. Before, it was the one not used for the longest
  time, however much the chat had needed it.
- **Reads without the file cache, and from a second drive** (`138`, after the table's
  commit). macOS kept a second copy of what the engine read, in RAM it then had to
  free: with a large expert cache the reads skip it, with a small one they still use
  it. And with a copy of the GGUF on an external SSD (`--ssd-streaming-copy`,
  `docs/SSD_STREAMING.md`) both drives read, from a single queue: 13.8 GB/s with one,
  20.2 with two. `138` and `139` together, on the server with 70 GB of experts and
  `--mtp`, greedy, the same text in every run:

  | | before t/s | one drive | | two drives | |
  |---|---:|---:|---:|---:|---:|
  | messages of 255 to 277 tokens in a warm chat | 77 | 139 | +81% | 174 | +126% |
  | messages of 539 to 557 tokens | 121 | 195 | +61% | 227 | +88% |
  | messages of 1,063 to 2,077 tokens | 239 | 283 | +18% | 279 | +17% |
  | first message, 2,077 tokens, RAM empty | 181 | 191 | +6% | 247 | +36% |
  | answers in that chat | 20.0 | 28.4 | +42% | 29.1 | +46% |
  | answers to short questions, each on a new subject | 18.9 | 20.3 | +7% | 21.5 | +14% |

### Memory for the context

The attention caches start at 8192 tokens, double when the conversation needs
it and shrink when a new one starts (`98`). With `--ctx 262144`, Nano's process
memory after a 1500-token prompt, model not included, went from 6.65 to 1.20
GiB. A conversation that fills the context still needs all of it.

Each doubling copies the caches once. The token that crosses 65536 took about
0.2 s and the one that crosses 131072 about 0.3 s; the other tokens are not
affected. The decode rows above do not cross a doubling.

### How it was measured

On 2026-12-24, ds4 at the merge-base `dd23541` against this child at `main`
`4ac0e84`, both built with `make`:
- The prefill rows up to 32768 use the bench (`ds4-bench`, `sf-m5-bench`) on
  *I Promessi Sposi*, with frontiers from 2048 to 32768 doubling and
  `--gen-tokens 0`. Each row is the speed of the tokens added since the
  previous frontier.
- The decode rows use the CLI (`--nothink --temp 0 -n 256 --ctx 40960`, and
  `--ctx 140000` for the two longest prompts): the first 6.8, 27, 108, 219 and
  438 KB of the same text as prompts, and two short prompts, an LRU cache in C
  for code and a B-tree explanation for prose. The rows give the CLI's own
  speed. The 119,385-token prefill row comes from the same runs.
- Runs alternate ds4, sf, sf, ds4. Nano's prefill rows up to 32768 are the
  mean of four runs per build, every other row the mean of two. A build's runs
  agreed within 7% on every prefill row and within 2% on every decode row.
- `fanboost` was running with its thermal protection active, so the fans go
  to full speed above 85 °C and back to Apple's curve below 75 °C, as in the
  other StarForge children. Runs followed each other with no cool-down; after
  the first, each started with the chip at 79-101 °C.
- The generated text of every CLI run is identical between ds4 and this
  child, with and without `--mtp`.

The bench CSVs, the summary and the starting temperatures are in
`speed-bench/readme-20261224`; `first-token-pause` holds the two runs that
timed the doublings. `docs/PERFORMANCE.md` gives the bench commands.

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
| Against upstream ds4 | greedy output **token-identical** to ds4 at the merge-base (every CLI run above) |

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

Every file carries the MTP layer and the BF16 vision encoder. `nano-steered` links
a locally built file instead of downloading one (`com-steering/README.md`).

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
not a cut made here. Refusal steering for Nano is instead baked into a GGUF:
see `com-steering/README.md`.

## Serving (sfctl)

`sfctl/` runs the server as an on-demand launchd service on port 8914 with three
variants, one at a time: `m5-nano`, `m5-flash` and `m5-steered` (Nano with the
refusal steering of `com-steering/` baked into the weights). All use MTP. See
`sfctl/README.md`.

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
