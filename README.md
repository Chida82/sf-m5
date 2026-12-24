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

The work so far has gone into Nano: its decode, its built-in MTP draft and
its prefill. Flash shares every kernel with Nano, so it inherits whatever
helps a shared kernel. Its SSD streaming path got its first two changes on
2026-12-24 (see "Since then" below). None of it changed
what the model writes: every speed-up keeps the output bit for bit identical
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
| *commit* | `dd23541` | `1aa61e3` | *+ is better* |
| prefill, first 2048 tokens | 1230.8 | 1383.4 | +12.4% |
| prefill, +2048 to context 4096 | 1159.0 | 1283.0 | +10.7% |
| prefill, +4096 to context 8192 | 1128.9 | 1236.8 | +9.6% |
| prefill, +8192 to context 16384 | 1085.1 | 1196.6 | +10.3% |
| prefill, +16384 to context 32768 | 1048.6 | 1151.9 | +9.9% |
| decode after a 1,843-token prompt | 68.6 | 74.8 | +9.1% |
| decode after a 7,346-token prompt | 67.0 | 73.0 | +8.9% |
| decode after a 29,599-token prompt | 63.5 | 68.7 | +8.1% |
| short code prompt, decode | 69.8 | 76.5 | +9.5% |
| short code prompt, decode with `--mtp` | 81.0 | 92.4 | +14.2% |
| short prose prompt, decode | 69.9 | 76.5 | +9.4% |
| short prose prompt, decode with `--mtp` | 80.0 | 91.3 | +14.1% |

Where it comes from:
- **Prefill, about +10%.** The MoE router of every layer is an F32
  3072x512 matrix. ds4 reads it once per token; here one launch keeps a block
  of the matrix in registers and walks 64 tokens through it (`70` in
  `openspec/changes/archive`). The router went from 6.4 to 1.2 ms per layer
  on a 2048-token chunk. The routed experts, about half of the prefill, run
  as in ds4 in this comparison; `86` has since replaced their kernel.
- **Decode, about +9%.** Fewer launches and fewer passes over memory per
  token: the q, k and v convolutions of the gated delta layers in one launch,
  the MoE shortcut and the mixer residual read in one launch, the wide
  residual kept in registers, the command buffer committed every fourth layer,
  and a cheaper sampler (top-k walk, min-p short list).
- **MTP, about +14%.** On top of the decode gains, the draft scores only the
  first 131072 vocabulary rows for its argmax, and the MTP predictor cache is
  filled during prefill instead of after it.

Short prompts (22-29 tokens) prefill at the same speed in both builds: a
prompt that short is launch-bound, and none of the changes above touch it.

### Flash, against ds4 (not optimized yet)

**Flash has not been optimized in this fork.** The numbers below show only
what it gets for free from kernels it shares with Nano. Its SSD streaming
path, which decides most of its speed on a 128 GB Mac, is upstream's,
unchanged: expert reads, the expert cache and its prefetch have not been
worked on yet.

| Measurement | ds4 t/s | sf t/s | sf vs ds4 |
|---|---:|---:|---:|
| *commit* | `dd23541` | `1aa61e3` | *+ is better* |
| prefill, first 2048 tokens | 171.7 | 178.4 | +3.9% |
| prefill, +2048 to context 4096 | 239.0 | 250.6 | +4.9% |
| prefill, +4096 to context 8192 | 255.8 | 269.5 | +5.3% |
| prefill, +8192 to context 16384 | 258.3 | 267.2 | +3.4% |
| prefill, +16384 to context 32768 | 249.7 | 259.9 | +4.1% |
| decode after a 1,843-token prompt | 14.2 | 14.2 | +0.1% |
| decode after a 7,346-token prompt | 13.9 | 13.9 | -0.1% |
| short code prompt, decode | 13.5 | 13.5 | +0.1% |
| short code prompt, decode with `--mtp` | 13.6 | 14.1 | +4.2% |

The router change carries over to prefill (10.5 to 5.1 ms per layer on
Flash's 5632x512 router), worth 3-5% because the rest of a Flash prefill
waits on expert reads. Plain decode is flat: one token at a time, Flash
spends its time reading missing experts from the SSD, and the per-token GPU
work that the Nano changes shave is hidden behind those reads. MTP gains 4%
from the cheaper draft. Making SSD streaming faster is the open work for
Flash.

### Since then (2026-12-24)

The tables above compare `1aa61e3` with ds4. This one compares `main`
`e23f967` with the changes `80` to `92` in `openspec/changes/archive`, most of
them ports of open upstream pull requests. Bench on *I Promessi Sposi*, tokens/s,
A B B A:

| Measurement | before | after | change |
|---|---:|---:|---:|
| Nano prefill, first 2048 tokens | 1369.5 | 1685.1 | +23.0% |
| Nano prefill, +6144 to context 8192 | 1229.4 | 1543.0 | +25.5% |
| Nano prefill, +24576 to context 32768 | 1130.5 | 1424.8 | +26.0% |
| Nano decode at 2048 | 73.4 | 73.4 | +0.1% |
| Nano decode at 32768 | 67.7 | 71.3 | +5.3% |
| Nano decode at 65536 (index kernels only) | 60.2 | 68.3 | +13.4% |
| Nano decode at 131072 (index kernels only) | 50.8 | 66.0 | +29.8% |
| Nano decode at 131072 with `--mtp` | 60.1 | 78.7 | +31.0% |
| Flash prefill, first 2048 tokens | 168.8 | 181.9 | +7.7% |
| Flash prefill, +8192 to context 10240 | 261.4 | 341.8 | +30.8% |
| Flash prefill, +8192 to context 18432 | 256.8 | 339.9 | +32.4% |
| Flash decode at 2048 | 15.9 | 17.3 | +8.9% |
| Flash decode at 18432 | 16.2 | 17.7 | +9.4% |

Decode rows are plain unless marked; the `--mtp` row is one run of 256 tokens
per build. With `--mtp`, Flash gains about 1% from the router overlap.

- **Prefill:** the routed experts build their operands in SIMD-group registers
  (`86`), and attention reads each K/V row once for four heads.
- **Long context:** scoring and top-k of the sparse attention index use the
  whole GPU at decode (`88`).
- **Flash:** the GPU keeps working while the CPU waits for the router (`90`),
  and two prefill chunks run at each layer before the next, so fewer experts
  are read twice (`92`).

Changes `94` to `98` came after that table. On Nano, medians of four runs per
build with `--ctx 262144`, same logits:

| Measurement | before | after | change |
|---|---:|---:|---:|
| Nano decode at 1500, tokens/s | 75.3 | 77.0 | +2.3% |
| Nano decode at 1500 with `--mtp`, tokens/s | 107.6 | 110.2 | +2.4% |
| Nano decode at 12000, tokens/s | 72.3 | 73.3 | +1.4% |
| Nano decode at 12000 with `--mtp`, tokens/s | 97.3 | 98.7 | +1.4% |
| Process memory after a 1500-token prompt, GiB | 6.65 | 1.20 | -5.45 |

The residual is read with 1024 threads (`94`), index queries are skipped while
attention still reads every key (`96`), and the attention caches grow with the
conversation instead of taking the full `--ctx` at once, and shrink again when a
new one starts (`98`).

### How it was measured

On 2026-12-21, ds4 at the merge-base `dd23541` against this child at `main`
`1aa61e3`, both built with `make`:
- The prefill rows use the bench (`ds4-bench`, `sf-m5-bench`) on *I Promessi
  Sposi*, with frontiers from 2048 to 32768 doubling and `--gen-tokens 0`.
  Each row is the speed of the tokens added since the previous frontier.
- The decode rows use the CLI (`--nothink --temp 0 -n 256 --ctx 40960`):
  the first 6.8, 27 and 108 KB of the same text as prompts, and two short
  prompts, an LRU cache in C for code and a B-tree explanation for prose. The
  rows give the CLI's own generation speed.
- Runs alternate ds4, sf, sf, ds4. Nano's prefill rows are the mean of four
  runs per build, every other row the mean of two. A build's runs agreed
  within 5% on every prefill row and within 1% on every decode row.
- `fanboost` was running with its thermal protection active, so the fans go
  to full speed above 85 °C and back to Apple's curve below 75 °C, as in the
  other StarForge children. Runs followed each other with no cool-down;
  each started with the chip at 70-101 °C.
- The generated text of every CLI run is identical between ds4 and this
  child, with and without `--mtp`.

The bench CSVs, the summary and the starting temperatures are in
`speed-bench/readme-20261221`. `docs/PERFORMANCE.md` gives the bench
commands.

## Speed without changing the output

**Every performance change so far has left the model's output bit for bit
identical.** No precision is traded for speed: no lower-precision KV cache, no
approximate kernel, no route that changes a single logit.

One bug fix is an exception, for prompts with images only: the image encoder
now multiplies in F32, because a 16-bit float overflowed on some screenshots
and the image was refused (`82-vision-f32-tiles`). Image embeddings differ from
ds4 in their last bits, so an answer about an image can differ in wording.
Text-only prompts are not affected.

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
./download.sh                 # list the seven files
./download.sh nano-best       # 54.49 GiB, also links ./mistral5.gguf (the default -m)
./download.sh flash-best      # 226.32 GiB
./download.sh flash-balanced  # 147.41 GiB
```

| Component | Experts | Size |
|---|---|---:|
| `nano-best` | MXFP4 | 54.49 GiB |
| `nano-balanced` | MXFP4 up, Q2_K down | 45.66 GiB |
| `nano-compact` | Q2_K | 36.82 GiB |
| `nano-smallest` | IQ2_XXS up, Q2_K down | 33.76 GiB |
| `flash-best` | MXFP4 | 226.32 GiB |
| `flash-balanced` | calibrated Q2_K | 147.41 GiB |
| `flash-smallest` | IQ2_XXS up, Q2_K down | 133.75 GiB |

Every file carries the MTP layer and the BF16 vision encoder. `nano-steered` links
a locally built file instead of downloading one (`com-steering/README.md`).

## Running

```sh
./sf-m5 -p "Explain the CAP theorem in three sentences."
./sf-m5 --mtp -p "..."                      # built-in MTP speculative decoding
./sf-m5 -m gguf/NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4.gguf \
        --ssd-streaming -p "..."            # Flash on a 128 GB Mac
./sf-m5-server --ctx 262144 --mtp           # OpenAI/Anthropic-compatible server, port 8006
```

Flash does not fit in 128 GB of RAM: `--ssd-streaming` keeps the dense
weights resident and reads routed experts from the SSD into a GPU cache
(about 63 GiB of slots by default on a 128 GB Mac; `--ssd-streaming-cache-experts`
changes it). `docs/SSD_STREAMING.md` and `docs/MISTRAL5.md` explain the
mechanism.

## Vision

Images go through the encoder built into the GGUF:

```sh
./sf-m5 --image photo.png -p "Describe this image."
```

`--vision FILE` overrides the built-in encoder.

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
