# sf-m5 — agent notes

`sf-m5` is a specialized fork of [ds4 / DwarfStar](https://github.com/antirez/ds4)
reduced to **one model family on Apple Metal: Mistral 5 Nano and Flash**. It is one *child* of the
[StarForge](https://github.com/Chida82/StarForge) family. This file explains
what this repo is and how to work in it. For code-quality rules read
`AGENT.md` (upstream's notes, trimmed): they apply unchanged.

## Identity

| | |
|---|---|
| Models | Mistral 5 Nano (95B, 7B active) and Mistral 5 Flash (422B, 24B active). One child for both: they share every code path and differ only in shape numbers (StarForge SPEC.md §A, "Variants of one family"). One runs at a time |
| Shape (`ds4.c`) | `DS4_SHAPE_MISTRAL5_NANO`, `DS4_SHAPE_MISTRAL5_FLASH` (+ `DS4_SHAPE_MISTRAL5_MINI` for model-less tests). `DS4_MODEL_FAMILY` is frozen to `DS4_MODEL_FAMILY_MISTRAL5`; `config_validate_model` refuses any architecture other than `mistral5` |
| Backend | Metal only. No CUDA, no ROCm. CPU path kept as reference/debug and for model-less tests |
| Binaries | `sf-m5`, `sf-m5-server`, `sf-m5-bench`, `sf-m5-eval`. No agent binary |
| Server default port | `8006` |
| Home dir | `~/.sf/m5` (CLI history; suggested `--kv-disk-dir ~/.sf/m5/kv`) |
| Instance lock | `/tmp/sf-m5.lock` (override: `DS4_LOCK_FILE`) |
| Vision | yes |
| Speculative decoding | built-in MTP only (`--mtp`, `--mtp-exact-sampling`, `--mtp-timing`); the MTP layer is inside every Mistral 5 GGUF. No DSpark, no `--mtp-model` |
| Steering | options kept (`--dir-steering-file`, `/steer`, `dir-steering/`), but the Mistral 5 Metal graph does not apply them: a random vector file at scale 8 leaves greedy output byte-identical (upstream behaviour; the hooks live in the DeepSeek V4 graph). What steers Nano is ours: `--steering-profile NAME\|FILE` (CLI, eval), or on the server `--steering-profile-on-request` and a `-steering` model id, takes one direction out of what each block writes to the wide residual (`m5_graph_steer`, `com-steering/README.md`). Without a profile nothing is dispatched |
| TP / RDMA / pipeline | TP (RDMA/TCP) works for Mistral 5 on Metal and splits the routed experts: two processes on one Mac over TCP match one process on the Mini (`make test-mistral5`) and on Nano, plain and `--mtp`. Not run on two Macs, nor over RDMA. **Pipeline (layer-slice) is kept but does not work for Mistral 5**: the `ds4_session_*layer*` entry points run the old `ds4_gpu_graph` code on a graph Mistral sessions never allocate (same in upstream). Kept by owner decision, to be fixed: do not ablate the graph code it reaches |
| Upstream base | never written down: `git describe --tags --match 'sync-*' --abbrev=0` names the last sync, `git merge-base HEAD upstream/main` the base. A SHA typed into a file is a second source of truth that goes stale (SPEC.md §A) |

Other children of the family may be installed on the same machine: paths and
ports above are chosen so nothing collides with them or with upstream ds4.

`make cpu` must write its own binaries (`sf-m5-cpu`, `-cpu-server`,
`-cpu-bench`, `-cpu-eval`). Upstream links the CPU-reference build over the four
default names; make cannot distinguish the flavours, so a later `make` relinks
nothing and the next model-backed run fails with "requires Metal". Fix the
Makefile at bootstrap rather than warning about it — the warning has already
failed twice.

## What is NOT here (do not re-add)

- `ds4-agent` and agent-only code (`ds4_agent.c`, `ds4_web.c`, its tests/docs).
  Use `sf-m5-server` with an external agent (see `docs/CLIENTS.md`).
- CUDA / ROCm / multi-GPU placement, Linux memory helpers, DGX/Strix docs.
- Every other model: shapes, kernels, tokenizer tables, tests, docs, download
  targets. In files that remain, every non-obvious cut or conflict resolution
  that discards upstream code has a marker at the exact site:
  `/* sf-ablate(<area>): <what was removed; why this child does not need it> */`.
  Whole-file deletions have no marker-only replacement file. Where we were
  unsure and kept code: `/* sf-keep: ... */`.
- Features the registry marks as absent for this model (see Identity).
- Options that only another model honoured: `--imatrix-*` (ran the DeepSeek V4
  graph), `--ngrams-in-ram` (Qwen), `--ssd-streaming-full-layers` (GLM),
  `--head-test`, `--metal-graph-*-test` (V4 diagnostics), the CUDA and DSpark
  options. The engine fields behind them are gone too.
- Options that reached only the DeepSeek V4 graph, which Mistral sessions never
  allocate: `--power` and `/power` (duty-cycle throttle),
  `--ssd-streaming-cold`, `--ssd-streaming-preload-experts`. Also
  `--think-level` (always refused: V4.1 only) and
  `--tensor-parallel-token-prefill` (set a field nothing read).

## Rules that keep upstream merges alive

1. **Never rename `ds4_*` files or `ds4_`/`DS4_` identifiers.** Only the
   outside is renamed: binaries (`BIN` in the Makefile), default paths, help.
2. **`git config rerere.enabled true`** must be on (it is; check with
   `git config rerere.enabled`). Ablated regions conflict at every upstream
   sync and rerere replays the resolution.
3. **Delete, don't `#ifdef`.** This repo is smaller code, not the same code
   behind flags.
4. **Docs follow code**: a paragraph about something not in this repo is
   deleted, not adapted. Docs are in English.
5. **Never `git merge -X ours/theirs`.**
6. **Never commit or push without an explicit user request.** Editing, testing,
   staging, or reading a checklist is not permission.
7. Commit subjects: `ablate(<area>):`, `simplify(<area>):`, `sync: upstream <sha7>`,
   `fix(<area>):`, `perf(<area>):`, `sf:`. Tags `sync-<sha7>` on `main` after
   every landed sync.

## Child-specific values

All in one block of the `Makefile`, each read at exactly one place:

| Define | Value |
|---|---|
| `SF_DEFAULT_MODEL` | `mistral5.gguf` (the root link `./download.sh nano-best` writes) |
| `SF_DEFAULT_PORT` | `8006` |
| `SF_HOME` | `~/.sf/m5` |
| `SF_LOCK_FILE` | `/tmp/sf-m5.lock` |

`DS4_*` environment variables are upstream's and are **not renamed**. Set them
inline (`DS4_METAL_CB_TIMES=1 ./sf-m5 ...`), never `export`.

## Speculative decoding contract

Follow the Identity row exactly. A DSpark-only child keeps its separate support
GGUF loader, `--dspark*`, `--mtp-model`, `--mtp-exact-sampling`, DSpark tests,
and shared speculative helpers even when their names contain `mtp`; it removes
`DS4_SUPPORT_MTP_LEGACY`, `--mtp`, `--mtp-draft`, `--mtp-margin`,
`--mtp-timing`, `DS4_TEST_MTP`, and `mtp-verify-depth`. A built-in-MTP child
keeps only its model's MTP path. A `none` child removes both. Do not infer the
mechanism from an identifier's name.

## Models, build, test, verify

Models live once in the shared Hugging Face cache, not in this repo.
`download.sh <component>` calls `hf download` for this child's fixed Hub repo
and filename, then creates/updates a component symlink in `gguf/`. For the
main model it also updates the root default-model symlink to that component.
The cache location is `$HUGGINGFACE_HUB_CACHE`, else `$HF_HOME/hub`, else
`~/.cache/huggingface/hub`. Never use `curl`/`wget` or copy a GGUF into this
repo. `hf download` handles cache reuse, resume and verification.

```sh
make                 # the four binaries
make test            # model-less tests: seconds, run after every change
make help            # remaining targets (model-backed tests follow gguf/ symlinks)
./download.sh        # lists components; ./download.sh <component> fetches/symlinks one
```

Model-backed checks before a PR: the kernel tests of this model, `ds4_test`,
the exact speculative mechanism in Identity (DSpark, MTP, or none),
`./sf-m5-eval`, and the **parity oracle** run from the StarForge orchestrator
(`tools/parity-check.sh sf-m5`): upstream at our merge-base vs this repo,
same GGUF(s), same prompts (`tests/parity_prompts.txt`), greedy,
token-identical output, speed within ±2%.

## Removing code (ablation)

> Remove what is unreachable for this model on Metal, by reasoning. Small
> batches, `make test` after each. If a doubt is high and no test resolves it,
> leave the code with an `sf-keep` marker.

Order of tools: (1) the compiler — with the shape frozen, `-Wunused-function`
lists dead functions; (2) `make test`; (3) model-backed tests; (4) parity
oracle. Do not ablate in a first pass: the CPU forward code in `ds4.c`;
kernels shared with removed models (only clearly-tagged kernels go).

Expected build warnings, all in `ds4.c` (anything else is new and must be
fixed):
- two `-Wdivision-by-zero`, in the DeepSeek V4 attention of the
  `metal_graph_*` layer-slice host (`DS4_N_OUT_GROUP` is 0 in every Mistral
  shape; Mistral sessions never allocate that graph);
- about 18 `-Wunused-function`, for helpers that only the `DS4_NO_GPU` or
  `DS4_TEST_HOOKS` build calls.
Unused parameters get `(void)name;`, as upstream does, so signatures (and the
merge surface) stay as upstream wrote them.

## Syncing with upstream

Done from the orchestrator (`SYNC.md` there), summarized:

```sh
git fetch upstream
git checkout -b sync/<sha7> main && git merge upstream/main
# modify/delete where we deleted → keep deleted (git rm)
# content conflicts → rerere first, then by hand; dropped code in a live file → sf-ablate marker
make test  →  model-backed tests  →  parity oracle
# commit/push/PR/main/tag only after the user explicitly asks
```

If upstream renamed or split a `ds4_*` file: stop and ask a human.

## When to stop and ask

- A conflict in `ds4.c` / `ds4_metal.m` on code not clearly tagged for a removed model.
- `make test` green but parity oracle red.
- You are about to remove steering, TP/RDMA, the CPU path, or anything in the Identity table.

## Serving (sfctl)

`sfctl/sf-m5.conf` defines one on-demand launchd service on port `8914` with
two variants, `m5-nano` (default, with the `com-steering/` profile on request) and
`m5-flash`; one runs at a time. Read
`sfctl/README.md` before `install`, `update` or `uninstall`, and never install
or stop a service without the owner's go-ahead. Flash runs with
`--ssd-streaming`: on a 128 GB Mac it does not fit in RAM.

## Names that lie: do not remove by name, verify by reachability

Upstream grew several models in one tree, so many identifiers carry the name
of the model they were first written for. What this child has established:

| Name family | What it really is | Evidence |
|---|---|---|
| `glm_mtp`, `glm_mtp_timing` | the built-in MTP switch: `--mtp` sets `engine.glm_mtp` | `ds4_cli.c` `--mtp` handler; Nano MTP runs accept 62.4% of drafts |
| `dspark_exact_sampling` | the `--mtp-exact-sampling` flag for built-in MTP; not DSpark | `ds4_cli.c`, `ds4_server.c` handlers |
| `qwen4_ref_*`, `qwen4_char_at`, `ds4_qwen4_unicode.inc`, `gguf-tools/gen_qwen4_unicode.py` | helpers of the Mistral CPU reference and of the Tekken tokenizer's Unicode classes | called from the Mistral reference and tokenizer paths; removing the include breaks the build |
| `glm_graph_env_*` | generic environment-toggle readers | called from Mistral code |
| `metal/glm53_bf16.metal`, `ds4_gpu_glm53_matmul_bf16`, `ds4_gpu_glm53_embedding_bf16` | BF16 matmul and embedding kernels the Mistral vision encoder (`m5_vis_gpu`) uses | call sites in `ds4.c` |
| `metal/glm53_vision.metal`, `metal/qwen4*.metal`, `metal/dsv4_*.metal`, `metal/dsv41.metal` | kernels still formed from literals in `ds4_metal.m`; most are reused by the Mistral graph or reachable from the kept layer-slice code. Not audited kernel by kernel | a literal only proves a pipeline can be formed; prove a kernel dead (no literal, no `decltype`/`host_name` instantiation, no caller) before deleting it |
| `metal_graph_*`, `ds4_gpu_graph` | the DeepSeek V4 graph. Mistral never allocates it; it stays only for the layer-slice entry points (see Identity) | `ds4_session_create` returns early into the `m5_graph` for Mistral |

When in doubt, prove it: build with the symbol removed, or add a one-line
`fprintf` probe and run the model. A probe result outranks any name.
