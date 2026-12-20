# QA Before Releases

This is the release gate.  Run it before tagging or pushing a release build.
The goal is not to prove every code path exhaustively; it is to exercise the
paths that have historically regressed: Metal graph inference, SSD streaming,
distributed execution, disk KV cache, and server APIs.

Keep this file procedural: commands, pass/fail criteria, safety constraints and
reproducible reference measurements. Put per-run results, failed experiments,
retries and investigation notes in a separate QA report, not here.

Do not run multiple huge model processes at the same time. Record the commit,
hardware, GGUF checksum, prompt, context size and non-default flags for every
manual run. Report skipped checks and unresolved failures explicitly.

Preferred release test hosts:

- Metal / distributed Mac testing: `mac-m5max-it` and `mac-m5max-us`.

The Mac hosts have DNS entries and are reached through an internet VPN.  They
are connected to each other over WiFi and also through a Thunderbolt 5
point-to-point link.  The TB5 route is the preferred distributed-inference
network when it is available, but it can be fragile and sometimes only works
when `sf-m5` is executed in the foreground.  Prefer these machines for release
testing, especially distributed inference.  Local fallback testing on this
machine is acceptable when needed; it is an M3 Max with 128 GB RAM.

## 1. Repository And Build Sanity

- Start from a clean tree except intentional release notes:
  `git status --short`.
- After fetching a bundle, rewriting commits, or resetting a remote test tree,
  force a clean build. Do not trust incremental `make`: restored source mtimes
  can be older than a stale executable. Record the tested binary's commit or
  verify it was rebuilt from the selected tree before running remote QA.
- Build the normal local target:
  `make clean && make`.
- Build CPU-only binaries as a compile check only:
  `make clean && make cpu`.
- Treat compiler warnings as build failures. Save each release and test build's
  complete output and require no `warning:` lines. Fix the source when
  possible; use a narrow target-specific suppression only when a test
  deliberately compiles a partial translation unit.
- Repeat the warning-free build gate on the release hardware:
  `make clean && make`.
- Run whitespace checks before committing:
  `git diff --check`.
- Confirm `./sf-m5 --help` and `./sf-m5-server --help` render cleanly, with
  readable section colors and no broken wrapping.

## 2. Core Regression Tests

- Run the default suite:
  `make test`.
- Run `make test-mistral5` after model-graph, kernel or cache changes.
- Run server tests when HTTP, SSE, prompt rendering, cache policy, or tool-call
  replay changed:
  `./ds4_test --server`.
- Run `./sf-m5-eval --self-test-extractors`.
- On Metal, run `make test-metal-command-memory` after command-buffer or copy
  changes. With API validation enabled, repeated compute/copy/flush batches
  must preserve their output and keep the CPU heap bounded after warmup.
  The target also checks row, session, speculative and large-prefill TP gates
  with ordered loopback exchanges; physical RDMA remains a separate test.
  Long model runs must not accumulate temporary driver objects per token;
  fixed KV and expert-cache budgets alone do not rule out this growth.

### Critical Input And Server Regression Pass

Run these checks after changing parsers, server generation, model loading,
distributed snapshots, or caches. Keep the item numbers in the QA report so
omissions are visible.

1. Send malformed OpenAI, Responses, and Anthropic requests with repeated
   owned string or array fields under ASan. Each request must fail cleanly and
   a following valid request must still work. Run `./ds4_test --server` too.
2. Replay at least 4,096 assistant/tool-result pairs through the Responses and
   Anthropic validators. Validation must remain linear-time and preserve the
   same accepted and rejected histories as a short replay.
3. Feed a distributed worker a snapshot header whose declared lengths exceed
   the configured and protocol limits. It must reject the header before a
   large allocation or payload read, without growing RSS materially.
4. Run malformed GGUF fixtures through the loader under ASan and UBSan.
   Truncated files, impossible dimensions, and overflowing tensor sizes must
   be rejected.
5. Exercise unterminated and twice-closed reasoning in streaming and
   non-streaming OpenAI, Responses, and Anthropic requests, with and without
   tools. Reasoning must never leak into answer content.
6. Force a conversation past the in-memory KV threshold, restore the same disk
   checkpoint twice, and confirm the checkpoint file remains present after
   both successful loads. Corrupt checkpoints must still be rejected.
7. Run `./ds4_test --think-tool-recovery`, then repeat through all three HTTP
   APIs. A complete tool block inside unclosed reasoning must be recovered
   once, preceding prose must remain reasoning, and no synthetic continuation
   may be generated.
8. Run the server parser tests under UBSan with `NaN`, positive infinity, and
   negative infinity where integer JSON fields are expected. Conversion must
   be defined and clamped, with no sanitizer report.

## 3. Official Continuation Quality Gates

These tests are release-blocking after tokenizer, template, KV-cache, attention,
MoE routing, quantization, logit, or model-graph changes.  They are
teacher-forced continuation checks against hosted-model output and API
top-logprob slices, so do not replace them with one sampled chat answer.

- Build the scorer:
  `make -C gguf-tools quality-score`.
- Run `make test-quality-api` after scorer or fixture changes.
- Match every GGUF to the fixture captured from the same checkpoint. Never
  report a cross-checkpoint failure as a quality regression.
- For SSD streaming, run the same official-continuation scorer once with full
  residency and once with `--ssd-streaming` for the release model.  The summary
  and API agreement should stay in the same quality band.
- Compare any candidate against the previous release or last-known-good output:
  `python3 gguf-tools/quality-testing/compare_scores.py /tmp/old.tsv /tmp/new.tsv`.
  Treat a large first-token-match drop, a clear NLL regression, or a material
  API top-1/pair-order regression as a blocker unless the release notes call out
  an intentional quality tradeoff.
- Keep the raw `summary` and `api_summary` lines in the release notes or QA log.

## 4. Metal Path

- One-shot CLI:
  `./sf-m5 --ctx 32768 --nothink -p "Explain C pointers in one paragraph."`
- Thinking and max-thinking prompts:
  run one short coding prompt with default thinking and one with max thinking.
- Long-context recall:
  run the long name/number or archive recall test used for catching attention
  and MoE routing drift.
- Logprob sanity:
  `./sf-m5 --nothink --temp 0 --dump-logprobs /tmp/sf-m5-logprobs.json --logprobs-top-k 20 -p "..."`
  and inspect that the continuation is sane.
- Speed sanity:
  run `sf-m5-bench` with `speed-bench/promessi_sposi.txt` and compare prefill,
  generation speed, and KV bytes with the last known good numbers for the same
  machine.
- For native MXFP4 changes, run `make mxfp4-dot-test test-mxfp4-metal`, then a
  short greedy prompt and the section 3 continuation fixture with the MXFP4
  GGUF. The synthetic fused-MoE test and full-model quality gate must both pass.

### Session Microbatching And Metal TP

Run these gates whenever session scheduling, batched decode, mixed
prefill/decode, QKV projection, shared or routed experts, tensor parallelism,
or backend fallback selection changes.

- On a single Metal machine, run the full-vocabulary exact-logit oracle with
  2, 4, 8, and 16 sessions:
  `DS4_TEST_MODEL=/path/to/model.gguf DS4_TEST_SESSION_COUNT=N make test-metal-session-batch`.
  Compatible resident Q8 runs must report `native_shared=1 native_qkv=1` at
  every tested count. The 16-session run covers row counts above the old
  artificial eight-row limit.
- Repeat the four-session oracle with
  `DS4_METAL_SESSION_BATCH_SHARED=0` and with
  `DS4_METAL_SESSION_BATCH_QKV=0`. The first run must use the complete fallback;
  the second may batch the shared expert only. Both must remain bit-exact.
- The oracle must cover reversed row ordering, at least six decode steps, and a
  mixed prefill/decode call. Any nonzero differing-logit count is a blocker;
  argmax-only agreement is insufficient. When
  `DS4_TEST_LIVE_CONTROLS=1` is used, its interleaved serial evaluations are a
  correctness stress and must remain excluded from the reported batch timing.
- Benchmark 1, 2, 4, 8, and 16 simultaneous resident sessions on the same host
  and model. Record model-step latency and aggregate decode tokens/second, not
  only request completion speed. The current Metal path batches QKV and part of
  the shared expert, but still runs attention, routed experts, shared down, and
  the output head per session. Treat flat aggregate scaling as unfinished
  implementation work, not evidence that Metal cannot benefit from batching.
- Before physical Metal TP, check both hosts against the link and memory setup
  in [the distributed guide](docs/DISTRIBUTED.md). Reboots can reset
  member-interface IPv4 aliases and `iogpu.wired_limit_mb`. An active port is not
  enough, and a shard above the effective GPU residency limit may page heavily.
  Preserve OS headroom; do not bypass the memory guard to make a test fit.
  Match explicit `--prefill-chunk` overrides on both ranks. A different chunk
  schedule can fail during prefill synchronization rather than at the handshake.
  The batch oracle needs extra sessions for mixed prefill and serial controls.
  Use an admitted context for its short-prompt checks, then test long contexts
  separately rather than skipping the mixed checks.
- On `mac-m5max-it` and `mac-m5max-us`, run the same oracle in physical TP mode
  over explicit `tcp` and `rdma` transports. Set `DS4_TEST_TP_MODE=leader` on
  the leader and `DS4_TEST_TP_MODE=worker DS4_TEST_TP_LEADER_HOST=HOST` on the
  worker, with a unique `DS4_TEST_TP_PORT`. Run at least 2 and 4 sessions and
  preserve both logs. Unsupported TP shapes must select their established
  ordered fallback.
- For the current TB5 MacBook link, US is `10.99.0.2` on `en1`/`rdma_en1` and
  IT is `10.99.0.1` on `en6`/`rdma_en6`; both use GID index 1. Before testing,
  require `rdma_ctl status` to report `enabled` and `ibv_devinfo -v` to show
  `PORT_ACTIVE` plus the corresponding `::ffff:10.99.0.x` GID. Force the
  device and GID with `--rdma-device NAME --rdma-gid-index 1` if automatic
  selection is ambiguous. A working TB IP ping alone is not RDMA evidence.
- Kill the TP worker during one batch with `DS4_TEST_TP_DISCONNECT=1` on the
  leader. The operation must fail cleanly, invalidate every affected session,
  and return control without hanging. When remote control latency exceeds the
  default one-second marker window, set
  `DS4_TEST_TP_DISCONNECT_DELAY_MS=10000` and signal the worker as soon as
  `TP_DISCONNECT_READY` appears. Repeat over TCP and RDMA by sending `SIGSTOP`
  to the exact worker PID at that marker, then resume it after the leader
  returns. Startup must report the default `gate-timeout=750ms`; both paused
  runs must fail the gate and invalidate all affected sessions without a Metal
  GPU watchdog error. `DS4_TP_GATE_TIMEOUT_MS` is a diagnostic override, not
  a setting required for normal inference.
- Set `DS4_TEST_TP_IDENTITY_MISMATCH=1` on the test leader once and require both
  ranks to reject the hello before inference. Also reflect a leader hello from
  a test peer without changing its role; the leader must reject two peers that
  both claim the coordinator rank. Separately point a worker at an unused port
  with `DS4_TP_TIMEOUT_SEC=1`; it must return a connection error rather than
  retrying indefinitely.
- Verify unsupported combinations explicitly. Quality/reference modes and
  CPU-router modes must use their established exact fallback or reject the
  combination before evaluation. Supported SSD-streaming configurations have
  native batching and must pass the oracle instead of being forced off.

## 5. SSD Streaming

SSD streaming is a capacity path, so test both correctness and user experience.

- Streaming run:
  `./sf-m5 --ssd-streaming --ssd-streaming-cache-experts 32GB -p "..."`
- Confirm startup reports cache budget and that generation does not stall on
  repeated expert misses for a small interactive prompt.
- After changing model-map or memory accounting, test automatic sizing, an
  impossible large target such as `--ssd-streaming-cache-experts 500GB`, and
  `--ssd-streaming-cache-experts 1`. The large target must be reduced below
  the final memory-guard budget instead of failing or pressuring the machine
  into swap. The one-slot run must select direct per-layer reads and complete
  correctly without pretending that the selected-expert cache can hold one
  token's routed set. Preserve the startup lines showing the effective cache,
  global or per-layer decode map, and total planned memory.
- If streaming cache internals changed, test the same prompt twice and compare
  first-token/logprob sanity between runs.
- Cache and I/O optimizations must not change routed expert counts, weight
  precision or activation precision. With the same model and prefill chunks,
  require identical complete logits and deterministic output across cache
  policies. Test numerical-kernel changes separately against a reference.
- Run `MTL_DEBUG_LAYER=1 make test-metal-ssd-experts` on an idle Metal host.
  It exercises all eight routed slots through hits and evictions, requires byte-identical
  outputs with different cache capacities, and replaces more than 4,096
  layer mappings while retaining a separate auxiliary model mapping.
  For cached-batch changes, also run
  `MTL_DEBUG_LAYER=1 ./tests/test_metal_ssd_experts --full-glm-shape`.
  This uses 6144/2048 expert dimensions, repeated batch sizes and
  evictions, and checks intermediate activations and output byte-for-byte.
  Include the 255/256/257-token dispatch boundary and an undersized cache.
  Repeat with `DS4_METAL_DISABLE_METAL4=1` to cover the conventional kernels.
- Run a real server coding session with `MTL_DEBUG_LAYER=1`. Irregular context
  lengths must work, not just round benchmark sizes. Preserve validation
  failures and fix their cause; disabling validation is not a passing result.
- On Metal, compare the complete prefill logits with the previous executable
  at 2K/3K and 8K/12K frontiers, with generation and continued prefill between
  them. Exercise initial whole-layer reads, later selected-expert reads, cold
  caches and a mixed-size expert layer. Record initial and continued speed
  separately, including the first decode step rather than only steady speed.
  Save the exact commands and prompt files with each comparison. Equal context
  lengths do not imply equal input tokens. For short tool-result appends, test
  16, 43 and 114 tokens as well, followed by generation: a faster append must
  not merely move its I/O cost into the next decode steps.
- Deny the first static-weight `mlock` in a test build or interposer. Startup
  must leave those weights pageable and continue with correct output. Do not
  confuse this with denying every lock: the existing expert cache also needs
  locked buffers. Keep external memory monitoring enabled; do not deliberately
  trigger system OOM or a GPU watchdog reset.
- Run the section 8 coding-client and prefix-replay checks with a model
  larger than RAM and automatic SSD cache sizing. A resident model pass does
  not exercise cache evictions after tool results.

### SSD Performance Checks

Compare only runs with the same model, cache budget, prompt and restoration
method. Measure first-decode latency after each append as well as steady speed.

Compare with `DS4_METAL_DISABLE_STREAMING_PREFILL_BATCH_SELECTED_ADDR=1` as
an ablation, requiring identical full logits and generated text. Keep cache
misses/application read bytes separate from measured physical SSD traffic.

A stuck `pread`, unopenable GGUF or filesystem wait surviving cancellation is
not a passing timeout test. Stop inference, check the filesystem independently
and repeat the task only after the host is healthy. Do not increase timeouts
or count a pass on another host as resolving that failure.

## 6. Distributed Inference

Distributed code has regressed around route setup, KV snapshots, request IDs,
and split model loading.  Test it whenever distributed, KV, session, or model
loading code changes.

- Prefer `mac-m5max-it` and `mac-m5max-us` for Metal distributed tests.  Use the
  TB5 point-to-point link when it is working; otherwise note that the run used
  WiFi/VPN routing.
- Start workers first, then the coordinator.
- Test a small prompt and a longer prompt.
- Verify the coordinator waits for a complete route and exits cleanly.
- Verify `Ctrl+C` returns control after the current distributed token or chunk
  drains.
- Save and restore a distributed KV snapshot if that code changed.

## 7. Disk KV Cache

Disk KV cache bugs are high impact for server users.

- Start the server with:
  `./sf-m5-server --ctx 100000 --kv-disk-dir /tmp/sf-m5-kv --kv-disk-space-mb 8192`.
- Run the same request twice and verify the second request hits cache.
- Fill the cache enough to trigger eviction; verify the newly-written entry is
  not evicted and useful anchors are retained.
- Test rejection of incompatible checkpoints when model, quantization, context,
  or raw/compressed KV layout changes.

## 8. Server APIs

The server must keep compatibility across OpenAI, Responses, and Anthropic
clients.

- Test OpenAI chat completion, OpenAI Responses, and Anthropic messages.
- After tool-parser changes, run `make test-frontends` and
  `make test-session-state`. These targets do not load model weights. Repeat
  the frontend suites with ASan/UBSan for parser and buffer changes.
- Split tool-call closing delimiters at every byte boundary; sampled argument
  text must not become greedy syntax merely because a token ends in `<`.
  Literal thinking/tool markers inside arguments must not end the call. Check
  ordinary HTML entities, literal closing-wrapper escapes, and repeated escape
  spellings through rendering, parsing, streaming and canonical history replay.
- Truncate a tool argument using a small output budget and an explicit client
  stop, with and without streaming. Preserve `length` versus `stop`, never
  invent a complete action from an unfinished argument, and do not retry after
  a client stop. Model-error recovery must share the original output budget;
  usage includes the failed attempt. Partial SSE arguments may remain partial.
- Run a real Pi or other coding-client read/write/edit/build/test loop with
  `--mtp`, in default and exact-sampling modes. Discard unseen speculative
  suffixes after tool/stop markers. Exact sampling must resample when the
  parser changes sampling mode; default opportunistic decoding should retain
  already-verified greedy drafts across that change. Check tool-result
  continuation through all three API formats. Responses requires full input
  replay, not an unsupported `previous_response_id`.
- Exercise actual `sf-m5-server` coding sessions, not only isolated HTTP
  requests. Use Pi, OpenCode or another supported coding client
  for several read/edit/build/test rounds, including a harmless tool failure
  and recovery. Grow the conversation past 4K tokens and continue it.
  Capture `--trace` and check tool IDs, raw tool replay, rendered prompts,
  cache source, matched-prefix length and continued-prefill size after each
  tool result. An unchanged history should retain its reusable prefix;
  investigate repeated full prefills or unexplained canonicalization rebuilds.
  Conversely, editing an earlier message must invalidate the changed suffix.
  Compare a continued request with a fresh replay of the same full history,
  checking tool arguments, coherent output and context isolation. Record any
  necessary rebuild and its latency rather than counting a working tool alone
  as proof that prefix matching works.
- With vision enabled, run `python3 tests/test_server_vision_cache.py --url
  http://127.0.0.1:8006 --output /tmp/vision-cache-qa` against an otherwise idle
  server, with ordinary and batched sessions.
  Appending an image must retain the matching text/image prefix; replaying old
  images must reuse their encoder output. Changed, removed or reordered old
  images must not reuse incompatible KV. Include visible-history replay that
  omits hidden reasoning, concurrent requests, and a roughly 50K-token prefix
  (`--archive-lines 4200 --append-only`, with a sufficiently large `--ctx`).
- Run `python3 tests/test_server_vision_agent.py --url http://127.0.0.1:8006
  --pi /path/to/pi --output /tmp/vision-agent-qa`. Pi must
  actually read the two images, edit the program and pass the independent
  output checks through Chat Completions, Responses and Anthropic. Image tool
  results must arrive as images, not disappear or become literal placeholders.
  Check cached-token accounting after every image-bearing tool continuation.
- Test SSE streaming with thinking enabled and disabled.
- Test keepalive during long prefill and confirm clients do not time out.
- In batched mode, close clients while their requests are queued, prefilling,
  and streaming decode. Repeat across OpenAI chat, Responses, Anthropic, and
  completions. Abandoned work must stop at the next backend-safe boundary, and
  a valid request after each cancellation must complete normally.
- For the repeatable chat-completions cancellation and slot-reuse gate, run
  `python3 tests/test_server_batching.py --url http://127.0.0.1:8006 --pairs 2
  --workers 4 --case short-sampled --max-tokens 12 --cancel-first 4`. Then run
  at least twelve short four-request waves against the same four-slot server.
  Every pair must remain deterministic and the server must answer `/v1/models`
  after malformed JSON and an over-context request.
- Test `--trace` and confirm rendered prompts, cache decisions, generated text,
  and tool-parser events are useful without leaking unrelated state.

For an unterminated tool call, capture raw model output, source revision,
output budget and stop reason before blaming inference, parsing or memory.
Literal-marker copying needs both deterministic parser tests and real-model
checks: the model can change the text before the parser sees it.

Check speculative stop-boundary rewinds separately. Record any required
prefix rebuild and its latency.

## 9. Download Script And Model Files

- Test `./download.sh` in a temporary directory so local weights are not
  overwritten.
- Test one Nano target and one Flash target enough to verify URL, resume,
  Hugging Face CLI behavior, file naming, and symlink policy.
- Verify legacy removed targets fail clearly.
- Verify README model names match the script and Hugging Face repository.

## 10. Performance And Power

- Run `sf-m5-bench` on the release machine and compare with tracked CSV baselines.
- Test `--power 100` is not throttled.
- Test `--power 50` visibly reduces duty cycle in CLI, server, eval, and
  bench where practical.
- Confirm context buffer size, raw KV rows, compressed KV rows, and mmap behavior
  match expectations for 32k, 100k, and any release-advertised context size.

## 11. Speed Regression

Performance is a release gate. A correct result that is unexpectedly much
slower still needs an explanation before release.

Use the same commit, GGUF checksum, prompt, context frontier, generated-token
count, power setting, and backend flags as the reference run. Let the machine
become idle, discard the first warm-up run, then record the median of three
runs. Do not compare different model checkpoints or quantizations. For batched
tests, record aggregate and per-session decode speed.

- A slowdown over 5% requires a clean rerun and investigation.
- A repeatable slowdown over 10% in prefill, decode, or aggregate batched
  decode is a release blocker unless the change and tradeoff are documented.
- Keep the complete `sf-m5-bench` CSV. A single short-prompt average is not
  enough to detect a context-dependent regression.
- For speculative decoding, retain the generated text and draft-acceptance
  statistics. Repetition loops can inflate throughput; a faster bad answer is
  not a win. Separate changed continuation/acceptance from kernel cost using
  matched teacher-forced ordinary-decode measurements. Test code and prose.
- Compare startup time and peak memory as well as tokens per second when model
  loading, caches, streaming, or temporary arenas changed.
- Run the batch tests in section 4. Fast single-session decode does not
  substitute for aggregate multi-session throughput.

### Metal Kernel Gates

For M5 dense-kernel changes, run `MTL_DEBUG_LAYER=1 make test-metal-dense-mpp`.
It checks Q8 decode and Q4_0/Q4_K prefill against exactly representable CPU
dots, including repeated calls, partial token tiles and untouched output tails.
Keep host threadgroup allocations in sync with kernel staging: the dense
double-buffered TensorOps kernel needs 8 KiB, not 4 KiB.

For M5 routed-prefill changes, run `make test-metal-moe-prefill`. It compares
gate/up, FP16 intermediate, expert partials and final outputs against the
unpacked path, including empty experts, tile tails and scratch reuse.
Then build `make metal-prefill-variant-bench metal-decode-schedule-bench` and
use a resident model for interleaved full-logit checks:

```sh
speed-bench/metal_prefill_variant_bench -m "$MODEL" \
  --prompt-file speed-bench/promessi_sposi.txt --prefix-tokens 2048 \
  --warmup-tokens 2048 --candidate-env DS4_METAL_DISABLE_ROUTED_MPP_PACKED
speed-bench/metal_prefill_variant_bench -m "$MODEL" \
  --prompt-file speed-bench/promessi_sposi.txt --prefix-tokens 16384 \
  --initial-tokens 12288 --warmup-tokens 2048 \
  --candidate-env DS4_METAL_DISABLE_ROUTED_MPP_PACKED
speed-bench/metal_decode_schedule_bench -m "$MODEL" \
  --prompt-file speed-bench/promessi_sposi.txt --prefix-tokens 8192 \
  --ctx 9216 --tokens 256 --candidate-env DS4_METAL_DISABLE_ROUTED_MPP_PACKED
```

Here `control` is the default fast path; `candidate` disables packing.
Require exact logits and no decode regression. Packing is an M5
resident-prefill optimization; test streaming and conventional kernels
separately when their dispatch or shared buffers change.

Also compare ordinary MXFP4 TP with and without
`DS4_METAL_DISABLE_ROUTED_MPP_PACKED=1`, using Promessi Sposi at 2K/4K/8K/16K
live frontiers. Repeat in reversed order and compare full frontier logits.
Investigate fresh-process variability with GPU/CPU clocks, temperature and
concurrent activity recorded. Require repeatable controls before attributing
small differences to a kernel. Include the matching official-continuation
fixture, not just a timing prompt.

Require `MTL_DEBUG_LAYER=1 make test-metal-moe-prefill` on both M5s. This covers
packed MXFP4 prefill, both expert-ownership halves, tiny batches and the actual
4096/2048/4096 static shapes. Static two-to-six-row outputs must be exact against
per-row decode. The synthetic static-shape model uses about 3.2 GiB of memory.
`DS4_METAL_DISABLE_TP_BATCH_MOE=1` restores per-row verifier experts for diagnosis;
`DS4_METAL_DISABLE_M5_TP_MXFP4_STATIC=1` disables the static specialization.
Neither is needed to enable the fast path.

Repeat the physical TP session oracle with two, four and six sessions. Do not
set `DS4_TEST_SKIP_MIXED`: ordinary decode and the mixed continued-prefill step
must both match full serial logits exactly. Check that the final TP residual
update is flushed before the output head; argmax agreement alone cannot catch
a stale residual.

## 12. Release Sign-off

Do not sign off until:

- macOS Metal passed for every released Mistral 5 GGUF.
- Official continuation quality gates passed.
- Metal, CPU-only, and test builds completed without compiler warnings.
- Disk KV cache was exercised.
- Server API streaming was exercised.
- The speed-regression gate passed, with any skipped baseline or intentional
  slowdown documented.
- Metal 2/4/8/16-session exactness and forced fallback gates passed.
- Physical Metal TP batching passed when TP is part of the release.
- Any skipped item is written down with the reason.
