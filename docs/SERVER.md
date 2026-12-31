# Serving Models

[README](../README.md) | [Client setup](CLIENTS.md)

## Start locally

```sh
./sf-m5-server --ctx 32768
```

The default address is `http://127.0.0.1:8006`. Use `--host 0.0.0.0` to listen
on other interfaces. Restrict access to trusted clients; for an Internet-facing
deployment, put authentication and TLS in front of the server.

`--cors` enables browser cross-origin headers. It does not change the listening
address or provide access control.

The selected build chooses the backend. Pass `-m FILE` for an explicit model.
Use `--chdir /path/to/sf-m5` when starting outside the project directory so
relative runtime files such as Metal kernels can be found.

## APIs

| Endpoint | Use |
| --- | --- |
| `GET /v1/models` | Loaded model information |
| `POST /v1/chat/completions` | OpenAI-style chat |
| `POST /v1/responses` | Responses-style requests and continuations |
| `POST /v1/completions` | Text completions |
| `POST /v1/messages` | Anthropic-style messages |

Names accepted by the model endpoints are compatibility
aliases, not separate loaded models. The GGUF passed at startup selects the model.

`GET /v1/models` and `GET /v1/models/{id}` include `architecture.input_modalities` and `architecture.output_modalities`. Input modalities are `["text", "image"]` when the loaded engine has vision enabled, otherwise `["text"]`; output modalities are always `["text"]`. Compatibility aliases report the same loaded-engine capabilities.

```sh
curl http://127.0.0.1:8006/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistral-5-nano","messages":[{"role":"user","content":"Explain Redis streams."}],"stream":true}'
```

Chat, Responses, and Anthropic support tools and SSE streaming. Reasoning is
returned separately from visible text in each API's native form. Standard
sampling and output-budget fields are supported; explicit request parameters
take precedence over defaults.

The server sends an SSE comment every five seconds during quiet
stretches of generation, for instance when reasoning is hidden.

The default sampling settings are temperature 1, top-p 1, and min-p 0.05.
Use `think:false`, a disabled
thinking object, or a non-thinking model alias for direct answers.

Words in a message, a tool result or a tool description that spell a control
token, such as `[INST]` or `[/THINK]`, reach the model as plain words. A file
cannot end its own tool result or open a new instruction, and a client cannot
steer the template by writing these tokens: use the request fields.

A model can get stuck repeating the same passage while it reasons, and go on
until the output limit. When the reasoning repeats a passage of up to 2,048
tokens word for word, at least three times and for at least 384 tokens, the
server adds a short sentence that says so and closes the reasoning; the model
then answers. The sentence is visible in the reasoning, and the log says
`closed a reasoning loop`. Answers and tool arguments are left alone, and so is
a reasoning that goes in circles with different words. `--no-loop-escaping`
switches this off.

## Multiple sessions

```sh
./sf-m5-server --ctx 4096 --batched-session 4
```

Without `--batched-session`, there is one resident session. With it, the server
preallocates independent KV states and queues requests when all slots are busy.
Choose context and slot count together: a context that fits once may not fit
four times. Idle slots can be cached before reuse; active requests are not evicted.

Where the model supports it, the slots share one prefill workspace instead of
each keeping its own, so an extra slot costs only its caches. The startup line reports both figures.

Fallback executes the rows separately. It provides concurrency and scheduling
fairness, not the aggregate speedup of native batching. Native grouping may
change floating-point reduction order slightly.

Long prefills yield to active decoders in bounded intervals, normally 128
tokens. `--mixed-prefill-quantum N` changes that interval for testing.
Session-batched serving uses ordinary target decoding; MTP is not used while
session batching is active.

## Steering per request

```sh
./sf-m5-server -m gguf/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf \
  --steering-profile-on-request sf-m5-nano-xylolabs
```

`--steering-profile-on-request NAME|FILE` loads a steering profile
(`com-steering/`: Nano refuses less) and leaves it off. A request turns it on by
ending its model id in `-steering`:

| Model id | Thinking | Steering |
|---|---|---|
| `mistral-5-nano` | on | off |
| `mistral-5-nano-chat` | off | off |
| `mistral-5-nano-steering` | on | on |
| `mistral-5-nano-chat-steering` | off | on |

```sh
curl http://127.0.0.1:8006/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistral-5-nano-steering","messages":[{"role":"user","content":"..."}]}'
```

The ending only adds steering: thinking fields and `reasoning_effort` work as with
the plain id. `/v1/models` lists the `-steering` ids only while a profile is
loaded. Requests without the ending run the unsteered model, with the same output
as a server without a profile.

A `-steering` id on a server without a profile, or on an unknown base id, gets a
400, so a client never believes it is steered when it is not. `--steering-profile`
belongs to the CLI and the eval; the server refuses it, and refuses the profile
with tensor-parallel and distributed roles.

A conversation in memory belongs to one setting. With one session, a client that
alternates steered and plain requests has its prompt read again at each change,
unless the disk cache holds it; `--batched-session 2` keeps both in memory, without
MTP. The log line of a steered request carries `STEER`, the trace `steering: on`.

## Images

The Mistral 5 GGUFs include the encoder; the server loads it at startup.
For an older text-only GGUF, pass the matching `--vision FILE` as described in the
[model guide](MODELS.md#vision).

OpenAI chat and Responses accept inline PNG/JPEG data URIs. Anthropic accepts
base64 image sources. Remote URLs and server-side file paths are rejected.
Image blocks preserve their order. A request can contain up to 256 images
and the HTTP body can be at most 64 MiB, including base64 overhead.

For replays the server keeps a cache of image embeddings.
It grows on demand up to 1/128 of physical memory, with a minimum budget
of 128 MiB and a maximum of 1 GiB.

## Disk KV cache

Disk caching saves useful prefixes across slot reuse and server restarts:

```sh
./sf-m5-server --ctx 100000 \
  --kv-disk-dir /tmp/ds4-kv --kv-disk-space-mb 8192
```

Clients can resend complete conversation histories. The server first tries
the live token prefix, then compatible rendered-text prefixes from disk, and
prefills the new suffix. With multiple slots, each slot has its own live state;
disk is the additional persistence layer, not the only way to retain sessions.

Most checkpoints are never read again, and writing them wears the SSD. With
`--kv-ram-space 8GB` (or `512MB`; default 0, off) new ones stay in RAM and
reach the disk only when they are reused, when they are 20000 tokens or longer
and have to leave RAM, or when they are too large for it. The live conversation
is still saved at shutdown; other short checkpoints not reused by then are
lost. The space is taken as it fills. It is ordinary memory, not GPU memory, but
both come from the same RAM.

While it reads a long prompt the server also saves a checkpoint every 10,240
tokens (`--kv-cache-continued-interval-tokens`, rounded up to the alignment), so
a prompt that changes near its end restarts from the last checkpoint before the
change. With `--ssd-streaming` use 16384: Flash reads 8,192 tokens at a time and
other intervals slow the first reading. Prompts with images, and engines started
with a `--prefill-chunk` that is not a multiple of 2,048, get none. With
`--kv-ram-space`, a checkpoint that a longer one continues leaves RAM without
being written, and of those larger than half the space only the last one of the
prompt is saved.

When the disk budget is full, the checkpoint with the lowest score is deleted:
`(reuses + 1) * tokens^0.9 / size`, halved every 6 hours since its last use.
Checkpoints taken in the middle of a conversation count half of the others.

TP cache loading rebuilds the saved token prefix on both ranks. It is not an
instantaneous restoration of both GPUs. Pipeline loading redistributes the
saved layer state over its route.

Defaults are intended to avoid saving fragile token boundaries. For unusual
workloads, the controls are `--kv-cache-min-tokens`,
`--kv-cache-cold-max-tokens`, `--kv-cache-continued-interval-tokens`,
`--kv-cache-boundary-trim-tokens`, and `--kv-cache-boundary-align-tokens`.
Check `./sf-m5-server --help` for their defaults.

Quantization variants may share compatible prefixes. Add
`--kv-cache-reject-different-quant` for same-quant reuse only.
Cache files contain prompt text and model state: treat the directory as
private. It is disposable; stop the server before clearing it.

With `--steering-profile-on-request`, steered requests use only `<dir>/steering/`
and plain ones only `<dir>` itself. `<dir>/steering/PROFILE` records the SHA-1 of
the profile: when the profile changes, the next start deletes the checkpoints
(`<40 hex>.kv`, nothing else) in that folder. Each of the two stores applies
`--kv-disk-space-mb` on its own, so together they can take twice as much;
`--kv-ram-space` is one budget for both.

## Log files

The server logs to stderr. With `--log-max-mb N`, when stderr is a file it is
checked at startup and every 24 hours: past N MB it becomes `<log>.1.gz` and the
server goes on in a new file. At most 10 files are kept, the current one and nine
copies, `.9.gz` the oldest. Read them with `zless`, search them with `zgrep`.

## Tool history and debugging

The server preserves sampled tool blocks and assigns
unguessable tool IDs. Replaying those IDs avoids retokenizing a differently
formatted JSON history. The bounded replay map can be stored in cache files.
When exact replay is unavailable, canonical rendering may require rebuilding
part of the prefix.

`--tool-memory-max-ids` bounds this map.
`--disable-exact-dsml-tool-replay` disables it for diagnostic comparisons.
Use `--trace /tmp/ds4-trace.txt` to record prompt rendering, cache decisions,
generated text, and tool-parser events. Traces can contain sensitive content.

Cache formats are implementation details. The current header and extension
definitions are in [ds4_kvstore.h](../ds4_kvstore.h) and
[ds4_kvstore.c](../ds4_kvstore.c); model-specific payload handling is in
[ds4.c](../ds4.c).
