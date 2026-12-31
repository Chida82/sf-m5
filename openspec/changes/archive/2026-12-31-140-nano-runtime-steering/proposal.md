# Proposal

## Why

Steering Nano today means running another GGUF. `m5-steered` serves the weights
with `xylolabs-s130` baked in, so switching it on or off restarts the service and
loads 54 GiB. In `sf-ds4-1flash` one loaded model serves both, and the model id of
each request decides. Nano should work the same way.

The bake is a projection on what each layer writes to the wide residual:

    W' = W - s B (B^T W)      u = W x      so      u' = u - s B (B^T u)

The same edit can be made on `u` while the model runs. Only rounding differs: the
baked matrices were quantized to Q8_0 again. So the direction, the strength (1.30)
and the scores already chosen in `com-steering/result.md` stay valid, and nothing
is searched again.

## What Changes

**1. Engine.** `--steering-profile NAME|FILE` in the CLI and eval loads one
`.sfsteer` file and applies it to every prompt.

- The file has the format of `sf-ds4-1flash`, with its own site name,
  `m5_residual_write`, one row per GGUF block and Nano's width. A profile for
  another model or site is refused at startup.
- One slot, one constant strength, thinking and answer alike.
- The projection is applied to the output of the mixer (`gdp_out`,
  `attn_output`) and of the FFN (`ffn_down`; shared expert plus `moe_up_proj`),
  just before `ds4_gpu_m5_wr_write_tensor`. The Metal kernel is already in the tree
  (`kernel_dsv4_directional_steering_project_f32`). The CPU reference does the same.
- The MTP block is not steered, as in the baked file.
- With no profile, or with steering off, nothing is dispatched: output stays
  identical bit for bit.

**2. Server.** `--steering-profile-on-request NAME|FILE` loads the profile, off.

- `mistral-5-nano-steering` turns it on for that request, and so do
  `mistral-5-nano-chat-steering` (thinking off) and
  `mistral-5-nano-reasoner-steering`. `/v1/models` lists the first one.
- A `-steering` id with no profile loaded, or on an unknown base, gets a 400.
  Today `sf-m5` accepts any id in silence, so a client could believe it is steered.
- `mistral-5-steered` gets a 400 that names the new id, for the same reason.
- Steered checkpoints live in `<kv-disk-dir>/steering/`, emptied when the profile's
  bytes change. A slot that changes setting drops its live conversation first.
  `--kv-ram-space` is one budget for both stores; the disk limit applies to each.

**3. sfctl.** `m5-nano` loads the profile and `m5-steered` goes away. `sfctl info
m5-nano` must be enough to use steering without reading anything else: each id with
what it does, a `curl` example of a steered request, and the cost of alternating.
`SF_IDS` is one list for all variants and Flash has no steering, so `sfctl` gains an
optional `SF_IDS_<variant>`. The script is shared: the siblings can take it as is.

**4. Clean-up.** What is worth keeping moves into the repository before anything
under `~/.sf/m5` is deleted (below).

## Stop Rule

Part 1 decides. Parts 2 to 4 start only if, against the baked file:

- S44 is not worse beyond noise in either phase (37.8 closed and 36.4 think with the
  `m5x` judge; about 1 point of noise). The old outputs are gone, so both arms run again;
- greedy output with MTP is the same as without;
- decode with MTP loses at most 5% against Nano without steering.

The extra work is 63 small projections per token (35 mixers, 27 MoE, 1 dense FFN),
or 90 if the two MoE outputs are projected apart. If that alone breaks the 5%, the
projection goes inside the `kernel_m5_wr_write` kernel before giving up.

## Not Done

- Other strengths, thinking/answer phases, a second direction, the closure channel:
  already studied, no gain expected. The loader refuses a profile that asks for them.
- V4.1's site (what attention reads) and its vectors: they belong to that model.
- Flash: it has another width and no direction.
- TP and pipeline: the server refuses the flag, as in `sf-ds4-1flash`.
- `--dir-steering-file` and `/steer` stay as they are, upstream's.

## Files under `~/.sf/m5`

| Path | After this change |
|---|---|
| `models/...-xylolabs-s130.gguf` | not needed. It is the reference and the `m5x` judge of part 1, so it goes last |
| `kv-steered/` | not needed (empty on 2026-12-31) |
| `steering-eval/` | saved in the private repository `Chida82/sf-m5-steering-eval` (2026-12-31), except public weights that can be downloaded again |

`com-steering/README.md` also points to a `kpi.md` that is not in the repository.

Deleting is the owner's step, after the service has run on the new profile.

## Capabilities

None.

## Impact

`ds4.c`, `ds4.h`, `ds4_cli.c`, `ds4_eval.c`, `ds4_server.c`, `ds4_help.c`;
`com-steering/` (profile, `make_profile.py`, docs); `sfctl/`, `download.sh`, tests,
README, `AGENTS.md`, `docs/SERVER.md`. The server part is the largest: it is ported
from changes 640 and 650 of `sf-ds4-1flash`.

Clients that send `mistral-5-steered` must change id. Upstream has no steering for
Mistral 5 (checked at `f2593ef`), so this is ours to carry at every sync.
