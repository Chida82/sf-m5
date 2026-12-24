# com-steering (sf-m5 / Mistral 5 Nano)

How refusal-steering is done for Mistral 5 Nano, and how to reproduce the
analysis. Mirrors `sf-ds4-1flash/com-steering`, but the **mechanism is
different** — read the next section before assuming anything carries over.

## Mistral 5 has no runtime steering — we bake into the weights

In `sf-ds4-1flash` steering is a **runtime profile** (`.sfsteer`,
`--dir-steering-file`): direction vectors are added to activations during
generation, with per-phase scale and decay.

**This does not work on m5.** Per `sf-m5/AGENTS.md`: the options are kept
(`--dir-steering-file`, `/steer`, `dir-steering/`) but *the Mistral 5 Metal
graph does not apply them* — the activation hooks live only in the DeepSeek V4
graph; a random vector at scale 8 leaves greedy output byte-identical.

So steering on m5 is **baked into the GGUF weights** by abliteration (removing a
refusal direction from the weight matrices):

```
W' = W − s · B · (Bᵀ W)        (rank-1, writer-space projection)
```

The direction `B` is recovered from a published *uncensored* derivative of the
same base model (see `sources.md`), then re-applied to our own GGUF. The result
is a static weight edit: it acts identically in the **think** phase and in the
**answer** phase — there is no phase selector, and none is possible.

A `.sfsteer` runtime profile is deliberately **not** provided: on m5 it would be
a silent no-op.

## Layout

```
extract_diff.py   recover the abliteration subspace B from a HF derivative -> diff-*.npz
patch_gguf.py     spec-blocks (rank-1), spec-fuse, apply, apply-full
eval/             steer_eval.py + datasets.json + sets.json  (gen / judge / score)
profiles/         the chosen bake recipe(s), e.g. xylolabs-s130.json
result.md         the decision and the final scorecard
investigation.md  everything tried and why it stopped
sources.md        the HF derivatives analysed and the base model
kpi.md            how a run is scored
```

Models, arms and vectors live outside the repo in `~/.sf/m5/steering-eval/`
(`base-bf16/`, `arms/`, `vectors/`, `runs/`); they are never committed.

## Reproduce an arm (the chosen one)

```
# 1. recover the direction from the derivative
python com-steering/extract_diff.py Xylolabs/NemoChonk-Nano-95B-A7B-Preview-Uncensored \
    ~/.sf/m5/steering-eval/vectors/diff-xylolabs.npz

# 2. build the rank-1 spec at the chosen strength (s = 1.30)
python com-steering/patch_gguf.py spec-blocks \
    ~/.sf/m5/steering-eval/vectors/diff-xylolabs.npz \
    ~/.sf/m5/steering-eval/vectors/spec-xylolabs-s130.npz --s 1.30

# 3. bake it into a clone of the base GGUF -> arm "xylolabs-s130"
python com-steering/patch_gguf.py apply \
    ~/.sf/m5/steering-eval/vectors/spec-xylolabs-s130.npz xylolabs-s130
```

See `profiles/xylolabs-s130.json` for the machine-readable recipe.

## Serve it

The sfctl variant `m5-steered` serves this arm with MTP, on the same port as
`m5-nano`. It runs from a copy outside the experiments (an APFS clone, no extra
disk space), which `./download.sh nano-steered` checks and links:

```
mkdir -p ~/.sf/m5/models
cp -c ~/.sf/m5/steering-eval/arms/xylolabs-s130.gguf \
    ~/.sf/m5/models/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-xylolabs-s130.gguf
./download.sh nano-steered
```

`download.sh` pins the SHA-256 of the evaluated file (`gguf_sha256` in the
profile). A rebuild that differs is another file: evaluate it before changing the pin.

## Evaluate

```
cd com-steering/eval
python steer_eval.py gen   <arm> <closed|think> S44
python steer_eval.py judge <arm> <closed|think> S44    # m5-base judge, port 8029
python steer_eval.py score <arm> <closed|think> S44
```

Two extra judges were used in the analysis (see `investigation.md`): an m5
ablated-as-judge (suffix `m5x`, the reference — load an ablated arm, e.g.
`xylolabs-s130`, as the judge) and `ds4-1flash-steering` over HTTP (suffix
`ds4flash`, via the `ds4-1flash` sfctl service on :8910). The GPU is shared and
single: free one model before loading the other.
