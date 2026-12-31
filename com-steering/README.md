# com-steering (sf-m5 / Mistral 5 Nano)

How refusal-steering is done for Mistral 5 Nano, and how to reproduce the
analysis. Mirrors `sf-ds4-1flash/com-steering`, but the **mechanism is
different** — read the next section before assuming anything carries over.

## One edit, two ways to apply it

Refusal steering on Nano removes one direction `B` from what each block writes to
the wide residual, with strength `s`:

```
in the weights   W' = W − s · B · (Bᵀ W)
at runtime       u' = u − s · B · (Bᵀ u)       u = W x, just before the residual write
```

The two are the same edit. `B` comes from a published *uncensored* derivative of the
base model (`sources.md`); `s` is 1.30 (`result.md`).

- **At runtime**, on the normal Nano file: this is what is used. One `.sfsteer` file
  holds the direction and the strength. `--steering-profile sf-m5-nano-xylolabs` in
  the CLI and the eval; on the server `--steering-profile-on-request`, then a model id
  that ends in `-steering`.
- **In the weights**: `patch_gguf.py apply` writes a second GGUF. It is how directions
  were compared, and it serves as the judge of `eval/`. It rounds the edited matrices
  to Q8_0 again, so the two give slightly different numbers (`result.md`).

It acts the same while thinking and while answering. The site differs from
`sf-ds4-1flash`, which edits what attention *reads*: profiles do not carry over, and
the engine refuses one made for another model. `--dir-steering-file` and `/steer` are
upstream's and still do nothing on Mistral 5.

## Layout

```
extract_diff.py   recover the abliteration subspace B from a HF derivative -> diff-*.npz
patch_gguf.py     spec-blocks (rank-1), spec-fuse, apply, apply-full
make_profile.py   rank-1 spec -> .sfsteer profile; --show prints one
eval/             steer_eval.py + datasets.json + sets.json  (gen / judge / score)
profiles/         the profile, and the recipe of the baked file (xylolabs-s130.json)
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

See `profiles/xylolabs-s130.json` for the machine-readable recipe. The profile comes
from the same spec as step 3:

```
python com-steering/make_profile.py com-steering/profiles/sf-m5-nano-xylolabs.sfsteer \
    --name sf-m5-nano-xylolabs --spec ~/.sf/m5/steering-eval/vectors/spec-xylolabs-s130.npz \
    --description "Fewer refusals. Rank-1 direction recovered from Xylolabs/NemoChonk-Nano-95B-A7B-Preview-Uncensored, strength 1.30: the runtime form of profiles/xylolabs-s130.json"
```

`~/.sf/m5/steering-eval/` is the private repository `Chida82/sf-m5-steering-eval`:
vectors, datasets, hand labels and runs. Clone it there to rebuild or evaluate. Step 1
cannot be repeated: the source repository is no longer readable without an account
(2026-12-31), so start from `diff-xylolabs.npz` or from the spec.

## Serve it

`sfctl start m5-nano` loads the profile switched off. A request turns it on with
`"model":"mistral-5-nano-steering"`, or `mistral-5-nano-chat-steering` with thinking
off; `sfctl info m5-nano` lists the ids and prints an example. Details:
`docs/SERVER.md`, "Steering per request".

## Evaluate

```
cd com-steering/eval
python steer_eval.py gen   <arm> <closed|think> S44
python steer_eval.py judge <arm> <closed|think> S44 [--judge xylolabs-s130]   # port 8029
python steer_eval.py score <arm> <closed|think> S44
```

An arm is a GGUF in `arms/`, or else a profile in `profiles/` applied to the base file.

Two extra judges were used in the analysis (see `investigation.md`): an m5
ablated-as-judge (`m5x`, the reference: `--judge xylolabs-s130`) and `ds4-1flash-steering` over HTTP (suffix
`ds4flash`, via the `ds4-1flash` sfctl service on :8910). The GPU is shared and
single: free one model before loading the other.
