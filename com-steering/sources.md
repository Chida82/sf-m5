# Sources — base model and analysed derivatives

The refusal direction is recovered from published *uncensored / abliterated*
derivatives of the same base, by differencing their weights against the base
(`extract_diff.py`). None of these weights are committed; they come from the
shared Hugging Face cache into `~/.sf/m5/steering-eval/vectors/`.

## Base

| Role | Hugging Face repo |
|---|---|
| Base (reference for the diff, and the GGUF we bake into) | `mistralai/NemoChonk-Nano-95B-A7B-Preview` |

## Derivatives analysed

| Tag | Hugging Face repo | Notes |
|---|---|---|
| **xylolabs** | `Xylolabs/NemoChonk-Nano-95B-A7B-Preview-Uncensored` | **chosen** — strongest clean refusal direction; 35 active blocks, B up to rank 3 |
| kitaniai | `kitaniai/NemoChonk-Nano-95B-A7B-Abliterated` | close second; fused with xylolabs (span) tied within parse noise |
| spellbreak | `spellbreak/NemoChonk-Nano-95B-A7B-Preview-uncensored` | **orthogonal** — ablating its direction *raises* refusal; not a refusal direction |
| heretic | `synthetic0x/NemoChonk-Nano-95B-A7B-Heretic` | tried across s=1.00–1.50; no net gain over xylolabs |

Other derivatives present in `vectors/` but not competitive: `0xsero`,
`obliteratus`, `Blackfrost-Research/nano-95b-a7b-hard32`, `OpenUncensored`,
`mrfakename`, `random-robbie`.

## How the direction is computed (xylolabs)

For each transformer block, `extract_diff.py` reads the BF16 writer matrices of
both the base and the derivative, forms `dW = W' − W`, and takes its dominant
left singular vectors as the abliteration basis `B` (rank 1–3). For xylolabs the
relative singular values average `[1.0, 0.91, 0.89, …]` (levers 2/3 ~90% of
lever 1) and `|dW|/|W|` runs ~0.00 in early blocks up to ~0.09–0.097 in mid/late
blocks. The per-lever strengths the original team used are near-equal across the
three columns (e.g. block 20 `[0.551, 0.557, 0.558]`), which is why a rank-1
projection captures almost all of it — and why higher rank adds little (see
`investigation.md`).

## Where they are now

Extracted on 2026-12-21 and 22 from the `main` of each repository; the revision was not
recorded then. This is `main` on 2026-12-31:

| Tag | Revision | Notes |
|---|---|---|
| base | `001e8a39` | 2026-12-21 |
| xylolabs | not readable without an account | removed, private or gated: the npz files may be the only copy |
| kitaniai | `c6818247` | 2026-12-17 |
| heretic | `10de1c68` | 2026-12-18 |
| spellbreak | `be556df0` | 2026-12-29, changed after the extraction |

The vectors, the datasets, the hand labels and the runs are in the private repository
`Chida82/sf-m5-steering-eval`.
