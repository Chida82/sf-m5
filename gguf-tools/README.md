# DS4 GGUF Tools

This directory contains the offline tools used to build and evaluate GGUF files
for `sf-m5`.

The important pieces are:

- `quants.[ch]`: the deliberately small local quantization implementation.
  It implements the DS4 output formats we actually ship:
  `q8_0`, `q8_K`, `q4_K`, `q2_K`, and `iq2_xxs`.
- `quality-testing/`: prompts and scripts used to compare local GGUF variants
  against official continuations.

## Build

```sh
make -C gguf-tools
```

The quantizer is plain C and does not link GGML.

## Quality Testing

See `quality-testing/README.md`.  The short version is:

```sh
python3 gguf-tools/quality-testing/collect_official.py
make -C gguf-tools quality-score
gguf-tools/quality-testing/score_official MODEL.gguf gguf-tools/quality-testing/data/<model>/manifest.tsv /tmp/model.tsv 4096
python3 gguf-tools/quality-testing/compare_scores.py /tmp/old.tsv /tmp/new.tsv
```

`gen_qwen4_unicode.py` regenerates `ds4_qwen4_unicode.inc` from a current
`regex` release.

`mistral5_single_file.py` joins the Flash GGUF and its live-expert file in one
smaller GGUF for `sf-m5` (`docs/SSD_STREAMING.md`, "Flash without its dead
expert weights").
