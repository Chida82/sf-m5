# Mixed GGUF Splicing

This directory contains a small GGUF splicer for experiments where only some
routed-expert layers are upgraded from one quantization to another.

The tool does not dequantize or requantize weights. It reads two compatible
GGUF files, uses the first one as the base, and copies selected routed-expert
tensors from the second one. All other tensors remain byte-for-byte identical to
the base file.

## Usage

```bash
python3 gguf-tools/mixed/splice_mixed_expert_layers_gguf.py \
  --base /path/to/BASE.gguf \
  --donor /path/to/DONOR.gguf \
  --q4-layers 37-42 \
  --out /path/to/MIXED.gguf
```

Use `--dry-run` first to check the selected tensors and expected size delta.
Use `--force` only when you really want to overwrite the output file.

Layer ranges can be changed without editing the script:

```bash
--q4-layers 0-2,40-42
```
