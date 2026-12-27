# Models and Vision

[README](../README.md) | [Getting started](../README.md#build)

DwarfStar is not a general GGUF runner. Use the download targets below: other
GGUFs may have unsupported tensor layouts, metadata, or quantization mixes.
Run `./download.sh --help` for filenames and all available targets.

Public downloads work without a token. If the script asks for `hf`, install it
with `python3 -m pip install -U huggingface_hub hf_xet` and repeat the same
command. The script uses `HF_TOKEN` or your cached Hugging Face login if present.

## Mistral 5

The two NemoChonk previews are [Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(95B, 7B active) and [Flash](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)
(422B, 24B active). Both use the same code on Metal.
The HTTP server speaks Mistral's native tool syntax.

If you have 128 GB, I would start with Nano and leave the experts in
MXFP4, the format Mistral ships. On a 64 GB Mac you can save almost 9 GiB
by converting just the down projections to Q2_K. This makes a surprisingly
small difference to the model. Quantizing the up projections as well is
quite a different story. See [the measurements](MISTRAL5.md).

Run `./download.sh` to see the choices without downloading
anything. For instance, on a 64 GB Mac I would run

```sh
./download.sh nano-balanced
./sf-m5 -m gguf/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-Q2_K.gguf --ctx 8192
```

Only `nano-best` updates `mistral5.gguf`; run the others with `-m gguf/<file>`.

Pick one GGUF from [Nano](https://huggingface.co/antirez/mistral-5-nano-gguf)
or [Flash](https://huggingface.co/antirez/mistral-5-flash-gguf). `flash-live`
is [ours](https://huggingface.co/chida82/mistral-5-flash-live-gguf): `flash-best`
without the weights that cannot matter, for `sf-m5` only (`SSD_STREAMING.md`). All
include Q8_0 dense projections, MTP and the model's BF16 image encoder.
Even `best` uses Q8_0 for the dense weights. It keeps both routed expert
matrices in Mistral's original MXFP4.

| Download target | Size | Expert up | Expert down |
| --- | ---: | --- | --- |
| `nano-best` | 54.49 GiB | MXFP4 | MXFP4 |
| `nano-balanced` | 45.66 GiB | MXFP4 | Q2_K |
| `nano-compact` | 36.82 GiB | Q2_K | Q2_K |
| `nano-tq2` | 33.76 GiB | TQ2 | TQ2_5 |
| `nano-smallest` | 33.76 GiB | IQ2_XXS | Q2_K |
| `flash-live` | 197.43 GiB | MXFP4 | MXFP4 |
| `flash-best` | 226.32 GiB | MXFP4 | MXFP4 |
| `flash-balanced` | 147.41 GiB | Q2_K | Q2_K |
| `flash-tq2` | 133.75 GiB | TQ2 | TQ2_5 |
| `flash-smallest` | 133.75 GiB | IQ2_XXS | Q2_K |

For the smallest size on either model pick `-tq2` with a current build of
DwarfStar. It improved on the original `-smallest` file at the same size
in our [quality tests](https://github.com/antirez/ds4/blob/main/gguf-tools/ds41-fit/README.md). We kept
`-smallest` for older builds. Both files include the predictor and vision.

Allow extra space for the context and working buffers. Even the smallest
Flash needs SSD streaming on a single 128 GB machine. I would start with
`flash-balanced` there. It saves 79 GiB over `best`. If you want
to keep more experts in RAM, `flash-tq2` saves another 14 GiB.

On Nano I would try `--mtp` first. The predictor is in the same file.
On the [short code test](MISTRAL5.md#generating-text-with-nano) we got
about 83 tokens/s on the M5 Max.
How much it helps depends on what you are generating.

### Converting the weights

Build DwarfStar for your machine first. To convert Nano, run the following
from the project directory with the Hugging Face CLI installed.

```sh
name=NemoChonk-Nano-95B-A7B-Preview
mkdir -p gguf
hf download "mistralai/$name" --local-dir "$name"
make -C gguf-tools quants-shared
python3 gguf-tools/mistral5_convert.py --src "$name" --quant q8_0 \
    --expert-quant mxfp4 --embed-vision --out "gguf/$name-Q8_0-MXFP4.gguf"
```

For Flash set `name=NemoChonk-Flash-422B-A24B-Preview` before downloading
and converting. For the smaller Nano change `--expert-quant` to
`mxfp4-q2_k` and use a different output name. For either two-bit recipe,
[calibrate the up projections](MISTRAL5.md#calibrating-the-two-bit-files).
The default without calibration is useful for comparisons but loses quality.

### Running it

```sh
# Nano on a Mac, with a picture.
./download.sh nano-best
./sf-m5 --metal -m gguf/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf \
    --ctx 32768 --image photo.jpg -p 'What can you see?'
```

The same model files work with `sf-m5-server`. The CLI and server find the
image encoder automatically. If you have an older text-only GGUF, use
`--vision FILE` with the matching encoder. An explicit `--vision` also
overrides the built-in one. Two-rank `--tensor-parallel` is available on Metal.

For prefill the default batch is 2,048 tokens in memory and 4,096
with SSD streaming. On a single GPU we try smaller batches when
memory is tight. You can set the batch size with `--prefill-chunk`.
Smaller batches can involve a lot more disk reads. See the
[prefill measurements](MISTRAL5.md#prompt-processing).

The default reasoning effort is high. Use `--think-low` or `--think-max`
to change it. With `--nothink` we omit the reasoning request, but the
model can still decide to reason. Sampling defaults are temperature 1,
top-p 1 and min-p 0.05 on Nano and Flash. We found that this cuts down on
stray words in other languages, especially in long replies. You can try
Mistral's recommended setting with `--min-p 0.005`. Use `--temp 0` for
greedy decoding.

## Vision

PNG and JPEG input works in the CLI and HTTP server on Metal. The encoder
must match the model. Use `/read image.png` in the CLI, `--image FILE` for a
one-shot prompt, or the [server image API](SERVER.md#images).
