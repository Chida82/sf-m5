# Proposal

## Why

With `128` the experts that have many zeros are on the disk twice: whole in the
GGUF, where nobody reads them any more, and packed in the live-expert file. The
owner asked for one GGUF with the packed form only, and whether it is as fast as
the two files or faster.

## Measured before building (2026-12-27)

The order of the experts on the disk does not matter. Random experts, eight
threads, file cache emptied first, no expert read twice, three runs:

| Layout | 6 experts at a time | 200 at a time |
|---|---:|---:|
| as in the GGUF (not at a page boundary, `up` 3 GB from `down`) | 13.0 GB/s | 13.9 GB/s |
| at a page boundary | 13.0-13.3 | 14.0 |
| `up` next to `down`, two reads | 12.3-13.2 | 13.1-13.9 |
| `up` next to `down`, one read | 12.8-13.1 | 13.8-13.9 |

So the file keeps the banks of the GGUF, and there is no speed to expect from it.

## What Changes

- `gguf-tools/mistral5_single_file.py` writes the new GGUF: every tensor as it
  is, the expert banks without the packed experts, and the live-expert file as
  the last tensor, `live.experts`. It reads everything back and compares it.
- The engine reads it. The banks have fewer experts than the model, so an expert
  is found by its place among the whole ones. Without `--ssd-streaming`, on the
  CPU, or with less than 24 GB of expert cache it stops with an error.
- The file is public on Hugging Face, `chida82/mistral-5-flash-live-gguf`, and
  `./download.sh flash-live` fetches it. The `m5-flash` service uses it.
- `make cpu` links again: `--write-live-experts` (`118`) had no CPU version.

## Results (Flash, 70 GB of experts, `--mtp`)

| | Two files | One file |
|---|---:|---:|
| Space on the disk | 266.9 GB | 212.0 GB |
| Code, 400 tokens | 23.2, 23.5 tokens/s | 23.5, 23.5 |
| Italian, 400 tokens | 23.0, 22.9 | 23.2, 23.2 |
| Prompt of 10,000 tokens | 303, 320, 310 | 342, 313, 319 |
| Server: code / English / Italian | 22.5 / 22.9 / 22.9 | 22.4 / 22.9 / 22.8 |
| Locked memory on the server | 96.6 GiB | 96.6 GiB |

Same speed. Same logits after a prompt of 3,127 tokens with 2,100 experts, same
text in every answer, image included.

In blocks 5, 9 and 11 all 512 experts are packed. The first version of the file
had three empty banks there, and the engine then did not find the vision
encoder: a bank now keeps at least one expert.

## Limits

Upstream ds4 and `sf-m5` before this change refuse the file, with an error about
the shape of a bank. The parity check needs the original GGUF.

## Capabilities

None. The output must stay byte-identical.

## Impact

`ds4.c`, `tests/test_session_state.c`, `gguf-tools/`, `docs/SSD_STREAMING.md`.
