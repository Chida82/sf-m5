# Models Larger Than RAM

[README](../README.md)

Use resident inference when the model and runtime fit: it is faster.
SSD streaming keeps a bounded cache of routed experts and reads missing
experts from the GGUF. It trades speed for capacity; it does not remove the
memory needed for other weights, activations, scratch, and the context.

[Mistral 5 Nano and Flash](MISTRAL5.md#ssd-streaming-on-nano-and-flash)
support streaming on Metal. Use a local SSD.

## Start with the automatic budget

```sh
./sf-m5 -m mistral5.gguf --ssd-streaming
```

The startup report shows the effective cache, resident layers where applicable,
and memory requirements. Prefer the automatic budget for a first run. Use a
local SSD and leave memory for the OS and other applications.

Generation is usually more sensitive to cache misses than prefill. A large
model that starts successfully can still be too slow for interactive work.
Use a short generation before committing to a long task.

## Adjusting the cache

To leave more room for context or other sessions:

```sh
./sf-m5 --ssd-streaming --ssd-streaming-cache-experts 32GB
```

A byte budget is a target, not a guaranteed allocation: it is fitted to the
remaining model, graph, context, and backend budget, so the effective value may
be smaller than requested. All of it goes to experts. Non-routed weights and KV
state are additional.

A plain number, such as `--ssd-streaming-cache-experts 4000`, requests dynamic
expert slots rather than a byte budget, and is not reduced.

Metal keeps the non-routed weights resident when it can; they are needed
by every token, and paging them back in delays generation after a prompt.
An oversized expert cache can displace those weights and slow decoding.
More cache helps only while the rest of the working set still fits.

When the cache is full, a new expert takes the place of the one used least
lately: every use counts, and counts half after 4,000 tokens of prompt or about 60
of answer. Follow-up turns of a chat therefore find the experts it keeps using.

## Flash without its dead expert weights

In Flash, one expert in four has at least a quarter of the columns of its `down`
matrix filled with zeros, so the `up` rows that feed them do not matter either.
`./download.sh flash-live` fetches a GGUF without those weights:

```sh
./download.sh flash-live
./sf-m5 -m gguf/NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4-live.gguf --ssd-streaming -p "..."
```

The useless weights are neither read, nor kept, nor computed, so the same 70 GB
hold 7,378 experts instead of 6,425. Answers are about 18% faster than with
`flash-best`, and the output is the same bit for bit. The startup report says
`live weights only`. Only `sf-m5` reads this file, with `--ssd-streaming` and an
expert cache of at least 24 GB; upstream ds4 and the parity check need
`flash-best`, or a file of the same size and layout made from `flash-live` in two
minutes, without the download: `speed-bench/readme-20261228/whole.py`. Nano has too few
of these weights.

To make it from `flash-best`, with 280 GB of free space:

```sh
./sf-m5 -m gguf/NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4.gguf --write-live-experts
python3 gguf-tools/mistral5_single_file.py gguf/NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4.gguf \
    ~/.sf/m5/models/live-*.experts NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4-live.gguf
```

The first command writes a file of 24 GB with the packed experts, the second one
puts it in the GGUF instead of the whole ones. Both compare every weight with the
original. The first file is enough on its own: with `flash-best`,
`--ssd-streaming` finds it and is as fast as with `flash-live`, for 55 GB more on
the disk. It belongs to the weights it was made from, another GGUF ignores it, and
deleting it is always safe. `DS4_M5_LIVE=0` ignores it for one run, and below
2,048 experts of cache it is not used.

## A second drive

With a copy of the GGUF on a second fast SSD, Flash reads its experts from both at
once:

```sh
cp -L gguf/NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4-live.gguf /Volumes/<drive>/flash-live.gguf
cmp gguf/NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4-live.gguf /Volumes/<drive>/flash-live.gguf
./sf-m5-server -m gguf/NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4-live.gguf \
    --ssd-streaming --ssd-streaming-copy /Volumes/<drive>/flash-live.gguf
```

Each expert is read in pieces of 1 MiB, and each drive takes the next piece as soon
as it is free, so there is no share to set. The output is the same bit for bit.

At start the size and 64 blocks of 1 MiB are compared with the model. A missing or
different file is not used, and the log says so; one damaged byte elsewhere would not
be seen, which is why `cmp` is there. If the drive goes away while the model runs,
its pieces are read from the model.

What it gives (tables in the README): in a warm chat, turns of 250 to 550 tokens are 12 to
26% faster than with one drive, and the first message after a start 27 to 37%. The answers
gain 2 to 7% in a chat, 10 to 13% to a first short question, and turns of 1,000 tokens or
more nothing: there the GPU sets the pace. The `m5-flash` service reads from one drive.

The drive must be fast: every layer waits for the last piece. The log gives its speed
at start. Tried only with a PCIe 5 SSD in a Thunderbolt 5 case, about 6.4 GB/s next to
the 13.8 of the internal one.

macOS can ask for a permission before a background service opens an external drive. The
model does not wait for the answer: after 5 seconds it starts from one drive, and uses
the second one from the next start.

## Pauses between answers

The model's GPU memory stays locked in RAM for 120 seconds after the last work,
so that the next answer starts at once. Then macOS can have it back, and the
next answer takes about a second longer to start. To change the time:

```sh
./sf-m5-server --ssd-streaming --ssd-streaming-keep-locked 600
```

With `0` macOS unlocks the memory after about 2 seconds, and with Flash an answer
after a pause starts 5 to 20 seconds late. A longer time leaves less RAM to other
applications while the server is idle. Requires macOS 15.

## Memory limits

More context and more server sessions consume more memory.

GPU memory is wired: macOS cannot move it to the SSD. Going over
`vm.global_user_wire_limit` (108.8 GiB on a 128 GB Mac) does not give an error:
it can freeze and restart the machine. So a streamed model does not start when
its plan, what is already wired on the Mac and a margin of 6 GiB exceed the
limit. The message lists each part and the largest cache that fits.
A model that has just stopped holds its memory for about a second more: the check
waits for it, for 10 seconds at most.

Sizes used by the `m5-flash` service on a 128 GB Mac: `70GB` of experts with
`--ctx 131072`. With `--ctx 262144` use `65GB`. The KV cache in RAM
(`--kv-ram-space`) is ordinary memory and does not count.

