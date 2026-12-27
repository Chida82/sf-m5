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

## Live-expert file for Flash

In Flash, one expert in four has at least a quarter of the columns of its `down`
matrix filled with zeros, so the `up` rows that feed them do not matter either.
This copies the rest of those experts to a file, once:

```sh
./sf-m5 -m gguf/NemoChonk-Flash-422B-A24B-Preview-Q8_0-MXFP4.gguf --write-live-experts
```

It takes a few minutes and 24 GB in `~/.sf/m5/models`, and compares every weight
with the GGUF. From then on `--ssd-streaming` uses it by itself: the startup
report says `live weights only`. The useless weights are neither read, nor kept,
nor computed, so the same 70 GB hold 7,378 experts instead of 6,425. Answers are
about 18% faster, and the output is the same bit for bit.

A file made before `128` has another name, holds only `up` rows and is not used
any more: make the new one, then delete it.

The file belongs to the weights it was made from: another GGUF ignores it and
needs its own. A truncated file, or one with a damaged index, is ignored with a
message; weights damaged later on the disk are not detected, as in a GGUF. Deleting
it is always safe. `DS4_M5_LIVE=0` ignores it for one run. Below 2,048 experts of
cache it is not used. Nano has too few of these weights.

### The same in one GGUF

`gguf-tools/mistral5_single_file.py` puts the GGUF and its live-expert file
together, and leaves out the whole copy of the 4,697 experts:

```sh
python3 gguf-tools/mistral5_single_file.py FLASH.gguf ~/.sf/m5/models/live-*.experts OUT.gguf
./sf-m5 -m OUT.gguf --ssd-streaming -p "..."
```

It takes 212 GB instead of 267, two and a half minutes to write and compare with
the originals, and 232 GB of free space. Speed and output are those of the two
files: this saves space, not time. Only `sf-m5` reads it, with `--ssd-streaming`
and an expert cache of at least 24 GB; upstream ds4 and the parity check need the
original GGUF.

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

