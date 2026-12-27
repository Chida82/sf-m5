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

A byte budget is a target, not a guaranteed allocation. DwarfStar reserves
routed-prefill headroom and fits the cache to the remaining model, graph,
context, and backend budget. The effective value may be smaller than requested.
Non-routed weights and KV state are additional to that expert-cache budget.

A plain number, such as `--ssd-streaming-cache-experts 4000`, requests dynamic
expert slots rather than a byte budget. It is also subject to memory limits.

Metal keeps the non-routed weights resident when it can; they are needed
by every token, and paging them back in delays generation after a prompt.
An oversized expert cache can displace those weights and slow decoding.
More cache helps only while the rest of the working set still fits.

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

More context and more server sessions consume more memory. Disabling the
memory guard is not a remedy for insufficient RAM.

