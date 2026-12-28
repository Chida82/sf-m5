# Metal on Apple Silicon

[README](../README.md) | [Getting started](../README.md#build)

## Build and run

Install Apple's command-line developer tools if needed:

```sh
xcode-select --install
```

From the repository root:

```sh
make
./download.sh nano-best
./sf-m5
```

The same build supports M3 and M5 Macs. Hardware-specific fast paths are
selected automatically; no environment variable is needed to enable them.
Leave other GPU and memory-heavy applications idle when comparing performance.

Mistral 5 selects its tuned kernels by GPU capability, batch size and
quantization. For an A/B test, set `DS4_METAL_DISABLE_MISTRAL5_TUNING=1` before
starting the process: it turns off the ones taken from upstream (Q2_K experts,
Q8 blocks, wide index scoring). Keep the model, prompt and prefill chunk size
the same in both runs.

## Models larger than RAM

For a model larger than RAM, start with automatic cache sizing:

```sh
./sf-m5 --ssd-streaming
```

See [SSD streaming](SSD_STREAMING.md) before increasing the expert cache.
Do not bypass the memory guard just to make an oversized resident model start.

## Two Macs

Two 128 GB Macs can run a larger model fully resident with a 50/50 routed-expert
split. Thunderbolt RDMA is the low-latency option; TCP is also supported.
Follow [tensor parallel setup](DISTRIBUTED.md#tensor-parallelism-between-two-macs).
For more than two machines, use [pipeline parallelism](DISTRIBUTED.md#pipeline-parallelism).

## Next steps

- [Models and vision](MODELS.md)
- [MTP](SPECULATIVE_DECODING.md)
- [Batched serving](SERVER.md#multiple-sessions)
- [Benchmarking](PERFORMANCE.md)
