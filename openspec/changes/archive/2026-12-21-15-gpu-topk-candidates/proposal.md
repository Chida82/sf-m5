# Proposal

## Why

With sampling, every decode step reads the full logit row (262144 floats,
1 MiB; 2 MiB for the two MTP verify rows) from the GPU and walks it on
the CPU to find the top-k candidates. With top-k 100, the usual setting,
the GPU could select the 100 candidates and send only those (100 id and
logit pairs), giving the same draws for the same seed if the values are
the same floats. The owner also asked whether less CPU work, or a short
idle gap for the GPU, would help temperature.

## What Changes

Step 0 only: measure what the readback and the sampler cost today, on
`main` 9e120a8, before building anything.

## Results (2026-12-21)

A timing probe around the logits readback in `m5_graph_forward_tokens_ex`
and around `sample_top_p_min_p`, 512 tokens, top-k 100, temperature 1,
two runs each:

| Run | Decode | Readback | Sampler | Share of decode |
|---|---|---|---|---|
| MTP, exact sampling | 5.83 s (87.8 t/s) | 17.2 ms / 333 calls (52 us, two rows) | 26.5 ms / 663 calls (40 us) | 0.75% |
| no MTP | 6.98 s (73.3 t/s) | 14.1 ms / 512 calls | 20.7 ms / 512 calls | 0.50% |

The whole target is under 1% of decode. A GPU selection of 100 out of
262144 is not free either: it would run in the same command buffer, on
the same critical path, and take back part of that 1%.

Temperature: the CPU part is about 90 us per token out of 11-14 ms, on
one CPU core while the GPU waits. Moving it changes the GPU's duty cycle
by under 1% and the package power by less than that; the GPU already
idles longer each token while the CPU encodes the command buffer.
Neither direction moves the thermal state. Fans (`65-boost-mode`) are
the lever for temperature.

## Decision

Closed: at most +0.5% to +0.75%, below the noise of one A/B quad, for a
new GPU kernel and a second readback path.
