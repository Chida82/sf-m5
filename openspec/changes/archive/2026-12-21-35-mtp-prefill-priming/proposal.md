

## Results (2026-12-21)

Step 0 (probe `DS4_M5_MTP_PRIME_PROBE`, token-by-token prefill with a
cache-only predictor call after each token): acceptance on a 170-line C
prompt 0.707 to 0.778, mtp-long +3.9%, mtp-code +1.5%, mtp-k100 +3.2%.
The probe changes the main model's numerics (single-token prefill), so
its text differs; it only answered "does priming help".

Step 1 built, `.claude/worktrees/m5-35`, branch `perf/m5-35`, uncommitted:
`m5_graph_mtp_prime` runs after each prefill chunk on all its rows at
once: final wide-residual read and norm, embedding of the next tokens,
the two predictor norms, a new `kernel_m5_cat2`, `eh_proj`, attention
norm, k and v into the predictor cache, and the DSA index keys. Gated by
`DS4_M5_MTP_PRIME=1` for the measurement only.

| Kind | Speed | Acceptance |
|---|---|---|
| mtp-long (greedy, long prompt) | +2.0% | 0.707 to 0.753 |
| mtp-long-k100 | +3.1% | 0.555 to 0.604 |
| mtp-code (short prompt) | +0.7% | 0.574 to 0.584 |
| mtp-k100 (short prompt) | about +1% (wide CI) | unchanged |

Raw greedy logits and every output text identical (the main model is not
touched). Prefill speed within noise (-1.7% to +1.6% across runs).
Not done: priming from a restored disk KV cache (session restore leaves
the predictor cache empty, as today).
