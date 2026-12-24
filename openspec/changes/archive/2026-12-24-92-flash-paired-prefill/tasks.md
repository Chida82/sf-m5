# Tasks

## 1. Probe

- [x] 1.1 Log the experts requested and the distinct ones per chunk pair at 8,192 tokens, with the cache size `sfctl` uses; verify the numbers are in `proposal.md`, and close the change if repeated reads are under 15%

## 2. Port

- [x] 2.1 Port the paired layer loop and the retention change behind the switch; verify frontier logits are byte-identical to `main` at 4096, 8192 and a length with a short tail
- [x] 2.2 Prime the MTP cache for both chunks; verify draft acceptance equals the unpaired run
- [x] 2.3 Cancel a request inside a pair and resume it; verify the resumed logits equal a fresh prefill

## 3. Measure and close

- [x] 3.1 Time Flash prefill A B B A at 4096, 8192 and 16384 with the cache state noted; verify at least +5%, otherwise close
- [x] 3.2 Make it the default for streaming or drop it, and update the README; verify `make test` and `make test-metal-ssd-reuse` pass
