# Tasks

Every run needs the GPU and the SSD free of other work. Do not test plans near
the 108.8 GiB limit: going over it froze and restarted this Mac (`795` in
`sf-ds4-1flash`).

## 1. No reserve

- [ ] 1.1 Set the reserve to zero layers; verify `70GB` at `--ctx 131072` reports 6,425 slots, `65GB` at 262144 reports 5,966, the defaults about 6,447 and 5,988, all with the fixed weights locked, and that there is no new build warning
- [ ] 1.2 Compare full logits with `main`, cold and warm expert cache, plain and `--mtp`; verify they are byte-identical, and that `make test`, `make test-metal-ssd-experts` and `make test-metal-ssd-reuse` pass

## 2. Refuse a plan that does not fit

- [ ] 2.1 Add the check before any memory is locked, for a number of experts and for `NGB`; verify with a test that lowers the limit, as `DS4_METAL_TEST_WIRE_LIMIT_GIB` does in `sf-ds4-1flash`, that the engine stops and names both sides
- [ ] 2.2 Verify `18432` is refused at the real limit before allocating anything, `70GB` starts, and Nano without streaming never meets the check

## 3. Measure

- [ ] 3.1 Decode A B B A, default of `main` against the new default, plain and `--mtp`, on code and prose; verify at least +8% plain
- [ ] 3.2 Follow-up turns of 256 to 2,048 tokens A B B A; verify the only loss is the one at 512 and that it is at most 8%
- [ ] 3.3 Run the server with the `m5-flash` options and `70GB`: a real conversation near 131072 tokens, the KV cache in RAM full, one 1600x1000 image; verify the peak wired memory stays under 103 GiB and nothing is swapped out

## 4. Land

- [ ] 4.1 `m5-flash` passes `70GB` instead of `6400`; verify `tests/test_sfctl.sh` passes and the comments in `sfctl/sf-m5.conf` match
- [ ] 4.2 Correct the texts listed in `proposal.md` and the README Flash tables; verify the figures come from the landed build
- [ ] 4.3 Run the parity oracle from the orchestrator; verify every prompt is identical to upstream
