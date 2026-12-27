# Tasks

## 1. Build

- [x] 1.1 Turn the `cold` stop of the server into a loop that also stops every interval, counted from the last stop; verify that a failed or cancelled read at any stop answers as it does today
- [x] 1.2 No stops when the interval or the prefill chunk is not a multiple of 2,048; verify a prompt resumed at another length is read in the same chunks as today
- [x] 1.3 Remove the save from the progress callback; verify the log no longer shows `no valid checkpoint to stage`
- [x] 1.4 Add to the server tests: the order of the stops with and without a `cold` one between them, on a multiple of the interval, and with images (no stops); verify `make test` names them

## 2. Same output

- [x] 2.1 Compare full logits with `main` after 10,240, 10,241, 16,384, 20,480 and 26,874 tokens, Nano and Flash, plain and `--mtp`; verify they are byte-identical. Done after 24,500 (Nano) and 26,000 (Flash) tokens and 12 more, with stops at 10,240 + 20,480, 16,384, 9,437 and 9,437 + 19,677 or 25,821
- [x] 2.2 Load each new checkpoint after a restart and continue it for 64 greedy tokens; verify the text is the one of a run without checkpoints, also when the prompt ends exactly on the checkpoint (`ds4_test --kvstore-ram-tier` compares those logits)

## 3. Measure

- [x] 3.1 Repeat the table of the proposal, Nano and Flash; verify the second request takes under half of today's time
- [x] 3.2 Time the first reading of 27,680 tokens; verify it is at most 1% slower than today
- [x] 3.3 Try the other defects PR #1429 lists; verify each one is either reproduced, with its own change, or noted here as absent
- [x] 3.4 Count the checkpoints and the MiB written to the SSD by a prompt of 46,516 tokens; verify the figures are in `proposal.md`

## 4. Land

- [x] 4.1 Add the option to `m5-flash` in `sfctl/sf-m5.conf` and correct `docs/SERVER.md`; verify `tests/test_sfctl.sh` passes
- [ ] 4.2 (once, for all the changes of this round) Run the parity oracle from the orchestrator; verify every prompt is identical to upstream
