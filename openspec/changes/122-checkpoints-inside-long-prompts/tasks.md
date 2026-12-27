# Tasks

## 1. Build

- [ ] 1.1 Turn the `cold` stop of the server into a loop that also stops at each multiple of the interval; verify that a failed or cancelled read at any stop answers as it does today
- [ ] 1.2 Stop only while every cut so far is a multiple of 2,048; verify a prompt resumed at another length is read in the same chunks as today
- [ ] 1.3 Remove the save from the progress callback; verify the log no longer shows `no valid checkpoint to stage`
- [ ] 1.4 Add to the server tests: the order of the stops with and without a `cold` one between them, on a multiple of the interval, and with images (no stops); verify `make test` names them

## 2. Same output

- [ ] 2.1 Compare full logits with `main` after 10,240, 10,241, 16,384, 20,480 and 26,874 tokens, Nano and Flash, plain and `--mtp`; verify they are byte-identical
- [ ] 2.2 Load each new checkpoint after a restart and continue it for 64 greedy tokens; verify the text is the one of a run without checkpoints, also when the prompt ends exactly on the checkpoint

## 3. Measure

- [ ] 3.1 Repeat the table of the proposal, Nano and Flash; verify the second request takes under half of today's time
- [ ] 3.2 Time the first reading of 26,874 tokens A B B A; verify it is at most 1% slower than today
- [ ] 3.3 Try the other defects PR #1429 lists; verify each one is either reproduced, with its own change, or noted here as absent
- [ ] 3.4 Count the checkpoints and the MiB written to the SSD by a conversation of 40,000 tokens, before and after; verify the figures are in `proposal.md`

## 4. Land

- [ ] 4.1 Add the option to `m5-flash` in `sfctl/sf-m5.conf` and correct `docs/SERVER.md`; verify `tests/test_sfctl.sh` passes
- [ ] 4.2 Run the parity oracle from the orchestrator; verify every prompt is identical to upstream
