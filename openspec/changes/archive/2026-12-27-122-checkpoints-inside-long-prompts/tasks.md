# Tasks

## 1. Build

- [x] 1.1 Turn the `cold` stop of the server into a loop that also stops at each multiple of the interval; verify that a failed or cancelled read at any stop answers as it does today
      *Stops are counted from the last stop, not at the multiples. The error and cancel paths are the ones of the `cold` stop, read but not tried at the new stops.*
- [x] 1.2 Stop only while every cut so far is a multiple of 2,048; verify a prompt resumed at another length is read in the same chunks as today
      *Built as "no stops when the interval or the prefill chunk is not a multiple of 2,048".*
- [x] 1.3 Remove the save from the progress callback; verify the log no longer shows `no valid checkpoint to stage`
- [x] 1.4 Add to the server tests: the order of the stops with and without a `cold` one between them, on a multiple of the interval, and with images (no stops); verify `make test` names them
      *The case with images is the interval set to zero.*

## 2. Same output

- [ ] 2.1 Compare full logits with `main` after 10,240, 10,241, 16,384, 20,480 and 26,874 tokens, Nano and Flash, plain and `--mtp`; verify they are byte-identical
      *Done instead: Nano after 24,500 tokens and Flash after 26,000, and 12 tokens later, with stops at 10,240 + 20,480, 16,384 (Flash), 9,437, and 9,437 + 19,677 or 25,821, `--mtp` on Flash and on part of the Nano runs. All identical. The lengths listed here were not run one by one.*
- [x] 2.2 Load each new checkpoint after a restart and continue it for 64 greedy tokens; verify the text is the one of a run without checkpoints, also when the prompt ends exactly on the checkpoint
      *One checkpoint per model, with `--mtp`. The exact hit is covered by `ds4_test --kvstore-ram-tier`, which compares the logits on a short text.*

## 3. Measure

- [x] 3.1 Repeat the table of the proposal, Nano and Flash; verify the second request takes under half of today's time
      *Nano 30% of the time before, Flash 45%.*
- [ ] 3.2 Time the first reading of 26,874 tokens A B B A; verify it is at most 1% slower than today
      *One run each, not A B B A: Flash +0.4%, Nano +1.6% (18.5 and 18.8 s, answer included). On Nano the limit of 1% is not shown.*
- [ ] 3.3 Try the other defects PR #1429 lists; verify each one is either reproduced, with its own change, or noted here as absent
      *By reading the code: the logits of a greedy answer and the MTP state are handled here. The CPU path was not checked.*
- [ ] 3.4 Count the checkpoints and the MiB written to the SSD by a conversation of 40,000 tokens, before and after; verify the figures are in `proposal.md`
      *Counted on Nano with a prompt of 46,516 tokens and a 1 GB tier, after the change only. The Flash figures are computed.*

## 4. Land

- [x] 4.1 Add the option to `m5-flash` in `sfctl/sf-m5.conf` and correct `docs/SERVER.md`; verify `tests/test_sfctl.sh` passes
- [ ] 4.2 Run the parity oracle from the orchestrator; verify every prompt is identical to upstream
      *Once, at the end, for all the changes of this round.*
