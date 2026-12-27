# Tasks

Every run needs the GPU and the SSD free of other work.

## 1. Measure, no code to land

- [x] 1.1 Decode with and without `--mtp`, at the service's expert cache, greedy and at its sampling, on code, English prose, Italian prose and a prompt over 7,000 tokens, 512 tokens and at least three seeds each; verify speed and acceptance are in `proposal.md`
      *400 tokens instead of 512.*
- [ ] 1.2 With the probe, log probability, outcome, draft time and check time of every cycle in 1.1; verify the break-even acceptance at the service's cache is in `proposal.md`
- [ ] 1.3 Replay the log with every threshold; verify the table of tokens/s by threshold is in `proposal.md`

## 2. Cheaper cycles, same bits

- [ ] 2.1 Overlap reads and `up` for two rows, counting an expert still being read as missing in both; verify logits are byte-identical to `main` with a cold cache and with a cache small enough to miss on most layers, and that a test makes both rows miss the same expert
- [ ] 2.2 Give the draft the same overlap and the marked router commit; verify drafts and logits are identical, and that a failed read still reports an error
- [ ] 2.3 Join adjacent Q8 projections for two rows; verify logits are byte-identical on Flash and Nano, and Nano is not slower, plain and `--mtp`
- [ ] 2.4 Time each of the three A B B A with `--mtp`; verify at least +2% together, and drop any that alone gives nothing
- [ ] 2.5 Run `make test`, `make test-mistral5`, `make test-metal-ssd-experts` and `make test-metal-ssd-reuse`; verify the output names the tests that ran

## 3. Likely drafts only

- [ ] 3.1 Replay the log with the costs after step 2; verify at least +2% over the better of plain and `--mtp`, otherwise drop this step
- [ ] 3.2 Ask the owner about the last bits; verify the answer is in `proposal.md` before any code
- [ ] 3.3 Read the draft's probability on the GPU and decode the token alone under the threshold; verify the measured gain matches the replay within 2%, and greedy texts equal a plain run's

## 4. Service

- [ ] 4.1 Repeat 1.1 on the final build; keep `--mtp` for `m5-flash` if it is faster at the service's sampling, otherwise move it to the Nano variants; verify `tests/test_sfctl.sh` passes
      *Measured before steps 1 and 2: `--mtp` stays.*
- [ ] 4.2 Update the README Flash table and its MTP paragraph; verify the figures come from the landed build
- [ ] 4.3 Run the parity oracle from the orchestrator, plain and `--mtp`; verify every prompt is identical to upstream
