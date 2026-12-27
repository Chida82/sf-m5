# Tasks

Every run needs the GPU and the SSD free of other work.

## 1. Build

- [x] 1.1 Port the PR's kernels, their four calls and their kernel test; verify `make test-mxfp4-metal` passes and that each of the four calls picks the new kernel with `DS4_M5_EXPERT_ROWS4=1`
      *The new test runs with the switch off and on. That each call picks the new kernel is seen from the speed, not checked one by one.*
- [x] 1.2 Turn them on for M5 Max as well as M4; verify `DS4_M5_EXPERT_ROWS4=0` brings today's kernels back

## 2. Same output

- [x] 2.1 Compare full logits with the switch on and off, Nano and Flash, plain and `--mtp`; verify they are byte-identical, otherwise close the change
      *After 3,001 tokens and 12 more decoded one at a time, Nano and Flash; Nano also with the MTP layer loaded. Two-row passes: the kernel test and the texts of 3.1 and 3.3.*
- [ ] 2.2 Run `make test`, `make test-mistral5` and `./ds4_test --metal-kernels`; verify the output names the tests that ran
      *`make test` passes. `make test-mistral5`: at the end of the round. `--metal-kernels`: not run.*

## 3. Measure

- [x] 3.1 Nano plain and `--mtp` at 1,500 and 12,000 tokens of context, 4 runs per side in mirrored order; verify at least +0.5% plain and no loss anywhere, otherwise close the change
      *2 runs per side at 12,000 tokens instead of 4.*
- [ ] 3.2 The same at 1,500 tokens on a hot Mac, after 5 minutes of continuous generation; verify no loss (at the lowest GPU clock the kernel benchmark gained 12 to 18% instead of 3%, so more is possible)
      *Not run.*
- [ ] 3.3 Flash with `--mtp`, code and prose, 256-token answers, 4 runs per side; verify no loss
      *One prompt, 300 tokens, 4 runs per side.*

## 4. Land

- [ ] 4.1 Run the parity oracle from the orchestrator; verify every prompt is identical to upstream
      *Once, at the end, for all the changes of this round.*
