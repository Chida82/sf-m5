# Tasks

## 1. Baseline

- [ ] 1.1 Measure decode, plain and `--mtp`, at 32k, 64k and 128k on `main`, with the index share of a token; verify the table is in `proposal.md` and apply the 5% stop rule

## 2. Index

- [x] 2.1 Port the decode scoring kernel and the split top-k with their tests; verify scores and ordered positions match the old kernels byte for byte, ties and signed zeros included
- [x] 2.2 Verify greedy logprobs over 48 steps, plain and `--mtp`, are byte-identical to `main` at 2k, 20k and 64k
- [x] 2.3 Time A B B A at the baseline lengths; verify a gain at 64k and no loss at 2k, otherwise close

## 3. Paired heads

- [x] 3.1 Port #1453 on top and time it alone; verify identical logits and a real gain, otherwise leave it out

## 4. Close

- [x] 4.1 Add the long-context rows to the README; verify `make test` and `ds4_test --metal-kernels` pass and name the new tests
