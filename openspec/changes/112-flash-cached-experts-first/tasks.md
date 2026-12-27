# Tasks

Every run needs the GPU and the SSD free of other work.

## 1. Build

- [x] 1.1 Split the grouped expert pass into experts in RAM and experts being read, using the counts of the current chunk; verify a pass with nothing missing, or with everything missing, still sends one group
      *`test_m5_ram_first`.*
- [x] 1.2 A failed read stops the request with today's error, also when the first group has already been sent; verify by making one read fail
      *`test_m5_ram_first` makes a read fail after the first group has gone; the pass fails and the next one gives the right result.*

## 2. Same output

- [ ] 2.1 Compare full logits with `main` after 64, 65, 256, 512, 1,024, 2,048, 4,096 and 10,000 tokens, with a cold cache, a warm one and one so small that it misses on every layer, plain and `--mtp`; verify they are byte-identical
      *Done: turns of 256 to 2,048 tokens from a cold cache and with a warm one, and turns of 64, 65, 256 and 4,096 with 800 experts, where every layer misses. All identical. Not run: 10,000 tokens, `--mtp`.*
- [ ] 2.2 Run `make test`, `make test-mistral5`, `make test-metal-ssd-experts` and `make test-metal-ssd-reuse`; verify the output names the tests that ran
      *`make test`, `test-metal-ssd-experts` and `test-metal-ssd-reuse` pass. `make test-mistral5`: at the end of the round.*

## 3. Measure

- [ ] 3.1 Follow-up turns of 256 to 2,048 tokens A B B A, at the default cache and at 70 GiB; verify at least +10% from 512 to 2,048 at the default cache, and no loss at 256
      *Measured at 6,400 experts, in `proposal.md`: no loss, but +3% at 512, not +10%.*
- [x] 3.2 The same with the read-ahead sampling every row; keep it only if 512 and 1,024 gain at least 3% over 3.1 in both orders
      *Tried and dropped.*
- [ ] 3.3 Time a prompt of 26,000 tokens and the decode after it; verify neither is slower than its noise
      *Not measured on its own.*

## 4. Land

- [x] 4.1 Update the README Flash tables; verify the figures come from the landed build
      *The README has the figures of this change; its table against ds4 was not measured again.*
- [ ] 4.2 Run the parity oracle from the orchestrator; verify every prompt is identical to upstream
      *Once, at the end, for all the changes of this round.*
