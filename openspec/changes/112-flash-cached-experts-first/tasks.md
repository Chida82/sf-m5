# Tasks

Every run needs the GPU and the SSD free of other work.

## 1. Build

- [ ] 1.1 Split the grouped expert pass into experts in RAM and experts being read, using the counts of the current chunk; verify a pass with nothing missing, or with everything missing, still sends one group
- [ ] 1.2 A failed read stops the request with today's error, also when the first group has already been sent; verify by making one read fail

## 2. Same output

- [ ] 2.1 Compare full logits with `main` after 64, 65, 256, 512, 1,024, 2,048, 4,096 and 10,000 tokens, with a cold cache, a warm one and one so small that it misses on every layer, plain and `--mtp`; verify they are byte-identical
- [ ] 2.2 Run `make test`, `make test-mistral5`, `make test-metal-ssd-experts` and `make test-metal-ssd-reuse`; verify the output names the tests that ran

## 3. Measure

- [ ] 3.1 Follow-up turns of 256 to 2,048 tokens A B B A, at the default cache and at 70 GiB; verify at least +10% from 512 to 2,048 at the default cache, and no loss at 256
- [ ] 3.2 The same with the read-ahead sampling every row; keep it only if 512 and 1,024 gain at least 3% over 3.1 in both orders
- [ ] 3.3 Time a prompt of 26,000 tokens and the decode after it; verify neither is slower than its noise

## 4. Land

- [ ] 4.1 Update the README Flash tables; verify the figures come from the landed build
- [ ] 4.2 Run the parity oracle from the orchestrator; verify every prompt is identical to upstream
