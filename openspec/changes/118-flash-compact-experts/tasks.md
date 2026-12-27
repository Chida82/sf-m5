# Tasks

Every run needs the GPU and the SSD free of other work.

## 1. Do not compute the dead rows

- [ ] 1.1 Make the list of live rows when an expert is first read, and keep it for the whole session; verify it against an offline count over the GGUF (16.76% of the columns)
- [ ] 1.2 Bring the kernel of PR #1454 to the streaming path, for one and two tokens; verify full logits are byte-identical to `main`, plain and `--mtp`, with a cold and a warm cache
- [ ] 1.3 Time `up` on the GPU and decode, A B B A; verify `up` takes at least 10% less and decode does not lose, otherwise close the change

## 2. Do not keep them in RAM

- [ ] 2.1 Before building, replay the recorded answers with the engine's own replacement rule; stop here if the misses per token fall by less than 8% (the simple rule gives 11%)
- [ ] 2.2 Store `up` in pages of 512 rows with a page table for each entry; experts under 25% stay whole; verify with a cache so small that every layer misses
- [ ] 2.3 Teach the prefill kernels to read paged experts; verify full logits after 64, 65, 256, 512, 1,024, 2,048, 4,096 and 10,000 tokens are byte-identical to `main`
- [ ] 2.4 Time decode and follow-up turns of 256 to 2,048 tokens at the same GB, A B B A; verify at least +3% decode over `main` with step 1 included, otherwise remove step 2 and keep step 1

## 3. Do not read them

- [ ] 3.1 Write the tool and create the file in `~/.sf/m5/models` (11.4 GB, approved by the owner on 2026-12-26); it names the GGUF it comes from and carries checksums; verify every row in it equals the GGUF's
- [ ] 3.2 Look for the file at start; verify that one made from another GGUF is refused and that without the file the engine reads as today
- [ ] 3.3 Read live rows from the file; verify a truncated file stops the request with an error, and logits stay byte-identical
- [ ] 3.4 Time as in 2.4; verify at least +5% decode over `main` in total, otherwise remove step 3 and delete the file

## 4. Land

- [ ] 4.1 Run `make test`, `make test-mistral5`, `make test-metal-ssd-experts` and `make test-metal-ssd-reuse`; verify the output names the tests that ran
- [ ] 4.2 Run the parity oracle from the orchestrator; verify every prompt is identical to upstream
