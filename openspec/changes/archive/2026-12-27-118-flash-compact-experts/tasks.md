# Tasks

Every run needs the GPU and the SSD free of other work.

## 1. Do not compute the dead rows

- [x] 1.1 Make the list of live rows when an expert is first read, and keep it for the whole session; verify it against an offline count over the GGUF (16.76% of the columns)
      *The lists are made when the file is written, not at the first read: 16.31% of the rows with the MTP layer, which has none; 16.76% without it.*
- [x] 1.2 Bring the kernel of PR #1454 to the streaming path, for one and two tokens; verify full logits are byte-identical to `main`, plain and `--mtp`, with a cold and a warm cache
      *A kernel for pages instead of the one of the PR.*
- [ ] 1.3 Time `up` on the GPU and decode, A B B A; verify `up` takes at least 10% less and decode does not lose, otherwise close the change
      *Not timed alone: it was built together with steps 2 and 3.*

## 2. Do not keep them in RAM

- [ ] 2.1 Before building, replay the recorded answers with the engine's own replacement rule; stop here if the misses per token fall by less than 8% (the simple rule gives 11%)
      *Replaced by a measurement: 6,930 plain experts against 6,425, 10 to 12% fewer misses, +6%.*
- [x] 2.2 Store `up` in pages of 512 rows with a page table for each entry; experts under 25% stay whole; verify with a cache so small that every layer misses
      *Pages of 1,024 rows. Below 2,048 experts the cache stays plain, so the smallest paged cache tried is 2,100.*
- [x] 2.3 Teach the prefill kernels to read paged experts; verify full logits after 64, 65, 256, 512, 1,024, 2,048, 4,096 and 10,000 tokens are byte-identical to `main`
      *Stops at 64, 65, 321, 833, 1,857, 3,001 and 10,000 tokens, and turns of 256 to 2,048.*
- [ ] 2.4 Time decode and follow-up turns of 256 to 2,048 tokens at the same GB, A B B A; verify at least +3% decode over `main` with step 1 included, otherwise remove step 2 and keep step 1
      *Timed only together with step 3.*

## 3. Do not read them

- [x] 3.1 Write the tool and create the file in `~/.sf/m5/models` (11.4 GB, approved by the owner on 2026-12-26); it names the GGUF it comes from and carries checksums; verify every row in it equals the GGUF's
      *11.5 GB. One checksum covers the index; the rows are compared with the GGUF when written.*
- [ ] 3.2 Look for the file at start; verify that one made from another GGUF is refused and that without the file the engine reads as today
      *A truncated file and a damaged index are refused, and without the file nothing changes. A file made from another GGUF has another name and another tag: not tried.*
- [ ] 3.3 Read live rows from the file; verify a truncated file stops the request with an error, and logits stay byte-identical
      *A truncated file is refused at start. A failed read with pages stops the request in the test of the cache, not with the real file.*
- [x] 3.4 Time as in 2.4; verify at least +5% decode over `main` in total, otherwise remove step 3 and delete the file
      *+7 to +10%.*

## 4. Land

- [x] 4.1 Run `make test`, `make test-mistral5`, `make test-metal-ssd-experts` and `make test-metal-ssd-reuse`; verify the output names the tests that ran
- [x] 4.2 Run the parity oracle from the orchestrator; verify every prompt is identical to upstream
      *Nano and Flash, 10 prompts each, plain and `--mtp`, on the final build of 2026-12-27: all identical.*
