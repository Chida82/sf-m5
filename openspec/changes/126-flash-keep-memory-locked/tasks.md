# Tasks

Every run needs the GPU and the SSD free of other work.

## 1. Build

- [x] 1.1 Put every GPU buffer of a streamed Mistral 5 session and the views of the fixed weights in one residency set on the queue; verify with a probe that its size equals the plan within 1 GiB
- [x] 1.2 Drop the set when it would pass the GPU memory macOS recommends, as a view that covers experts would; verify with a test without a model
- [x] 1.3 Buffers that grow or are freed (context, work buffers) enter and leave the set; verify the size after a prompt of 40,000 tokens and after a new conversation
- [x] 1.4 Release the set after 120 seconds from the last work and take it back at the next command; verify with pauses of 110 and 125 seconds and with a request that is cancelled
- [x] 1.5 Add `--ssd-streaming-keep-locked N` to the four programs, 120 by default and 0 for off; verify that 0 gives the pauses of today and that a wrong value is refused
- [x] 1.6 Release it when the session or the engine closes; verify the locked memory of the Mac returns to its starting value

## 2. Same output

- [x] 2.1 Compare full logits with `main` over a prompt of 12,000 tokens and 256 answer tokens, plain and `--mtp`; verify they are byte-identical
- [x] 2.2 Run `make test`, `make test-mistral5`, `make test-metal-ssd-experts` and `make test-metal-ssd-reuse`; verify the output names the tests that ran

## 3. Measure

- [x] 3.1 Repeat the table of pauses, three requests for each, with the options of the service; verify every pause under 120 seconds stays within 10% of no pause, and longer ones lose under 2 seconds
- [x] 3.2 Record the peak of locked memory at `--ctx 131072` with the context full and an image; verify it is at least 6 GiB under `vm.global_user_wire_limit`
- [ ] 3.3 Open and use a few ordinary apps during and right after an answer; verify nothing is swapped out
      *Not done with real apps. Stand-in, 2026-12-27: a program that holds 10 GB of random data and touches it every second, during two answers of the `m5-flash` service with 70 GB of experts. No page swapped out; 18 tokens/s instead of 20-21.*
- [x] 3.4 Repeat the pauses on Nano; verify nothing changes

## 4. Land

- [x] 4.1 Describe the 120 seconds and the option in `docs/SSD_STREAMING.md`; verify the text matches the build
- [x] 4.2 Run the prompts of the parity oracle on this branch, Flash with `--ssd-streaming`; verify every prompt is identical to upstream
