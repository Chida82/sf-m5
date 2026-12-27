# Tasks

Every run needs the GPU and the SSD free of other work.

## 1. Build

- [ ] 1.1 Put every GPU buffer of a streamed Mistral 5 session and the views of the fixed weights in one residency set on the queue; verify the start-up log gives its size, and that it equals the plan within 1 GiB
- [ ] 1.2 Refuse to add a view that covers experts; verify with a test that the set never holds more than the plan
- [ ] 1.3 Buffers that grow or are freed (context, work buffers) enter and leave the set; verify the size after a prompt of 40,000 tokens and after a new conversation
- [ ] 1.4 Release the set after 60 seconds without GPU work and take it back at the next batch, never while a batch is running; verify with requests at 59, 60 and 61 seconds and with one that is cancelled
- [ ] 1.5 Release it when the session or the engine closes; verify the locked memory of the Mac returns to its starting value

## 2. Same output

- [ ] 2.1 Compare full logits with `main` over a prompt of 12,000 tokens and 256 answer tokens, plain and `--mtp`; verify they are byte-identical
- [ ] 2.2 Run `make test`, `make test-mistral5`, `make test-metal-ssd-experts` and `make test-metal-ssd-reuse`; verify the output names the tests that ran

## 3. Measure

- [ ] 3.1 Repeat the table of pauses, three requests for each, with the options of the service; verify every pause under 60 seconds stays within 10% of no pause, and longer ones lose under 2 seconds
- [ ] 3.2 Record the peak of locked memory at `--ctx 131072` with the context full and an image; verify it is at least 6 GiB under `vm.global_user_wire_limit`
- [ ] 3.3 Open and use a few ordinary apps during and right after an answer; verify nothing is swapped out
- [ ] 3.4 Repeat the pauses on Nano; verify nothing changes

## 4. Land

- [ ] 4.1 Describe the 60 seconds in `docs/SSD_STREAMING.md`; verify the text matches the build
- [ ] 4.2 Run the parity oracle from the orchestrator; verify every prompt is identical to upstream
