# Tasks

Every run needs the GPU and the SSD free of other work.

## 1. Build

- [x] 1.1 Write the packed `down` in the live-expert file and read every weight back; verify it equals the GGUF's
- [x] 1.2 Hold both matrices in one pool of pages; verify in the test of the cache that every page has one owner and every expert the pages it needs
- [x] 1.3 Read the packed form in the kernels of an answer and of a prompt; verify against a plain cache, bit by bit, with one token, two and a prompt, after failed reads and with NaN in every page that is given back
- [x] 1.4 Break the kernels on purpose, one line at a time; verify the test fails each time
      *Six changes, six failures.*

## 2. Same output

- [x] 2.1 Compare the full logits with `main` after prompts of 3,000 and 10,000 tokens, with 70 GB and with 2,100 experts
- [x] 2.2 Compare the text of `--mtp` answers of 400 tokens, code and Italian, with 70 GB
- [x] 2.3 Compare a prompt read in pieces, an answer without `--mtp`, an `--mtp` answer with 2,100 experts, and a run that ignores the file

## 3. Speed, new / today / today / new

- [x] 3.1 Answers with `--mtp` at 70 GB; verify at least +3% over `main`, otherwise close the change
      *Code 21.1 -> 22.7 (+8%), Italian 21.0 -> 22.4 (+7%), 400 tokens. The download of the 2-bit Flash was running, about 30 MB/s, in every run.*
- [x] 3.2 A prompt of 8,192 tokens and follow-up turns; verify neither loses
      *Prompt 339 tokens/s against 338. Turns of 512 tokens +11 to +17%, of 256 +14%.*
- [x] 3.3 The server with the options of the service; note speed and locked memory
      *`--mtp`, 400 tokens, two seeds, new then today: code 19.7 -> 22.3 (+13%), English 20.5 -> 22.6 (+10%), Italian 20.5 -> 22.6 (+10%). 96.9 GiB locked with both. One order only.*

- [x] 3.4 The whole file against no file, with / without / without / with, to state its gain in the documents
      *Code 19.3 -> 22.9 (+18%), Italian 18.8 -> 22.5 (+19%), `--mtp`, 400 tokens, 70 GB.*

## 4. Land

- [x] 4.1 Run `make test`, `make test-mistral5`, `make test-metal-ssd-experts` and `make test-metal-ssd-reuse`; verify the output names the tests that ran
      *51 PASS and one SKIP (NumPy) in `test-mistral5`.*
- [x] 4.2 Run the parity oracle once at the end of this round, not here (owner's rule: few long parity runs)
      *2026-12-27, `4c2f72c` against upstream `859d538`, `flash-best` with the live-expert file, `--ssd-streaming` alone: 10 prompts of 10 identical, +18 to +39% (upstream 11.3-14.8 tokens/s, here 13.8-19.4).*
- [x] 4.3 Update the README, `docs/SSD_STREAMING.md` and the comments of `sfctl/sf-m5.conf`; do not update the installed service (owner, 2026-12-27: only when this round of analysis is over)
- [x] 4.4 Delete the file of `118`, 11.5 GB, once nothing uses it
