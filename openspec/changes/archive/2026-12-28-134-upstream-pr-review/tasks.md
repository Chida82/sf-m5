## 1. Fixes that keep the bits

- [x] 1.1 Port #1437 and #1446; verify the streamed retry on the Mini
- [x] 1.2 Port #1481; verify `--prompt-prefix-mistral5` on Nano
- [x] 1.3 Port #1500; verify the new case fails before and passes after
- [x] 1.4 Port the first commit of #1469; verify `tests/test_sampling` and the time of the sampler alone

## 2. Changes that alter answers

- [x] 2.1 #1472, narrower: nine questions with reasoning off, before and after, Nano and Flash
      *Before, the model reasoned in 9 of 9, on both. After, in none. Nano 1,432 tokens in 13.9 s against 475 in 4.8; Flash 1,197 in 57.9 s against 441 in 29.1. Right answers 7 before and 8 after, on both: two empty answers gone, one letter count now wrong.*
- [x] 2.2 #1452: images with known text, before and after
      *Six images with large text: all perfect on both sides. Fourteen with small text on Nano, 8 lines each: 57 of 112 lines exact before, 81 after. Five of them on Flash: 27 of 40 before, 32 after. Same times. Two images got one line worse.*
- [x] 2.3 #1431: ask for the literal markers, buffered and streamed; port only if the defect shows
      *It shows, and it is worse than the PR says: text in a tool result can pose as the user. Its own change: `136`.*

## 3. Checks that need the GPU

- [x] 3.1 `make test`, `make test-mistral5`, `--prompt-prefix-mistral5` on Nano
      *On the fixes of section 1. All pass; one parity case skipped, it needs NumPy.*
- [x] 3.2 Speed at the default sampling settings, Nano and Flash, before and after 1.4
      *Flash with the options of the service, A B B A, two answers each: 22.40, 23.60, 22.35, 23.57 before; 22.93, 24.19, 22.89, 24.16 after: +2.4%. Nano about +5% in both modes, on a Mac that was warming up: runs of the same build differ by more than that. Texts identical.*
- [x] 3.3 From `116`: Nano on a Mac kept warm for five minutes
      *A little over five minutes of generation took Nano from 79.0 to 66.5 tokens/s. Then 1,500 tokens, order 0 1 1 0 0 1 1 0: 67.75, 66.09, 66.55, 65.92 without the new kernel, 67.41, 67.96, 67.39, 67.18 with it: +1.4%, no loss.*

## 4. The owner's decision

- [x] 4.1 #1472: not taken
- [x] 4.2 Land #1452
      *`make test` and `make test-mistral5` passed with #1472 beside it. Alone: the build and the tests that need no GPU.*
- [x] 4.3 Before `sfctl update m5`: `make test-mistral5` without #1472, and the whole parity check on Nano
      *2026-12-28, with the sync to f2593ef, `136` and `137` in: suite passed, parity 10 of 10 identical to ds4 at f2593ef, 14.7 to 28.0% faster.*
