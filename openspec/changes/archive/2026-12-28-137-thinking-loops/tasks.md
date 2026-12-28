- [x] 1.1 Detector, forced tokens and `--no-loop-escaping`
- [x] 1.2 Unit test of the detector: cycles of 1, 13, 608 and 2,048 tokens, one token short, one token different
- [x] 1.3 `mistral5_thinking_loop`: a synthetic model that never stops reasoning answers, plain, with MTP, batched and streamed; the next turn reuses the cache; without room nothing is added; switched off, it runs to the limit
      *CPU backend.*
- [x] 1.4 `make test` and `make test-mistral5` in full, with 136
- [x] 1.5 Nano: same speed as before, and a forced close ends in an answer
      *The server of `main` was not timed against this one; the check costs 0.6 us every 32 tokens. Nano did not loop on five prompts made to provoke it, two of them from upstream PR #1319. So a test build closed every reasoning at 384 tokens: Nano went on to answer four times out of four. No real loop of Mistral 5 has been closed yet.*
