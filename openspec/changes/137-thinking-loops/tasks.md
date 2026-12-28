- [x] 1.1 Detector, forced tokens and `--no-loop-escaping`
- [x] 1.2 Unit test of the detector: cycles of 1, 13, 608 and 2,048 tokens, one token short, one token different
- [x] 1.3 `mistral5_thinking_loop`: a synthetic model that never stops reasoning answers, plain, with MTP, batched and streamed; the next turn reuses the cache; without room nothing is added; switched off, it runs to the limit
      *CPU backend.*
- [ ] 1.4 `make test` and `make test-mistral5` in full, with 136
      *Needs the GPU.*
- [ ] 1.5 Nano: same speed as before, and a loop provoked on purpose ends in an answer
      *Needs the GPU. A prompt that loops on Nano is still to be found; upstream PR #1319 has two that do on V4.1.*
