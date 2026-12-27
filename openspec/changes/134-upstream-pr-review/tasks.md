## 1. Fixes that keep the bits

- [x] 1.1 Port #1437 and #1446; verify the streamed retry on the Mini
- [x] 1.2 Port #1481; verify it builds. The test needs a model: see 3.1
- [x] 1.3 Port #1500; verify the new case fails before and passes after
- [x] 1.4 Port the first commit of #1469; verify `tests/test_sampling` and the time of the sampler alone

## 2. Changes that alter answers

- [ ] 2.1 #1472, narrower: nine questions with reasoning off, before and after, Nano and Flash
- [ ] 2.2 #1452: six images with known text, before and after
- [ ] 2.3 #1431: ask for the literal markers, buffered and streamed; port only if the defect shows

## 3. Checks that need the GPU

- [ ] 3.1 `make test`, `make test-mistral5`, `--prompt-prefix-mistral5` on Nano
- [ ] 3.2 Speed at the default sampling settings, Nano and Flash, before and after 1.4
- [ ] 3.3 From `116`: Nano on a Mac kept warm for five minutes
