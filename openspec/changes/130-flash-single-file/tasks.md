# Tasks

- [x] 1.1 Measure whether another order of the experts on the disk is read faster
- [x] 1.2 Write the file and compare every byte with the originals
- [x] 1.3 Read it in the engine; verify in the test of the paged cache, with two faults made on purpose, that the test finds them
- [x] 1.4 Refuse it where it cannot be read: CPU, no `--ssd-streaming`, small cache, `--write-live-experts`, and `sf-m5` of `128`
- [x] 2.1 Compare logits, `--mtp` text and an image with the two files
- [x] 2.2 Compare speed: answers, a long prompt and the server
      *Server: one order only.*
- [x] 2.3 Run `make test`, `make test-mistral5`, `make test-metal-ssd-experts` and `make test-metal-ssd-reuse`
      *51 PASS and one SKIP (NumPy) in `test-mistral5`.*
- [ ] 3.1 Owner: decide whether the service uses it, and whether to publish it on Hugging Face
