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
- [x] 3.1 Owner: decide whether the service uses it, and whether to publish it on Hugging Face
      *Both, 2026-12-27.*
- [x] 3.2 Add `flash-live` to `download.sh` and its test, and point `m5-flash` of `sfctl/sf-m5.conf` at it
- [x] 3.3 Upload it with its card and license; verify the hash on the Hub is the one of the local file
- [x] 3.4 Put the local file in the Hugging Face cache without a second copy; verify `./download.sh flash-live` downloads nothing
      *Moved with the client's own `publish_blob_to_shared_store`. Verified with the `hf download` that `download.sh` runs: 9 KB received. The links in `gguf/` were made by hand, to leave out the six minutes of checksum: the file had just been hashed.*
- [x] 3.5 Update the installed service and start `m5-flash`; verify an answer and its speed
      *Code 20.0 and Italian 21.2 tokens/s, one answer each, while the upload was running; 96.7 GiB locked.*
