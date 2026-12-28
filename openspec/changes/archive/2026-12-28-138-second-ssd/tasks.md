- [x] 1.1 First version: a fixed quarter of every matrix from the copy; same text with one drive, with two, and with a drive that fails after 3,000 reads
- [x] 1.2 Drives alone: a fixed share, two ends, one queue; size of the pieces and threads; memory pages and file cache
- [x] 1.3 One queue for the reads the GPU waits for and for the guesses, with one drive or two
- [x] 1.4 Reads skip the file cache beside a large expert cache, use it beside a small one; blocks of RAM on 4 KiB tried and left out
- [x] 1.5 `--ssd-streaming-copy` in CLI, server, bench, eval
- [x] 1.6 Tests without a model: bytes from the copy, a copy cut short, a read that fails on both, guesses dropped or confirmed at random with the cache full and filling up, the separate file of `118` never read from the copy
- [x] 1.7 A missing file, a file of the right size with other bytes, a file that never opens: not used, the log says so, Flash answers from one drive
      *By hand, on Flash. A drive unplugged while it reads was not tried: the tests cut the copy short instead.*
- [x] 1.8 `make test`, `make test-mxfp4-metal`, `make test-mistral5`
- [x] 1.9 Same text and speed in a chat: before, one drive, two drives
- [x] 1.10 `docs/SSD_STREAMING.md`, `docs/MISTRAL5.md`, README, `sfctl/sf-m5.conf`
- [x] 1.11 The `m5-flash` service reads from one drive
      *Owner's decision, 2026-12-28: the second drive is for work on this engine, by hand.
      So whether macOS lets a background service open an external drive was not tried.*
