# Tasks

## 1. Build

- [x] 1.1 RAM tier in `ds4_kvstore.c` and `--kv-ram-space` on the server
- [x] 1.2 Test on the CPU backend: reuse, eviction, discard, shutdown, long checkpoints; verify it fails on each bug tried on purpose
- [x] 1.3 Run the test with the address, undefined-behaviour and thread sanitizers
- [x] 1.4 Same requests to the server on the CPU backend with and without the tier; verify same answers and same hits
- [x] 1.5 `make test`

## 2. On the GPU

- [x] 2.1 `./ds4_test --metal-kernels`, `make test-mistral5`, parity oracle
- [x] 2.2 Nano: alternate conversations with the tier on and off; verify same answers, and decode speed while a large checkpoint moves to disk
- [x] 2.3 Flash: the same with `--ssd-streaming`

## 3. Land

- [x] 3.1 `sfctl`: 8 GB for `nano` and `steered`, 6 GB for `flash`
- [ ] 3.2 Port to the other children
