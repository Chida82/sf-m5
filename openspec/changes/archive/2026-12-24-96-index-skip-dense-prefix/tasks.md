# Tasks

## 1. Build and compare

- [x] 1.1 Build it behind a temporary switch; verify Nano logits are bit for bit identical with it on and off, plain and `--mtp`
- [x] 1.2 Measure the gain, alternating on and off; verify it is outside the noise, otherwise close the change
- [x] 1.3 Compare Flash logits too; verify they are identical

## 2. Land

- [x] 2.1 Remove the switch and add a regression test; verify it passes
- [x] 2.2 Run `make test`, `./ds4_test --metal-kernels`, `make test-mistral5` and the parity oracle; verify they pass
