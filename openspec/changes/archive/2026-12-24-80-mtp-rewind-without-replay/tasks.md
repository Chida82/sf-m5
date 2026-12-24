# Tasks

## 1. Reproduce

- [x] 1.1 On unmodified `main`, with `--mtp --trace` and temperature 0, send short questions after a prompt of about 5k tokens and one tool call; verify the trace shows a rewind that costs a full prefill, and record `rewind_ms`

## 2. Port

- [x] 2.1 Port #1432 with its parity test; verify `make test-mistral5` names and passes the new case
- [x] 2.2 Port #1497 with `--mistral5-pair-rewind`; verify the test passes on Nano with MTP and is not reported as skipped

## 3. Check

- [x] 3.1 Repeat 1.1 on the new build; verify no replay and the same visible text, tool calls and finish reasons
- [x] 3.2 Run the greedy and fixed-seed sampled texts, plain and `--mtp`, against `main`; verify identical output
- [x] 3.3 Run `make test` and `ds4_test --metal-kernels`; verify the output names the tests that ran
