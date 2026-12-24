# Tasks

## 1. Probe

- [x] 1.1 Split a Flash decode token into router wait, expert reads and GPU work, plain and `--mtp`; verify the table is in `proposal.md`, and close the change if the router wait is under 3%

## 2. Port

- [x] 2.1 Add the mark and wait calls and the overlapped path behind a temporary switch; verify a failed command buffer still reports an error
- [x] 2.2 Compare greedy logprobs, plain and `--mtp`, with a cold and a warm expert cache; verify they are byte-identical to `main`

## 3. Measure and close

- [x] 3.1 Time Flash decode A B B A, plain and `--mtp`; verify at least +2%, otherwise close (`--mtp` measured +1.0%; kept by owner decision)
- [x] 3.2 Remove the switch and update the README Flash table; verify `make test`, `make test-metal-ssd-experts` and `make test-metal-ssd-reuse` pass
