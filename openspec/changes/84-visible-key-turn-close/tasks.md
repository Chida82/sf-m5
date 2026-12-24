# Tasks

## 1. Port

- [x] 1.1 Add upstream's `test_mistral5_visible_eos` first; verify it fails on `main`
- [x] 1.2 Port the helper and its three call sites; verify the test passes and an answer `AB` still does not match a stored `A`

## 2. Check

- [ ] 2.1 Run a two-turn chat without reasoning, live and after a restart with the disk cache; verify the session tokens equal the rendered prompt, `</s>` included
- [x] 2.2 Run `make test` and `make test-mistral5`; verify the output names the tests that ran
