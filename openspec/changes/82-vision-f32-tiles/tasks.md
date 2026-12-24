# Tasks

## 1. Decide and reproduce

- [x] 1.1 Get the owner's decision on the bit-for-bit exception; verify it is recorded in `proposal.md`
- [x] 1.2 Add a kernel test with an activation above 65,504; verify it fails on `main`

## 2. Port

- [x] 2.1 Port the F32 tiles and the threadgroup memory size; verify the test from 1.2 passes and text-only logits are byte-identical to `main`
- [x] 2.2 Encode a dark 1280x800 screenshot before and after; verify there are no NaN rows and the answer is not `<unk>`
- [x] 2.3 Time the encoder on a large image, A B B A, and update README on output identity; verify the numbers and the exception are written down

## 3. Check

- [x] 3.1 Run `make test`, `ds4_test --metal-kernels` and `make test-mistral5`; verify the output names the tests that ran
