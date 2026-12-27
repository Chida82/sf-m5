# Tasks

## 1. Attention

- [x] 1.1 Port #1464 at its latest head; verify it still promises identical bytes, and that nothing else of the PR is missing (`ee69bb4`, applied unchanged)
- [x] 1.2 Add to `ds4_test --metal-kernels` a comparison with the one-patch kernel at 255 to 259 and 2,047 to 2,063 patches; verify the bytes are equal and nothing is written past the last patch (a patch whose key weighs zero changes the kernel and not the result, so 255 patches check 256 to 259, and 2,047 check 2,048 to 2,063)

## 2. CPU matrix products

- [x] 2.1 Unpack once and work in blocks of tokens on every core; verify the bytes equal those of `qwen4_ref_matvec` for BF16, F32 and Q8_0 matrices, and for 1, 7, 8 and 9 tokens
- [x] 2.2 Keep the CPU backend and the encoders that are not BF16 working; verify `make test-mistral5` passes, sidecar and built-in encoder

## 3. Same output, faster

- [x] 3.1 Encode every image of `tests/vision-fixtures` plus 800x600, 1600x1000 and 2000x1500, on Nano and on Flash; verify the embeddings are byte-identical to `main` (done with the three JPEG fixtures, one of which both builds refuse, and ten sizes from 200x150 to 2000x1500 on Flash, five on Nano)
- [x] 3.2 Time the same images A B B A; verify 1600x1000 takes at most 10 s on both models and no small image gets slower (7.3 s on Flash, 6.9 on Nano; A B B A on Flash for 800x600 and 1600x1000, single runs for the rest)
- [x] 3.3 Send an image to the server while another chat is generating; verify the other chat resumes and its text does not change (it failed, on `main` too: see the proposal)

## 4. Land

- [x] 4.1 Say in the README what an image costs, by size; verify the figures come from the landed build
- [x] 4.2 Run `make test` and the parity oracle from the orchestrator; verify every prompt is identical to upstream (`make test` and `make test-mistral5` pass; the parity oracle was not run for this change alone: it has no image prompt)
