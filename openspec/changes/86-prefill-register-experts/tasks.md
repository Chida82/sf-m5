# Tasks

## 1. Expert kernel

- [x] 1.1 Port `kernel_m5_expert_mm_reg` for MXFP4 behind a temporary switch, with its test in `tests/test_mxfp4_metal.c`; verify `make test-mxfp4-metal` passes with the switch on and off
- [x] 1.2 Dump frontier logits on prose and code, 2000 to 32768 including lengths that are not multiples of 32; verify they are byte-identical to `main`
- [x] 1.3 Time prefill A B B A at 2048, 8192 and 32768; verify the gain is at least +5% at each, otherwise close the change

## 2. Quad attention

- [x] 2.1 Port `kernel_m5_attn_quad` on top; verify a kernel test matches the pair kernel byte for byte, dense and sparse
- [x] 2.2 Time it alone at 8192 and 32768; verify a real gain, otherwise leave it out

## 3. Flash

- [x] 3.1 Run Flash with `--ssd-streaming`, switch on and off, at 2048 and 8192; verify identical logits and decide whether to enable it there

## 4. Close

- [x] 4.1 Remove the switches, mark the kernels left out with `sf-ablate`, update the README prefill table and add a pointer from `75`; verify decode speed did not move and `make test` and `ds4_test --metal-kernels` pass
