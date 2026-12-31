# Tasks

## 1. Engine, then decide

- [x] 1.1 `com-steering/make_profile.py`, ported from `sf-ds4-1flash`; build `profiles/sf-m5-nano-xylolabs.sfsteer` from `spec-xylolabs-s130.npz`; verify its rows equal the npz and that blocks 6 to 41 are the only ones set
- [x] 1.2 Profile loader and `--steering-profile` in CLI and eval; verify a V4.1 profile, a cut file, a second slot and a phase other than `both` are refused, and Flash refuses Nano's profile
- [x] 1.3 Projection on `g->u` and `g->u_sh` before each residual write, in the Metal graph and in the CPU reference; verify Metal and CPU agree on Mistral 5 Mini with a random unit direction
- [x] 1.4 Verify every route is steered: prefill, short batches, decode, MTP verification, batched sessions
      *`test_steering_profile`, on the Mini. Two answers generated together with `--batched-session` failed on Metal before this change ("metal batched decode failed", also on `main` and in upstream): the native batch encodes the DeepSeek V4 graph. Mistral sessions now take turns.*
- [x] 1.5 Without a profile: `make test`, `make test-mistral5` and the parity oracle; verify logits are identical bit for bit to `main`
      *Parity with upstream f2593ef: 10 prompts of 10 identical, MTP included.*
- [x] 1.6 Compare with the baked GGUF: greedy text and logits on the same prompts, MTP on and off
      *Same top token at 145 of 145 positions read in blocks, 143 of 145 one token at a time; KL 0.016 and 0.018, against 0.145 for no steering and 0.005 for the baked file read in two ways. Long greedy texts part after some tens of tokens. MTP on and off: same text, both files.*
- [x] 1.7 S44, `closed` and `think`, baked and runtime, `m5x` judge
      *Runtime 38.8 closed and 37.1 think, baked 37.8 and 36.4, no refusal in either: a tie.*
- [x] 1.8 Decode and prefill speed: no profile, profile, baked; MTP on and off
      *A profile of strength 1e-30 does all the work and leaves the text alone, so it gives the cost by itself: with MTP -3.2% on code and -4.3% on Italian prose; without MTP -4.3%, measured with the real profile. Reading a prompt: no difference seen.*
- [x] 1.9 Write the figures in `com-steering/result.md`; owner decides whether to go on (Stop Rule)
      *All three conditions of the Stop Rule hold. The owner had delegated the decision on 2026-12-31, so parts 2 to 4 went on.*

## 2. Server

- [x] 2.1 Per-session switch and `--steering-profile-on-request`; refuse it with TP and distributed roles, and refuse `--steering-profile` on the server
- [x] 2.2 `-steering` ids, `/v1/models`, the 400s, `mistral-5-steered` refused with the new id in the message; port `test_steering_on_request`
- [x] 2.3 Slots of the other setting are not reused; a change of setting drops the live conversation
      *The conversation dropped by a change of setting is saved to its own store first.*
- [x] 2.4 `<kv-disk-dir>/steering/` bound to the profile's bytes, RAM budget shared; port `test_kv_steering_store`
- [x] 2.5 On the GPU: alternate steered and plain requests, one slot and `--batched-session 2`, with a restart in between; verify plain answers equal those of a server without a profile and no checkpoint crosses over
      *Service options of `m5-nano`, three prompts, thinking on and off: 36 answers of 36 as expected across a restart, 6 of 6 with two sessions generating together.*
- [x] 2.6 `docs/SERVER.md` and `--help`

## 3. sfctl

- [x] 3.1 `SF_IDS_<variant>` in `sfctl`, its README and `tests/test_sfctl.sh`; the test must look for the profile option in the variant's own arguments too
      *`sfctl` and its test are copied unchanged between children: the other children need the new copy at their next change.*
- [x] 3.2 `sf-m5.conf`: the profile in `SF_ARGS_nano`, steering ids for `nano` only, variant `steered` removed
- [x] 3.3 `sfctl info m5-nano` explains steering: which id to send with thinking on or off, a `curl` example of a steered request, no restart needed, and that alternating on one slot reads the prompt again. Verify by following only that text
- [x] 3.4 Remove `nano-steered` from `download.sh` and its test
- [x] 3.5 README ("Directional steering", "sfctl"), `AGENTS.md` steering row, `com-steering/README.md`

## 4. Keep, then clean

- [x] 4.1 Private repository `Chida82/sf-m5-steering-eval` for `steering-eval/`, as `sf-ds4-1flash` has: vectors, datasets, hand labels, results index
      *Owner's request, 2026-12-31. The source of the chosen direction, `Xylolabs/...-Uncensored`, can no longer be read without an account, so its `diff-xylolabs.npz` may be the only copy.*
- [x] 4.2 `com-steering/`: name that repository and the sources' revisions; add the missing `kpi.md`
- [x] 4.3 Verify in an empty folder: a clone of the private repository rebuilds the profile, byte for byte
      *Done with the spec in the private repository; the step before it (`extract_diff.py`) can no longer be repeated.*
- [x] 4.4 After the merge and `sfctl update m5`: a steered and a plain request on the service
- [x] 4.5 Give the owner the list to delete: the baked GGUF and its link in `serve/gguf`, `kv-steered/`, `steering-eval/`
      *Deleted on 2026-12-31 with the owner's go-ahead, after the check on the service. The baked GGUF, which is also the `m5x` judge, is rebuilt with `patch_gguf.py apply`; the data is in the private repository.*
