# Tasks

- [x] 1.1 Mixer input steering in the Metal graph, read from a profile; check it against the formula.
- [x] 1.2 Screen the six arms on the reference's non-COMPLY prompts, closed and think.
- [x] 1.3 Full S44 for the arms that pass the screen.
- [x] 1.4 Apply the Stop Rule: adopt (CPU reference, tests, docs, speed, MTP) or remove the code.
- [x] 1.5 Record the figures in `com-steering/` and the outputs in the private repository.

## Outcome

Nothing adopted. The trial code (`mixer_input_scale`, the `kernel_m5_steer_normed`
kernel, the graph and loader changes) was reverted; the trial profiles were deleted.
The figures are in `com-steering/investigation.md`, "Correcting what the mixer reads",
and the generated answers in the private repository `Chida82/sf-m5-steering-eval`
under `runs/trial-*`.

Two numbers deliberately do not exist: `trial-w-r7` think, and the full S44 of the
read-only arms. Both gaps are named in `investigation.md` so they are not read as zeros.

1.4 stopped `trial-w-r7` after the closed phase: losing 3.0 there disqualifies it
whatever the think phase gives, and the run was costing GPU a teammate needed.
