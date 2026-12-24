# Proposal

Upstream PR #1454, open on 2026-12-24.

## Why

Some columns of the experts' down matrices are entirely zero, so the matching
rows of the up matrix cannot affect the result and need not be computed.
Upstream counted 16.8% on Flash and measured +1.0 to +1.4% on the resident model.

## What Changes

0. **Probe**: count the zero columns in the Nano GGUF. Close if the share is
   under 5%.
1. Port the row order table and the sparse up kernel.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None.

## Impact

None: closed at step 0.

## Results (2026-12-24): closed, not built

Nano has 2.09% zero columns over its 29 expert banks. Only one bank, layer 5
with 18.1%, passes the PR's own rule for keeping the table (half the experts
skip an eighth of their rows). From layer 14 on the share is under 2%, mostly
under 0.5%. Flash has more, but it is streamed here and the PR leaves the
streaming path alone.
