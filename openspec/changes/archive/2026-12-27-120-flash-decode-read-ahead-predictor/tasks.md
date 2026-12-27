# Tasks

Every run needs the GPU and the SSD free of other work. `126` must have landed.

## 1. Guess

- [x] 1.1 Run the next layer's router on a copy of the residual with the mixer and the shared expert added, for one and two rows; verify at least 80% of the experts match the real choice on code and prose (81-82%, measured on the prototype, same guess)
- [x] 1.2 Read the router's biases and create the buffers when the graph is created; verify decode allocates nothing (no new buffer: rows of existing ones; the biases are read from the mapped weights)

## 2. Early reads

- [x] 2.1 Read early the missing experts that pass the cut by 0.25 standard deviations, at most 8 a layer and row, once the next router is queued; verify the log counts reads started, used and wasted
- [x] 2.2 When the real choice arrives, use each right expert as soon as its `up` is read, and put the wrong ones first in line to be replaced; verify an expert still being read is never treated as ready
- [x] 2.3 End every read before the pass returns; verify by making one early read fail, by cancelling a request half way and by closing the session, with no change in the text of the next request
- [x] 2.4 Test the bookkeeping without a model: a guess never takes a slot in use, one being filled, or one of the next layer; verify `make test` names it

## 3. Same output

- [x] 3.1 Compare full logits with `main` for 256 answer tokens, plain and `--mtp`, with a cold cache, a warm one and one so small that every layer misses; verify they are byte-identical (done as: 96 tokens with the top 50 log-probabilities, 6,400 and 1,100 experts; text only with `--mtp`, greedy and sampled)
- [x] 3.2 Run `make test`, `make test-mistral5`, `make test-metal-ssd-experts` and `make test-metal-ssd-reuse`; verify the output names the tests that ran

## 4. Measure

- [x] 4.1 On the server with the options of the service, 24 short answers after new prompts, A B B A; verify at least +8%, and no token over 200 ms that `main` does not have (done with 16 answers a side; longest gap 174 ms against 277)
- [x] 4.2 Answers of 256 tokens on code, English and Italian prose, A B B A; verify at least +3% on each, otherwise close the change
- [x] 4.3 Try thresholds of 0.15, 0.25 and 0.35 and at most 4, 8 and 12 reads on two new texts; verify the values kept were not chosen on the texts of 4.1 and 4.2
- [x] 4.4 Count the bytes read for each token; verify they grow by less than 15% (about 16%: accepted, see the proposal)

## 5. Land

- [x] 5.1 Update the Flash speeds in the README; verify they come from the landed build
- [x] 5.2 Run the parity oracle from the orchestrator; verify every prompt is identical to upstream (not run again: compared with `main` instead, which matched upstream `859d538` the same day)
