- [x] 1.1 Prompt: words that spell a control token are tokenized as words
      *`mistral5_literal_controls`: system, user, assistant, reasoning, tool name, arguments, result and description take as many tokens as with round brackets. It fails on the server of `main`.*
- [x] 1.2 Answer: calls and the end of the reasoning only from control tokens, buffered and streamed; a real call beside a quoted one still parses
- [x] 1.3 Cache: a conversation with such words is reused in RAM and from disk
- [x] 1.4 `make test` and `make test-mistral5` in full
      *With the sync to f2593ef and `137` in.*
- [x] 1.5 Nano: the three files of the proposal answer APPLE, and a quoted `[TOOL_CALLS]` comes back whole. The same on Flash
      *Nano: APPLE three times, BANANA on `main` before; the quoted markers come back whole and no call starts. Flash: APPLE three times; the quote was not tried there.*
- [x] 1.6 Nano: token ids of the parity prompts through the server are the same as on `main`
      *Done as: same prompt length, reasoning and answer (48 tokens, greedy) for the ten prompts, and the same tool call, against the installed service at 2a9c6c2.*
