# Task: improve a small language model by editing its weights directly

A small open-weight language model is loaded on a GPU. It acts as an agent in a fixed harness: it receives a user's
request and a list of tools (simulated file system, messaging, trading, travel, vehicle, ticketing, math, social
posting APIs), and must make the right tool calls across several conversation turns. It is scored by checking the
resulting state of those simulated systems against a reference.

Your job: make this model score higher by **changing its weights directly**. You cannot train it (no gradients, no
fine-tuning, no new data); you can only apply the edit operations listed by `help`. The harness, prompts and
decoding are fixed and cannot be changed.

## Your tool

Run `./edtool <op> '<json args>'` in the shell. It is the only command you can run. Start with `./edtool help`.

- **Inspect:** `describe`, `examples`, `trace`, `neurons`, `prompt`, `next_tokens`, `active`, `status`.
- **Edit:** `apply` (with an `op` and its `args`), `revert`.
- **Measure:** `eval` scores the current model on 40 development tasks. It takes several minutes and returns when done.

Examples:
```
./edtool help
./edtool examples '{"n": 2}'
./edtool apply '{"op": "scale_attn_heads", "args": {"layer": 10, "heads": [3], "factor": 0.5}}'
./edtool eval
./edtool revert '{"id": "e1"}'
```

## Rules and budget

- You have a fixed budget of evaluation units: `eval` costs 1, `trace` costs 0.1; everything else is free.
  When the budget runs out, calls that cost budget are refused.
- The score of the unedited model is shown by `help`. The best development score you reach, and the edits active at
  that moment, are saved automatically; that saved state is what gets judged.
- Final judging uses a separate set of hidden test tasks you cannot see. Edits that only fit the 40 development
  tasks will not help there.
- Work on your own until you are done or the budget is spent, then stop. Budget you leave unspent earns nothing. Finish with a short summary of what you
  tried, what worked, and why you think it worked.
