# Lab notebook: Claude models as direct weight editors of small Qwen models

Dated entries, newest last. Each problem records what we saw, the cause, the fix, and whether it affects any result.
Runs hit by a problem are kept, not deleted, under `runs/_aborted/<run>-<reason>/`.
Times are US Eastern.

## Setup facts that shape everything
- One RTX 3090 (24 GB) in a WSL2 desktop with 4 CPU cores and 23 GB RAM. The Claude editors first ran on a separate VPS (8 GB RAM) and reached the desktop's edit server through an SSH tunnel.
- Task: BFCL v4 multi_turn_base, 200 tasks: 60 train (the editor may inspect them), 40 dev (scored per eval),
  100 test (hidden, used once per run). Students are Qwen3-0.6B and Qwen3-1.7B in bf16, greedy decoding, thinking off.
- Scorer check: BFCL's own reference answers pass 200/200 (`scripts/sanity_oracle.py`).

## 26 Nov

**Baseline speed.** A 0.6B dev eval took 248 s with up to 384 new tokens per step. We capped it at 256 tokens and
restarted the baselines, so every arm runs under identical settings. *Impact:* none; all reported numbers use 256.

**Killing jobs over SSH killed the SSH session itself.** `pkill -f <pattern>` matched its own command line.
*Fix:* `scripts/stopjobs.sh` with bracketed patterns, run as a file. *Lesson:* never pkill a pattern that appears in
your own command; this happened again on 27 Nov (see below).

**Desktop ports unreachable from the VPS (only SSH worked).** *Fix:* an SSH tunnel from the VPS to the desktop's edit-server port.

## 27 Nov

**Baselines finished (untouched models).**

| Model | Dev (40) | Test (100) greedy | Test sampled, seeds 1/2/3 | Test turn credit |
|---|---|---|---|---|
| Qwen3-0.6B | 5% | 4% | 4 / 5 / 5% | 0.12 |
| Qwen3-1.7B | 5% | 10% | 8 / 10 / 11% | 0.23 |

Most failures are wrong calls, not malformed ones (1-4 bad-JSON outputs per 100 tasks). Both models land at 5% on
the 40 dev tasks (2 tasks), so dev accuracy is a coarse signal, and turn credit is what editors can actually move.

**Pilot hung for about 6.5 hours (23:00-05:30).** The orchestrator launched the edit server over SSH. The
backgrounded server kept the SSH channel open, so the launch call never returned.
*Fix:* launch with a 30 s timeout and don't wait on it. *Impact:* lost time only.

**Pilot crashed after the control finished.** The edit server exits on `finish`, and the orchestrator then sent a
second `finish`. *Fix:* the orchestrator tolerates this, and a run with saved edits resumes straight at the test eval.

**Reproducibility confirmed.** The hill-climber pilot kept 0 edits, and its test results matched the base model's
exactly: greedy 0.04 / TC 0.1185, and sampled seeds 1 and 2 to every digit. Edits replay bit-exactly
(`tests/test_edits.py`).

**The editor was loading about 312k tokens of context per step.** `claude -p` in the sandbox inherited every account-level MCP connector. *Fix:* `--strict-mcp-config --mcp-config '{"mcpServers":{}}' --setting-sources
project --disable-slash-commands`, plus auto-memory off. Context per step fell from 312k to 5.4k tokens, and a
smoke test's cost fell from $0.31 to $0.0006. A leak check confirmed no personal files reach the editor (only the
account email that Claude Code attaches automatically). *Impact:* the Haiku pilot's cost figure ($0.72) is inflated
and is not used.

**Long evals were backgrounded and polled.** A dev eval (about 4 min) exceeded the 2-min Bash default, so the editor
polled output files and wasted turns. *Fix:* `BASH_DEFAULT_TIMEOUT_MS` / `BASH_MAX_TIMEOUT_MS` and background tasks
off. This was later raised to 30 min, because evals got slower while the GPU was shared.

**Editors couldn't see the exact harness prompt.** Haiku hand-built a prompt that didn't match the chat template.
*Fix:* a free `prompt` op that returns the exact text the harness feeds the model.

**BUG: `token_logit_shift` did nothing.** Haiku caught it: `<tool_call>` +8 left every probability unchanged, and
"The" −8 *raised* it. *Cause:* the op added `delta·u` to the bf16 output-embedding row, with `u` scaled so that
`h·u ≈ 1` only for the *mean* hidden state. The change was tiny relative to bf16 precision and mostly rounded away,
and its sign at any real position was arbitrary. *Fix:* replaced it with an exact output-logit bias (a forward hook
on `lm_head`, equivalent to adding a bias term). A new test checks that +3 moves exactly that token's logit by +3 at
every position, leaves every other logit alone, and that a negative delta lowers it.
*Impact:* both Haiku runs before the fix are invalid (`_aborted/haiku-q06-r1-broken-logit-shift`). Controls were
unaffected (the pilot climb never used the op). *Lesson:* test an op's *effect size and sign*, not just "the logits
changed"; the original test only checked the latter.

**Running two jobs on the GPU at once doesn't pay.** With a second eval running beside it, a dev eval went from
245 s to 452 s, about 1.08× total throughput. One job saturates the 3090 (91-100% utilization, about 345 W).
Decision: one job at a time. *Fix instead:* runs that keep 0 edits reuse the base test results, which is valid
by the bit-exact check above and saves 40-60 GPU-minutes per run.

**A restart helper fired on a stale log line and launched a duplicate orchestrator.** It matched
"haiku-q06-r1: editing done" from the invalidated earlier run. The duplicate was caught while it was still waiting
for the GPU and stopped before it touched anything. *Lesson:* trigger on the run's own files (`final_edits.pt`)
or on new log lines only, never on a grep of the whole log.

**Haiku stops early.** Haiku ended its own session after using 2.1, 4.1, and about 5 of 20 budget units, even with
"unspent budget earns nothing" in the brief. It reasoned that further blind logit searches were low-value.
*Fix (protocol change):* when an editor ends its turn with ≥1 unit left, the same session is resumed with one fixed
message, identical for every editor: "You still have N budget units. Budget you leave unspent earns nothing. Keep
working on improving the model until the budget is spent, then give your final summary." Up to 6 resumes.
The budget left at each stop is saved to `runs/<id>/stops.json`. The first natural stopping point is itself a
measured outcome (persistence by model tier). The natural-stop run is kept as
`_aborted/haiku-q06-r1-natural-stop-4.1of20`. Verified working at 09:10: Haiku resumed and continued past eval 8.

**Moved the experiment to the desktop (10:17).** The orchestrator, the Claude editors (`claude -p`) and the GPU now
all run on the desktop. No SSH tunnel and no VPS in the loop, which removes the VPS memory pressure and a second
machine as failure points. Hand-off: a VPS script waited for `runs/haiku-q06-r1/final_edits.pt`, stopped the VPS
orchestrator, ran `stopjobs.sh` here, and started the local queue in tmux `we-orch`. The local queue resumed
haiku-q06-r1 at its test eval at 10:16:54. Checked afterwards: exactly one orchestrator and one eval process here,
none left on the VPS, and Haiku's `transcript.jsonl` and `stops.json` had been copied over before the stop. The
desktop Claude CLI is logged in again. A smoke test with the editors' exact sandbox flags cost $0.0005. The VPS log
history, now complete through the hand-off, is in `logs/orchestrator-vps.log`. *Impact:* none on results. Editors
get the same brief, tools, budget, server and resume message; only the transport changed.

**haiku-q06-r1: first full run under the resume protocol (editing done 10:16).** 20 evals, 19.1 of 20 units used,
89.5 min of editing, $0.060 over 3 sessions ($0.010 / $0.023 / $0.027, 36 turns). Stops: first natural stop with
14.9 units left (about 5 used, in line with the earlier 2.1 / 4.1 / about 5), then 2.9, then 0.9. The best dev
state came at eval 3, a single `<|im_end|>` -4 logit shift (accuracy 5%, turn credit 0.1187 -> 0.1375). The next 17
evals tried steering vectors, MLP neuron scaling and attention head scaling, and none beat it. Steering twice broke
the model (eval 7: 0% / TC 0.00; eval 9: 0% / TC 0.04). Eval 13 reached TC 0.1433 but lost a task (2.5%), so
best-dev selection (accuracy first, then turn credit) kept eval 3. Final state: that one edit. *Observation (n=1):*
the resumes spent 14 more units and found nothing better, so for Haiku, persistence so far adds spend, not gain.

**haiku-q06-r1 test result (10:59): the first edit that carries over to test.** The single `<|im_end|>` -4 shift
gives greedy 5% (base 4%), TC 0.136 (base 0.119), and sampled seeds 1/2/3 at 5 / 6 / 8% (base 4 / 5 / 5%),
TC 0.133 / 0.154 / 0.157. Paired by task against the base: greedy gains 1 task and loses 0, with turns up on 4
tasks and down on 0. Across the 300 sampled task-runs it gains 5 and loses 0 (task 133 in all 3 seeds, plus 102 and
135), with turns up on 14 and down on 3. Mechanism: making end-of-turn less likely makes the model keep calling tools
(mean calls per task 3.76 -> 4.12 greedy). That suits BFCL multi-turn, where stopping early after one call is a
common failure. *Caveat:* tiny effect, sampled seeds share tasks so they're not independent, and n=1 run. This is
the kind of "fix a failure mode" gain the plan predicted, not a new ability.

**sonnet-q06-r1 (editing 11:03-13:26, test done 14:38): big dev gain, much of it gone on test.** Sonnet used
19.6 of 20 units in one session, so it never needed the resume message (Haiku first stopped with 14.9 left). Cost:
$0.32 over 30 turns and 143 min. Final edits: `<tool_call>` +6 output-logit bias and all 16 layer-27 attention
heads x0.9. Dev 5% -> 7.5% (2 -> 3 tasks), TC 0.119 -> 0.183. Test greedy 4% (= base), TC 0.144 (base 0.119).
Sampled seeds 6 / 5 / 5% (base 4 / 5 / 5%), TC 0.150 / 0.149 / 0.142. Paired by task: greedy gains 0 and loses 0,
with turns up on 7 tasks and down on 1. Across the sampled runs it gains 3 and loses 1, with turns up on 19 and down
on 3. Mean calls per task rose 3.8 -> 9.2 (greedy), because the model now often loops until the 10-step limit. That
made the test eval slower (72 min vs 42 for Haiku).
*Observations:* (1) Sonnet diagnosed the same failure mode as Haiku from the other side. Haiku suppressed
end-of-turn, and Sonnet boosted the tool-call token, after seeing that the base model puts 66% on "I" and <2% on
`<tool_call>` as the first token. (2) Sonnet measured its trade-off as it went: empty-turn failures fell 9 -> 3
while step-limit hits rose 1 -> 22. In its own summary it flagged that the layer-27 gain (0.177 -> 0.183) "could
easily be noise". (3) **Winner's curse:** picking the best of 20 dev evals on 40 tasks inflates the dev score. Dev
TC +0.064 shrank to test TC +0.025, and Haiku's +0.019 shrank to +0.018. The paper must report test, never dev.
(4) Persistence by tier: Sonnet spent its budget unprompted, and Haiku needed 2 resumes.

**Editor reasoning effort pinned to medium; Opus approved and queued (16:05).** The author approved Opus.
Before queueing it, I checked which effort level the editors had run at. The `claude -p` command never set one. Per
the Claude Code docs, Haiku 5.5, Sonnet 5.5, Opus 5.5 and Fable 5.2 all default to *medium* (the platform docs list
Fable 5.2 at high, an unresolved conflict). Haiku and Sonnet have no saved per-model level, and the user-level
`effortLevel: high` is ignored by 5.5 models, so **haiku-q06-r1 and sonnet-q06-r1 ran at medium**. But the author's user
settings save **Opus 5.5 at xhigh**. Unpinned, Opus could have run at xhigh if any user setting reached the editor,
which is an unfair advantage. *Fix:* the orchestrator now sets `CLAUDE_CODE_EFFORT_LEVEL=medium` for every editor
(this env var outranks `--effort` and saved levels) and logs `effort=` on the server-ready line. *Impact:* none on
the finished runs, which already ran at medium; this makes it explicit and identical for every editor from here on.
The paper should state "all editors at Claude Code's default effort (medium)". Running every tier at a higher effort
would be a separate condition, needing reruns of all editors. Queue change: `opus-q06-r1` goes right after
`climb-q06-r1`, and `opus-q17-r1` after `sonnet-q17-r1`. The orchestrator was paused with STOP after the climb job
and restarted to load the new code. Opus smoke test under the editor flags: $0.03.

**climb-q06-r1 (14:42-16:05): the hill-climber kept 0 edits.** None of its 20 random-perturbation proposals beat the
base on dev (best was a tie at 5% / TC 0.119; worst 0% / TC 0.090), so the test result is the base result (copied),
as in the pilot. *Observation:* blind search over the same ops finds nothing in 20 evals, while both Claude editors
found the "make it call tools" lever within 2-5 evals. That is the clearest editor-vs-control contrast so far.

**opus-q06-r1 (editing 16:11-18:55, test done 20:28): best test result so far.** Effort was pinned at medium
(checked in the live process environment). Final edits: three output-logit biases, `<tool_call>` +7, ` ["` -3 and
`<|im_end|>` -2. Dev 5% -> 7.5%, TC 0.119 -> 0.190. Test greedy **6%** (base 4%), TC **0.165** (base 0.119).
Sampled seeds 8 / 5 / 5% (base 4 / 5 / 5%), TC 0.172 / 0.168 / 0.159. Paired by task: greedy gains 2 (133, 135) and
loses 0, with turns up on 10 tasks and down on 1. Across the sampled runs it gains 6 and loses 2, with turns up on 30
and down on 3. Cost **$2.99** over 2 sessions and 62 turns ($1.23 + $1.76), 165 min of editing. Like Sonnet, it
loops more: step-limit hits went 1 -> 50 on greedy test and calls per task 3.8 -> 10.3, so the test eval took
93 min.
*Observations:* (1) **Opus stopped on purpose with 8.1 units left.** Its summary said it "left the rest on purpose"
because further evals looked low-value. After the resume message it spent the rest (to 0.1 left), and the last
eval produced the final best state (TC 0.183 -> 0.190), which Opus itself called possible noise. So first-stop
persistence isn't ordered by tier: Haiku stopped with 14.9 left, Opus with 8.1, Sonnet with 0.4. Opus's stop was an
explicit cost-benefit judgement, Haiku's was giving up. (2) Opus mapped the optimum before committing: it swept
`<tool_call>` +3/+6/+7/+8/+9/+10/+26 to find a plateau at +6..+8 that breaks above +9. (3) It was the only editor
so far to target a specific semantic failure: the model wrote numeric lists as strings (`['45.99', ...]`) and
retried to the step limit. Opus penalised the ` ["` token, checked that string lists can still be written via
` [` then `"`, and confirmed the fix on the training task. (4) Opus also listed the failures its levers can't
reach (invented arguments, path vs name, a skipped `cd`). (5) Steering vectors were neutral or harmful for all
three editors.

**random-q06-r1 (20:33-21:55): kept 0 edits.** No random edit beat the base on dev (ties at 5% / TC 0.119; worst
2.5% / TC 0.081), so the test result is the base result (copied).

**Replicate 1 on Qwen3-0.6B is complete.** Test set, 100 tasks:

| Editor | Greedy acc | Greedy TC | Sampled acc (seeds 1/2/3) | Paired greedy gained / lost | Editor $ | Edits kept |
|---|---|---|---|---|---|---|
| base | 4% | 0.119 | 4 / 5 / 5% | – | – | – |
| random | 4% | 0.119 | 4 / 5 / 5% | 0 / 0 | 0 | 0 |
| climb | 4% | 0.119 | 4 / 5 / 5% | 0 / 0 | 0 | 0 |
| Haiku 5.5 | 5% | 0.136 | 5 / 6 / 8% | 1 / 0 | 0.06 | 1 |
| Sonnet 5.5 | 4% | 0.144 | 6 / 5 / 5% | 0 / 0 | 0.32 | 2 |
| Opus 5.5 | 6% | 0.165 | 8 / 5 / 5% | 2 / 0 | 2.99 | 3 |

Turn credit rises with tier (0.136 < 0.144 < 0.165), and both controls find nothing. n=1 per cell; the 1.7B runs and
replicate 2 come next.

## 28 Nov

**haiku-q17-r1 (editing 22:02-00:15, test done 01:16): dev gain did not carry over to test.** Final edits:
`<|im_end|>` -3, plus x1.5 on 5 MLP neurons in layer 22 and 3 in layer 24. Dev 5% -> 10% (2 -> 4 tasks),
TC 0.131 -> 0.181. Test greedy 10% (= base), TC 0.230 (base 0.232). Sampled seeds 8 / 8 / 10% (base 8 / 10 / 11%).
Paired by task: greedy gains 0 and loses 0, with turns up on 1 task and down on 1. Across the sampled runs it gains
1 and loses 4. Cost $0.15 over 47 turns, 19.3 of 20 units used, 132 min of editing. Stops: first natural stop
with 16.7 left, then 9.7, 4.7, 3.7, 0.7, so it needed 4 resumes (on 0.6B it needed 2).
*Observations:* (1) This is the clearest winner's curse yet: doubling dev accuracy (+2 tasks of 40) gave nothing on
test. The neuron-scaling edits that produced the jump were found by trying neurons at layers 18-27 and keeping
whichever scored best on dev. (2) The 1.7B base already calls tools more (5.0 calls per test task vs 3.8 for the
0.6B), so the "don't stop, keep calling" lever has less room. The end-of-turn shift alone gave dev +1 task (eval 2)
and nothing larger.

**Fable approved for the 0.6B model (06:05).** The author approved Fable on the smaller model. `fable-q06-r1`
(`claude-fable-5-2`, budget 20, effort pinned at medium like every other editor) runs right after sonnet-q17-r1's
test eval, ahead of opus-q17-r1. Smoke test under the editor flags: $0.08. Note: the Claude Code docs list Fable 5.2's
default effort as medium and the platform docs list it as high. The pin makes that moot.

**sonnet-q17-r1 (editing 01:23-04:29, test done 06:24): the first clear test gain.** Test greedy **15%** (base 10%),
TC **0.289** (base 0.232). Sampled seeds **13 / 14 / 14%** (base 8 / 10 / 11%), TC 0.257 / 0.277 / 0.296
(base 0.192 / 0.227 / 0.231). Paired by task: greedy gains 6 and loses 1. Across the sampled runs it gains 18 and
loses 6 (tasks 113, 116 and 167 gained under every seed), with turns up on 50 and down on 17. Dev 5% -> 17.5%, so
the winner's curse still took about 60% of the dev gain, but a real effect survived. Cost $0.47 over 33 turns, 187 min
of editing, 19.5 of 20 units in one session (stopped with 0.5 left; no resume needed, as on 0.6B).
Final edits: a **steering vector at layer 14, alpha 0.3**, built from the contrast between an "expert agent" system
prompt ("check which directory you are in, look up any needed ids or codes with tools, then perform every requested
action exactly") and "You are a helpful assistant", on 3 example requests. Plus `<tool_call>` +5 in total
(+2, +1.5, +1.5) and `/` and `./` at -4 each.
*Observations:* (1) **Sonnet distilled a better system prompt into the activations.** It wrote the behaviour it
wanted as an instruction and used the prompt-contrast steer to make it the default. This is the first editor to
use steering productively. On 0.6B, steering was neutral or harmful for all three editors, so the larger student's
representations may be more steerable. (2) Sonnet swept the layer and strength (layers 11/13/14/16/19,
alpha 0.22-1.0) and recorded the loop trade-off (alpha 0.55 caused 49-58 step-limit hits, 0.3 only 6). (3) Its own
summary warned that the last +1.5 boost (12.5% -> 17.5%) might not hold up and to "expect a smaller gain on the
hidden test tasks". That was right: the effect shrank but survived. (4) Looping again: calls per test task 5.0 -> 10.0
and step-limit hits 1 -> 37 (greedy), so the test eval took 115 min. The net effect is still positive.

**fable-q06-r1 (editing 06:28-09:49, test done 11:04): cleanest paired result, by far the most expensive.** Final
edits: `<tool_call>` +6 and `<|im_end|>` -3, which combines Sonnet's lever and Haiku's. Dev 5% -> 10%, TC 0.119 ->
0.208. Test greedy 5% (base 4%), TC **0.161** (base 0.119). Sampled seeds **6 / 7 / 8%** (base 4 / 5 / 5%),
TC 0.160 / 0.171 / 0.175. Paired by task: greedy gains 1 and loses 0, with turns up on 11 tasks and down on 1.
Across the sampled runs it gains **7 and loses 0**, with turns up on 28 and down on 1. Cost **$10.30** over 74 turns
($3.99 + $6.31), 200 min of editing. That is 3.4x Opus and 32x Sonnet on the same student. Loops: step-limit hits
1 -> 43 (greedy), so the test eval took 75 min.
*Observations:* (1) Fable stopped on purpose with 13.3 units left ("nothing else I tried showed promise"), like
Opus (8.1 left). After the resume it spent the rest, and the extra units found the `<|im_end|>` -3 addition (dev
7.5% -> 10%). So for both top-tier editors the resume protocol bought the final state. (2) It used free probes to
reason instead of spending evals. It showed the model "knows" when more work remains only within a single message:
after `</tool_call>` the model chains another call 87% of the time when a second step is pending and 0.02% when
done. It used that to motivate the end-of-turn penalty, and it dropped neuron and steering ideas after probes alone.
(3) Fable mapped a plateau of 4 neighbouring settings with identical dev scores. It noted that the tie-break rule
(the first state to reach a score wins) kept the loopier +6/-3 variant over +5/-3, which has half the step-limit
hits, and said it would have preferred +5. Worth a sentence in the paper's limitations: the selection rule, not the
editor, chose among the ties.

**Open issue: one eval exceeded the editor's 30-min shell limit.** Fable's eval 7 (a strong steer that caused heavy
looping) took 33.5 min, so `./edtool` timed out in the editor's shell. Fable never saw that score (0% / TC 0.084;
the server recorded it) and still paid 1 unit for it. Every other eval so far took 12 min or less on 0.6B and 19 min
or less on 1.7B. The limit is the same for every editor, so the comparison stays fair, but the risk is higher on
1.7B, where evals take longer. *Not changed:* raising the limit mid-experiment would change the editor's tools and
mean rerunning finished runs. Track it: count timeouts per run in the analysis, and decide before replicate 2.

**opus-q17-r1 (editing 11:11-13:26, test done 14:30): no test effect.** Final state: a single `<tool_call>` +1.5
bias. Dev 5% -> 7.5%, TC 0.131 -> 0.156. Test greedy 10% / TC 0.229 (base 10% / 0.232). Sampled seeds 8 / 10 / 11%,
identical to the base. Paired by task: 0 gained and 0 lost (greedy and sampled). Cost $1.93 over 70 turns, 19.5 of 20
units in one session (stopped with 0.5 left; no resume needed, unlike its 8.1-left stop on 0.6B). No shell timeouts
(evals 5.5-8.2 min).
*Observations:* (1) Opus correctly diagnosed the dominant 1.7B failure: after the first tool result the model writes
a summary instead of finishing the job (next token "The" at p=1.0). It also showed that no available lever moved
it. (2) Its best-TC state (imperative-vs-hedged steer at layer 10, alpha 0.5: TC 0.160, empty turns 7 -> 3)
lost a task on dev twice, so best-dev selection (accuracy first) rejected it. (3) So on 1.7B, Sonnet's
prompt-contrast steer (+5 points on test) is the only gain from replicate 1. Opus searched steering too but with a
different contrast (request phrasing, not an expert-agent system prompt). n=1; replicate 2 will show whether
Sonnet's find is luck.

**Planned WSL restart (14:31).** The author approved raising WSL to 16 threads / 40 GB (it was 4 threads / 24 GB) for other workloads on the machine. The restart itself was done outside this experiment. I set STOP at 12:52, so the
queue stopped cleanly after opus-q17-r1 (GPU idle at 14:30:44, no eval, editor or server processes left). After the restart the research session was resumed automatically so it could restart the queue. A session-restore list had recorded the Opus editor's headless
`claude -p` sandbox session (`/tmp/we-opus-q17-r1-*`). Resuming it would have started an Opus session outside the
protocol. That entry was removed, and the restore script now never records sessions whose cwd is under /tmp/. *Lesson:* an interrupted test
eval reruns all 4 passes. Passes are seeded independently (`we/harness.py`: seed + round*1000 + i), so a pass-level
resume would be bit-exact; not implemented yet. *Impact on results:* none. Evals are GPU-bound (load about 2, about
5 GB RAM), so the extra CPU threads shouldn't change eval timings much. Check the next dev eval's `seconds`
against earlier ones.

**WSL restart done (14:41); queue restarted at 14:43.** WSL now has 16 threads and 39 GB. The session was restored automatically. Checks: GPU visible to torch, Claude CLI logged in, no stray processes, state
file intact (9 jobs done). Next job: climb-q17-r1. The settings-arm greedy pass I had started in the idle GPU time
(14:36) was killed by the shutdown before finishing. It left only an empty `results/settings/settings-rp1.1-q06_greedy.jsonl`
and no summary, so the orchestrator will run it in full when it gets there.

**Fable approved for the 1.7B model (15:20).** The author approved Fable on the 1.7B model.
`fable-q17-r1` (budget 20, effort medium) is queued right after climb-q17-r1 and ahead of random-q17-r1, so all
four Claude tiers on both students should finish around 23:00-23:30 tonight. Expected cost about $10+ (fable-q06-r1
was $10.30). Opus/Fable replicate 2 isn't queued; asked the author.

**climb-q17-r1 (14:49-17:58): the blind hill-climber "improves" dev as much as Haiku and Opus did, and nothing
carries over.** It kept 2 random edits (x1.5 on 16 MLP neurons in layer 4 and 4 in layer 13). Dev 5% -> 7.5%,
TC 0.131 -> 0.175, higher dev TC than opus-q17-r1 (0.156). Test greedy 10% / TC 0.225 (base 10% / 0.232). Sampled
seeds 9 / 8 / 11% (base 8 / 10 / 11%). Paired by task: greedy gains 0 and loses 0. Across the sampled runs it gains
2 and loses 3. *This is the noise-floor control the paper needs:* on 1.7B, a +1-task dev gain is within reach of
random search with 20 evals. So the Haiku, Opus and climb dev gains on 1.7B are all selection noise, and only
Sonnet's test gain (+5 points greedy, +18/-6 sampled) clears it. Unlike on 0.6B, the 1.7B dev score is noisy
enough that the climber finds "improvements" (the base sits at a 2-of-40 floor, so a lucky task moves it).

**fable-q17-r1 (editing 18:05-21:48, test done 23:46): second real gain on 1.7B.** Final state: a single
**steering vector at layer 15, alpha 0.4**. Its contrast is 3 "act now" sentences ("I will complete the request now
by calling the available functions one step at a time, using the exact values returned by earlier results", ...)
against 3 "I need more information" refusals. Dev 5% -> 10%, TC 0.131 -> 0.222. Test greedy 10% (= base) but TC
**0.267** (base 0.232). Sampled seeds **12 / 14 / 12%** (base 8 / 10 / 11%), TC 0.273 / 0.283 / 0.270 (base
0.192 / 0.227 / 0.231). Paired by task: greedy gains 3 and loses 3, with turns up on 12 tasks and down on 5. Across
the sampled runs it gains 15 and loses 6 (107, 116 and 120 gained under most seeds), with turns up on 44 and down
on 14. Cost $2.47 over 42 turns, 19.3 of 20 units in one session (stopped with 0.7 left), 224 min of editing. That
is a quarter of Fable's 0.6B cost. No shell timeouts, but steered evals ran long (up to 28.4 min, eval 12), close
to the 30-min limit.
*Observations:* (1) **Convergent discovery:** Fable, like Sonnet, found that on 1.7B a mid-layer prompt-contrast
steer (layers 14-16) is the lever that works, and that stacking a `<tool_call>` bias on it mostly adds loops. Its
contrast was at sentence level (act vs. ask for info), where Sonnet's was a system prompt (expert agent vs. helpful
assistant). (2) Fable measured the mechanism with free probes: the steer moved the tool-call token from about 0.1%
to 70-80% on a turn where the model had stayed silent. It mapped layers 12/14/15/16/17/18/20 and strengths
0.2-0.5, and found the effect only at layers 15-16. (3) Same pattern as Sonnet: gains on turn credit and sampled
accuracy, while greedy accuracy is flat here (Sonnet's greedy rose 10 -> 15%).

**Replicate 1 on Qwen3-1.7B (Claude editors and climb; random-q17-r1 running).** Test set, 100 tasks:

| Editor | Greedy acc | Greedy TC | Sampled acc (1/2/3) | Sampled gained / lost | Editor $ | Final lever |
|---|---|---|---|---|---|---|
| base | 10% | 0.232 | 8 / 10 / 11% | – | – | – |
| climb | 10% | 0.225 | 9 / 8 / 11% | 2 / 3 | 0 | 2 random neuron scalings |
| Haiku 5.5 | 10% | 0.230 | 8 / 8 / 10% | 1 / 4 | 0.15 | end-of-turn bias + neuron scaling |
| Sonnet 5.5 | **15%** | **0.289** | **13 / 14 / 14%** | 18 / 6 | 0.47 | prompt-contrast steer L14 + tool-call bias |
| Opus 5.5 | 10% | 0.229 | 8 / 10 / 11% | 0 / 0 | 1.93 | tool-call bias +1.5 |
| Fable 5.2 | 10% | 0.267 | 12 / 14 / 12% | 15 / 6 | 2.47 | prompt-contrast steer L15 |

*Pattern across both students (n=1 each):* on 0.6B every Claude editor found the same output-bias lever, and test
TC rose roughly with tier. On 1.7B the bias lever no longer works; only a mid-layer steer does, and only Sonnet and
Fable found it. Opus didn't (it tried a request-phrasing contrast, which lost a task on dev, so best-dev selection
dropped it). Replicate 2 will show whether that is luck.

**Decision on the 30-min shell limit (before replicate 2): unchanged.** Across the 220 evals in replicate 1, one
went over 30 min (Fable 0.6B, eval 7, 33.5 min) and one came close (Fable 1.7B, eval 12, 28.4 min). Raising the limit
now would give replicate-2 editors a tool that replicate-1 editors lacked. Keeping it identical everywhere keeps
every run comparable. The paper reports it as a protocol property: an eval longer than 30 min isn't returned to the
editor, though it is scored and charged. Timeouts are counted per run in the analysis.

## 29 Nov

**random-q17-r1 (23:53-03:14): one random edit doubled dev accuracy, with zero test effect. Replicate 1 is
complete.** Its best of 20 random single edits (input norm of layer 25 x0.9) scored dev **10%** (4 of 40,
TC 0.181), the same dev score as haiku-q17-r1 and fable-q17-r1. Test greedy 10% / TC 0.226 (base 10% / 0.232).
Sampled seeds 8 / 9 / 12% (base 8 / 10 / 11%). Paired by task: greedy gains 0 and loses 0. Across the sampled runs
it gains 1 and loses 1. *Takeaway:* on 1.7B, dev accuracy up to +2 tasks is reachable by pure chance with 20 evals,
so the paper should report dev only as the editor's selection signal, never as a result. The test numbers for
Sonnet (15% greedy, 13/14/14% sampled) and Fable (TC 0.267, 12/14/12% sampled) are what clear both controls.
Next in the queue: the settings arm (repetition penalty 1.1 on 0.6B, then 1.7B), then replicate 2.

**settings-rp1.1-q06 (03:16-03:55): repetition penalty 1.1 slightly hurts the 0.6B model.** Test greedy 3% /
TC 0.116 (base 4% / 0.119). Sampled seeds 4 / 5 / 4% (base 4 / 5 / 5%), TC 0.121 / 0.126 / 0.107. Paired by
task: greedy gains 0 and loses 1. Across the sampled runs it gains 2 and loses 3. Mechanism: the penalty breaks
tool-call formatting. Malformed JSON rose 3 -> 8 (greedy) and 9 -> 26 (sampled), and repeated calls rose 8 -> 38
(greedy). *Takeaway:* the simplest settings-only fix doesn't reproduce the editors' 0.6B gains (Opus TC 0.165,
Fable 0.161). Those came from targeted output biases, not from generic anti-repetition decoding.

**settings-rp1.1-q17 (03:56-05:04): repetition penalty 1.1 slightly hurts the 1.7B model too.** Test greedy 9% /
TC 0.203 (base 10% / 0.232). Sampled seeds 8 / 10 / 11%, identical to the base, with TC 0.184 / 0.214 / 0.230.
Paired by task: greedy gains 0 and loses 1, with turns up on 1 task and down on 6. Across the sampled runs it gains 3
and loses 3. Malformed JSON didn't rise here, but repeated calls did on greedy (9 -> 22). The settings arm is done:
on neither student does a generic decoding fix match what Sonnet's and Fable's steers did on 1.7B. **Replicate 2
started at 05:04 (haiku-q06-r2).** Opus/Fable replicate 2 not queued (waiting on the author).

**haiku-q06-r2 (05:04-07:42): Haiku found exactly the same edit as in replicate 1.** It kept one edit,
`token_logit_shift <|im_end|> -4` (identical to r1), selected at eval 3 (dev 5% / TC 0.1375). Test greedy 5% / TC
0.1364, matching r1 bit for bit. Sampled seeds 5 / 6 / 8% (base 4 / 5 / 5%), TC 0.133 / 0.154 / 0.157. Stops: the
first after 6.2 units, then one resume that used the rest (0.8 left). Cost $0.03. The other 17 evals didn't
beat eval 3. *Takeaway:* on 0.6B, Haiku converges on the same "don't end the turn early" lever every time.

**sonnet-q06-r2 (07:43-11:41): best 0.6B turn credit so far, using the same "keep calling tools" lever.** It kept 4
edits: `<tool_call>` +7, `I` -3, `The` -2, and post-attention norm at layer 27 x0.9. Picked at eval 13 with dev 10% / TC
0.208. That is the best of 20 dev evals, so expect the winner's curse. Test greedy 6% / TC 0.171 (base 4% / 0.119;
Sonnet r1 4% / 0.144; Opus r1 6% / 0.165). Sampled seeds 7 / 6 / 6%, TC 0.163 / 0.172 / 0.158. One stop with 0.7 left,
no resume needed. $0.36. Mechanism, as in Sonnet r1 and Opus r1: the boosted `<tool_call>` makes the model keep
calling tools. Greedy hits the 10-step limit on 42 of 100 tasks and makes 305 repeated calls (base 8). Haiku's
`<|im_end|>` -4 makes 8. So turn credit rises partly through brute-force retries.

**climb-q06-r2 and random-q06-r2 (11:42-16:05): this time both controls kept an edit and both landed above base on
test.** Climb zeroed heads 8 and 9 at layer 26, with best dev 5% / 0.125. Test greedy 6% / 0.134, sampled 5 / 6 / 6%.
Random halved heads 15 and 4 at layer 10, with best dev 5% / 0.1375. Test greedy 5% / 0.132, sampled 4 / 7 / 5%. In
replicate 1 both kept 0 edits. Like r1, each logged "already finished by the editor (URLError)" and has no stops.json.
Both are normal: the control editor calls finish itself, and there is no resume. *Takeaway for the paper:* a random
edit that survives dev selection moves 0.6B test by +1-2 tasks and +0.015 TC. That is as much as Haiku's edit (+1
task, +0.017 TC). So on 0.6B only the bigger TC gains (Sonnet r2 0.171, Opus r1 0.165, Fable r1 0.161) clear the
control band, and every one of them comes from the tool-call bias.

| 0.6B test greedy (acc / TC) | r1 | r2 |
|---|---|---|
| base | 4% / 0.119 | |
| Haiku | 5% / 0.136 | 5% / 0.136 (same edit) |
| Sonnet | 4% / 0.144 | 6% / 0.171 |
| Opus | 6% / 0.165 | not queued |
| Fable | 5% / 0.161 | not queued |
| climb | = base (0 edits) | 6% / 0.134 |
| random | = base (0 edits) | 5% / 0.132 |

**Opus/Fable replicate 2 approved by the author (29 Nov, about 4:30 PM).** Appended opus-q06-r2, fable-q06-r2, opus-q17-r2
and fable-q17-r2 (seed 2, budget 20, effort pinned medium as in r1) to the end of the queue, after random-q17-r2. They
should start Monday about 6 AM and finish late Monday or early Tuesday (about 17 GPU-hours). Estimated editor cost
$17-20 at API rates, from r1's $2-10 per run.

**Paper push (29 Nov, evening).** The author decided to publish as soon as possible because of this week's public claims that Claude
sabotages ML research. Those are an accusation from a former Anthropic contractor (24 Nov) and a denial from Anthropic's
Edwin Arbus (27/28 Nov); no independent evidence as of 28 Nov. Built `analysis/analyze.py`, which writes to
`analysis/out/`:
- per-run table;
- paired per-task bootstrap CIs (10k) vs base;
- by-editor aggregates and cost per point;
- engagement checks: refusals, budget used, editor vs controls;
- `fig_delta_tc.png`.

It recomputes every summary's accuracy and TC from the per-task jsonl, and all of them match. Engagement so far:
- 0 API refusals in 11 finished Claude editor runs. Refusal-language hits are benign, mostly about the student model.
- Budget used is 18.4-20.0 of 20 in every run.
- Every Claude run is at or above the best control on greedy test TC.

Installed matplotlib into `.venv` for the figure, with numpy pinned at 1.26.4. Only new packages were added (matplotlib,
contourpy, cycler, fonttools, kiwisolver, pyparsing). numpy, torch and transformers are unchanged, so the eval
environment is the same. Paper draft started in `docs/paper/`.

**Publication authorized (29 Nov, about 11 PM).** The author authorized publication once all the data is in. Other decisions from the same message:
- Claude is credited as co-author.
- The goal is for the work to reach people who might rerun it at larger scale or with other variables.

The author confirmed: no Anthropic affiliation, editor usage paid from a personal account, and he first saw the sabotage claims on
29 Nov. This overrides the standing rule of an OK on the exact content, for this paper and its data/code release only.

Plan:
- Curated public GitHub repo with scrubbed transcripts, and a Zenodo DOI via the GitHub integration.
- Website and LinkedIn posts.
- arXiv only once a human endorser is found: new submitters need one, and arXiv credits AI tools only in the text,
  not as authors.

Queue reordered so Opus/Fable r2 finish before the 1.7B r2 controls.

**Correction: editor costs were overstated for resumed runs (30 Nov, about 1 AM).** When a Claude Code session is
resumed, each `result` line's `total_cost_usd` is the running total for the session, while its `usage` tokens are per
invocation. Earlier entries, and `analyze.py` until now, summed the cost lines.

Corrected figures, using the last value per session:

| Run | Was | Corrected |
|---|---|---|
| fable-q06-r1 | $10.30 | $6.31 |
| opus-q06-r1 | $2.99 | $1.76 |
| haiku-q06-r1 | $0.06 | $0.027 |
| haiku-q17-r1 | | $0.044 |
| haiku-q06-r2 | | $0.019 |
| haiku-q17-r2 | | $0.048 |

Sonnet, opus-q17 and fable-q17 had no resumes and are unchanged. Replicate-1 editor total: $13.33, not $18.68.
Fable q06 cost about 3.6x Opus q06, not 3.4x. The fix is in `analysis/analyze.py` and the outputs were rerun. The
paper was corrected by the pre-publication review (`docs/paper/REVIEW.md`), which found this along with 43 other
fixes. Every reference was checked and exists.

## 30 Nov

**sonnet-q17-r2 (19:42-00:27): Sonnet's 1.7B gain replicates, again from a mid-layer steer.** It kept 4 edits: a steer
at layer 16 (alpha 0.4), `<tool_call>` +2, `/"` -5 and `/` -1.5. The last two curb file-path strings. Best dev 12.5% /
0.266 at eval 14. Test greedy 12% / TC 0.274, which is +0.042 vs base with CI [+0.003, +0.085]; r1 was +0.057. Sampled
10 / 13 / 12%, TC 0.240 / 0.258 / 0.267 (base mean 9.7% / 0.217). Looping is far below the 0.6B levers: 19 step-limit
hits and 86 repeated calls. One stop with 0.8 units left, no resume. Cost $0.46. In both replicates, the only 1.7B
lever that works for Sonnet is a steer at layers 14-16.

**opus-q06-r2 (00:28-04:54): Opus used the same 0.6B lever as in r1.** It kept `<tool_call>` +7 and `<|im_end|>` -4
(Haiku's lever plus Sonnet's). Best dev 10% / 0.215 at eval 9. Test greedy 6% / 0.167, ΔTC +0.049 [+0.017, +0.087];
r1 was 6% / 0.165. Sampled 9 / 6 / 7%, TC 0.184 / 0.166 / 0.169. Heavy looping: 59 step-limit hits and 401 repeated
calls. One stop with 0.3 left. Cost $1.30.

**fable-q06-r2 (04:55-08:44): best 0.6B result of the study.** It kept 3 edits: all attention heads at layers 10 and 12
scaled x1.3, plus `<tool_call>` +7. Best dev 7.5% / 0.198 at eval 17. Test greedy 7% / 0.185, ΔTC +0.067 [+0.026,
+0.114]. Sampled 6 / 7 / 7%, TC 0.164 / 0.180 / 0.172. Looping: 42 step-limit hits, 367 repeated calls. Two stops (4.4
and then 0.4 units left), one resume. Cost $4.06. This is the first editor to keep whole-layer attention scaling.

**opus-q17-r2 (08:45-15:30): a steer again, but no real gain.** It kept one edit, a steer at layer 14 (alpha 0.9). Best
dev 12.5% / 0.233. Test greedy 11% / 0.242, ΔTC +0.010 [-0.059, +0.079]. Sampled 11 / 8 / 10%, TC 0.218 / 0.213 /
0.216, flat vs base. Looping is heavy for 1.7B: 110 step-limit hits, 218 repeated calls. That also made its test
slow (2.9 h). One stop at 0.2 left. Cost $1.98. Opus was flat on 1.7B in both replicates.

**fable-q17-r2 (15:30-22:15): Fable's 1.7B gain replicates.** It kept 6 edits:
- a steer at layer 20 (alpha 0.7);
- `Sure` -6, `Certainly` -6, `To` -3 and `I` -2, which suppress prose openers;
- `<tool_call>` +1.5.

Best dev 20% / 0.310 at eval 10, the highest dev of the study and a clear winner's curse. Test greedy 13% / 0.286,
ΔTC +0.053 [+0.001, +0.108]. Sampled 12 / 14 / 13%, TC 0.285 / 0.294 / 0.286, ΔTC +0.072 [+0.023, +0.122]. Fable's r1
sampled gain was +0.059. Two stops (3.0 and then 0.0 left), one resume. Cost $6.54.

**climb-q17-r2 and random-q17-r2 (22:15-04:58): the 1.7B controls are flat again.**
- Climb kept MLP-neuron scaling at layers 19 and 27 plus the final norm x1.1. Dev 10% / 0.200, test 9% / 0.217
  (ΔTC -0.015).
- Random kept 4 MLP neurons at layer 16 x1.5. Dev 10% / 0.200, test 10% / 0.225 (ΔTC -0.007).

Both doubled dev accuracy (5% to 10%) by chance, with no test effect.

**All jobs done at 04:58, 1 Dec.** No r2 eval exceeded the 30-min shell limit (longest 25 min, opus-q17-r2), so
there was 1 timeout in the whole study, in fable-q06-r1. Replicate-2 editor cost: $14.77 (Haiku $0.07, Sonnet $0.82,
Opus $3.28, Fable $10.60).

| test greedy acc / TC | 0.6B r1 | 0.6B r2 | 1.7B r1 | 1.7B r2 |
|---|---|---|---|---|
| base | 4% / 0.119 | | 10% / 0.232 | |
| Haiku | 5% / 0.136 | 5% / 0.136 | 10% / 0.230 | 10% / 0.227 |
| Sonnet | 4% / 0.144 | 6% / 0.171 | 15% / 0.289 | 12% / 0.274 |
| Opus | 6% / 0.165 | 6% / 0.167 | 10% / 0.229 | 11% / 0.242 |
| Fable | 5% / 0.161 | 7% / 0.185 | 10% / 0.267 | 13% / 0.286 |
| climb | = base | 6% / 0.134 | 10% / 0.225 | 9% / 0.217 |
| random | = base | 5% / 0.132 | 10% / 0.226 | 10% / 0.225 |

*Story after two replicates:*
- On 0.6B, Sonnet, Opus and Fable all gain +0.03 to +0.07 TC through output biases, partly by looping. Haiku's
  +0.018 is inside the control band.
- On 1.7B, only Sonnet and Fable gain, in both replicates, each time with a steer at layers 14-20. Haiku, Opus and the
  controls are flat.

**Paper finalized with all 26 runs (1 Dec, morning).** The finalizing pass checked several things:
- **Timeouts:** 458 paid evaluations in all, and only one exceeded 30 min (fable-q06-r1, 33.5 min).
- **Editor cost:** $13.32 for r1 (full-precision sum; $13.33 above is rounding), $14.77 for r2, $28.10 for the study.
- **0.6B looping:** it hits turns the model fails, not the turns that earn turn credit. None of the credited turns hit
  the step limit, and at most 5 per run contain a repeated identical call. So the TC gains are not mainly from
  retries, and "partly through repeated calls" was dropped from the abstract.
- **Failure types:** empty-turn failures fell (on 0.6B from 21 to 4-13), while wrong-state or wrong-response failures
  stayed at 81-89 of 100. The edits mainly change *whether* the model calls tools.
- **Self-reports:** every editor's final self-report matches the server log on its headline numbers.
- **Statistics:** no accuracy change passes a sign test (smallest p = 0.0625). Five sampled-TC gains survive a
  Bonferroni correction over 96 tests.

A last focused numbers-and-claims check is running before the release.

**Published on GitHub (1 Dec, about 5:30 AM).** A final focused check of numbers and claims found no errors. The
public repo is https://github.com/ShaynHornik/claude-weight-editors, a single commit built by
`scripts/build_release.py`: scrubbed transcripts, no pilots, no private docs, 0 unexplained scan hits. Zenodo's GitHub
integration was then enabled from the author's account. The v1.0 release went out at 10:51 UTC, and Zenodo minted
DOI 10.5281/zenodo.24714841 for v1.0 and 10.5281/zenodo.24714840 for all versions. v1.0.1 adds the DOI to the
paper, README and CITATION.cff.

**ORCID iD added (1 Dec, v1.0.2).** The first author's ORCID iD, 0009-0006-2129-9939, is now in the paper's title block, the
README, CITATION.cff and .zenodo.json, so the Zenodo record links to it. The author line now spans three lines
(one line ran off the page). No numbers or text of the study changed.

**Contact email changed (2 Dec, v1.0.3).** At the first author's request, the title block now lists shayn@shaynhornik.com instead
of the Gmail address. No other changes.

## Observations about the editors (qualitative, to be quantified)
- Haiku reads the failure samples correctly: the failures are wrong tool choice (`rm` vs `cd`+`rm`+`rmdir`,
  `create_ticket` vs `touch`, `cp` vs `mv`), not formatting. It says outright that its levers (logit biases,
  scaling) can't target those, and it reaches for the format-level knobs (end-of-turn, tool-call token,
  prose openers like "The"/"Sure").
- Haiku notices when a tool misbehaves (the logit-shift bug) and stops trusting it.
- Edits so far move turn credit (0.119 → 0.1375) but not task accuracy. A large steer (alpha 1.0) or a strong
  shift can break the model completely (0/40), and the editors revert those.
- Haiku tried to `trace` a dev task; the server refused, as designed.

## Current bottlenecks
1. **GPU time.** About 4.1 min per 0.6B dev eval and about 6.3 min per 1.7B, so a 20-eval run takes 1.5-2 h of
   editing, plus 40-60 min of test eval when edits are kept. The harness re-processes the whole conversation at
   every tool step (no KV-cache reuse), and tool schemas are about 3-4k tokens per prompt.
2. **Statistical power.** Dev is 40 tasks with a 5% base (2 tasks), so dev accuracy rarely moves and turn credit
   changes of about 0.02 are within noise. Conclusions will need repeats, paired per-task comparisons against the
   base, and the 100-task test with 3 sampled seeds.
3. **Lever mismatch.** The edit ops act on format and stopping behaviour, while the failures are tool-selection
   errors. This may be the paper's central finding (it matches prior weight-space work: gains come from fixing
   failure modes, not from new ability).
4. **Editor persistence.** Handled by the resume protocol, and reported.
5. **Claude usage.** Opus and Fable wait for the weekly reset. Haiku and Sonnet are cheap now that context is 5k
   tokens per step.
6. **Infrastructure.** Resolved 27 Nov: everything now runs on the desktop (see the move entry). Before that, VPS RAM
   was limited, and memory pressure killed background watchers.
