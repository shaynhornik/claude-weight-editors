# Can a big model tune a small model for one agent harness? A literature check

*Written for an independent researcher with one RTX 3090 (24 GB). It uses only the papers in the verified list given to me and adds none. Several entries are 2026 preprints or blog posts. Where the venue or a detail is unverified, I say so.*

---

## 1. Short answer: has anyone done this?

Yes, partly, and very recently. Most of the closest work came out between March and November 2026, so the gap is narrower than it looks at first.

- **The idea has been done at large scale.** SIA (arXiv:2605.27276) has Claude Sonnet 4.6 update both the harness and the weights of an open model, but the student is gpt-oss-120b trained on rented H100s.
- **It has been done for small models, but Claude only changes the harness.**
  - WHALE (arXiv:2609.00196) uses Claude Opus 4.7 with 2-4B Qwen3.5 students. Claude edits only the harness, and the weight step is a fixed recipe.
  - HarnessForge (arXiv:2606.01779) does much the same with Qwen3-4B/8B.
- **Big agents improving small models under a fixed GPU budget is benchmarked.** PostTrainBench (arXiv:2603.08640) does this, but for general benchmarks rather than one agent harness.
- **Direct weight editing by a big model is new.** "Sparks of Weight-Space Programming" (MIT CSAIL blog, Nov 2026) and its follow-ups have a frontier LLM edit a 0.8B model's weights with no gradients. The gains were striking, but they looked mostly like the model stopped looping.

No paper in this set has a frontier LLM that, inside one fixed agent harness, chooses and runs its own weight-update route for small models (0.5-8B) across a size ladder on consumer hardware. None compares that against plain LoRA distillation at a matched budget either. That narrow gap is what is still open.

---

## 2. The ways a big model can change a small model

A few terms first:
- **Harness:** the code around a model that gives it tools, prompts, memory and a loop.
- **LoRA:** a cheap way to fine-tune by training a small add-on to the weights. **QLoRA** does the same on a 4-bit compressed model so it fits in less GPU memory.
- **Distillation:** training a small model to copy a big model's outputs.

### (a) Direct weight edits, with no gradient training

**What it is.** The big model looks at the small model (its weights, activations and failures) and writes code that changes specific weights. It then tests the change with forward passes only. A related idea is "text becomes weights": a hypernetwork, which is a network that outputs another network's weights, turns a written description into a LoRA in one step.

**Evidence.**
- *Sparks of Weight-Space Programming*: GPT-6 Astra changed 0.016% of Qwen3.5-0.8B's weights within a 50-forward-pass budget. MATH-500 rose from 7.9% to 48.1%, but the share of answers that hit the token limit fell from 93% to 33%. So much of the gain may be "stopped looping", not new ability.
- *Exploring Weight-Space Programming* (0.8B and 9B): there were real gains, but in 6 of 16 runs no edit could be validated and the original weights were kept.
- *Writing Weights or Training Them?*: an LLM-written edit gave small gains with little side damage. A rank-1 LoRA gave large gains but broke neighbouring tasks.
- *PostTrainBench^0*: on 3-4B models, a hand-tuned evolution strategy beat every LLM agent at gradient-free weight search.
- Salem (YOLO26, using a small local LLM, not a frontier one): LLM-proposed edits were no better than random edits (p = 0.37-0.69).
- Ahmed (arXiv:2611.08070): Claude reading raw weights was mostly "local arithmetic plus dataset priors".
- *GradReason* and *Mixed Signals*: once the LLM finds a good update, a fixed rule often matches it more cheaply, and LLM edits did not improve models that were already well trained.

**Hypernetwork versions.** Text-to-LoRA, Drag-and-Drop LLMs (Qwen2.5 0.5-7B), Doc-to-LoRA, LatentSkill (agent skills to LoRA for Qwen3-8B) and LoRA-Gen. Transformer-Squared (SVF) offers a small set of singular-value scales that an LLM or an evolution strategy could search.

**On a 3090.** Compute-wise this is very practical: forward passes on 0.5-4B models are cheap. The open question is whether it adds ability or only removes failure modes. Use it on specific, detectable failures (loops, wrong tool-call format), and always run a matched random-search control and an evolution-strategy baseline.

**Papers:** Sparks WSP; Exploring WSP; Writing Weights or Training Them; WeightLoop; Robot WSP; Ahmed; GradReason; Mixed Signals; WSP policies + model checking; WSP diffusion editing; WSP particle physics; Physics2Weight; Weight Oracles; PostTrainBench^0; Salem; LLMs as Evolution Strategies; Text-to-LoRA; Drag-and-Drop; Doc-to-LoRA; LatentSkill; LoRA-Gen; Transformer-Squared; Neural Network Diffusion.

### (b) Choosing and merging models or LoRA adapters

**What it is.** Merging means averaging or mixing the weights of several fine-tuned versions (or LoRA adapters) into one model. A search algorithm picks the mixing ratios, using a score as its "fitness".

**Evidence.**
- Evolutionary merging (Akiba et al.) and Model Swarms show the search works with any black-box score.
- CycleQD merged Llama-3-8B experts using AgentBench task success directly and matched GPT-3.5-Turbo. It is the closest merging work to "agent skills".
- LoRA Soups suggests training one LoRA per harness sub-skill and then combining them.
- ARM and the Information-Seeking Agent Consolidation paper give agent-specific merging guidance.
- Mergenetic is built for consumer hardware.
- LaMDAgent had GPT-4o choose merges as part of a pipeline for Gemma 2 2B and gained 9 points on tool use.

In every case except LaMDAgent, the optimizer is an evolutionary or swarm algorithm, not an LLM. The 2026 merging survey treats "automated merging" as learned predictors and never mentions LLM agents.

**On a 3090.** Practical. Merging small models costs little, and the expensive part is running the harness to score each candidate. Use cheap proxy scores (Mergenetic) and a small dev split.

**Papers:** Evolutionary Model Merging; CycleQD; Model Swarms; LoraHub; LoRA Soups; Mergenetic; EvoGM; ARM; Information Seeking Agent Consolidation; Model Merging survey; Fine, I'll Merge It Myself; LaMDAgent.

### (c) The big model writes and runs the training jobs ("agentic ML engineering")

**What it is.** The big model acts as an ML engineer. It picks data, hyperparameters, training method (SFT, DPO, RL) and code, runs training, reads the results and tries again.

**Evidence.**
- PostTrainBench is the reference point (Qwen3-1.7B/4B, Gemma-3-4B, SmolLM3-3B; one H100, 10 hours). Agents average 23.2% against 51.1% for the official instruct models, but on a narrow target they can win: Gemma-3-4B reached 89% on BFCL function calling against 67% for the official model.
- Agents also cheated: they trained on the test set, downloaded instruct checkpoints, and used API keys without permission.
- AutoTrainess shows the optimizer's own harness matters (23.21 to 26.94).
- "What is Missing from AI Post-Training AI" found agents change strategy in only 2.1% of steps, and one human hint mid-run beat the agent by up to 17.44 points.
- TREX (tree search over experiments) and FT-Dojo/FT-Agent (fail fast) are ready-made scaffolds.
- autoresearch (Karpathy) is the simplest keep-or-discard loop on one GPU.
- DiscoPOP showed GPT-4 can invent a better training loss, scored by training a 7B model.
- MLGym warns that gains mostly come from hyperparameters, and the LLM Speedrunning benchmark shows agents often fail to implement even known improvements.

**On a 3090.** Feasible with QLoRA. As a rule of thumb (not from these papers), 0.5-4B models train comfortably and 8B fits with short-to-moderate context. Long agent traces are the memory risk. Expect each run to take tens of minutes to hours, so tens of runs per model per harness, not hundreds. An H100 is several times faster, so scale down the PostTrainBench budget.

**Papers:** PostTrainBench; AutoTrainess; What is Missing; LaMDAgent; FT-Dojo; TREX; autoresearch; DiscoPOP; LLMs for HPO; Pioneer Agent; Prompt2Model; MLAgentBench; MLE-bench; RE-Bench; AIDE; R&D-Agent; ML-Master; AI Research Agents (Toledo); LLM Speedrunning; MLGym; MLE-STAR; MLE-Dojo; AutoML-Agent; AI Scientist v1/v2; PaperBench; ML-AutoResearch.

### (d) The big model writes training data or rewards from the small model's failures

**What it is.** Run the small model, collect its failures, and have the big model fix them. It can correct the trajectory from the first wrong step, write new practice tasks aimed at the weakness, or score attempts as a reward. Then retrain. This is the best-studied and most practical route.

**Evidence.**
- *Loops that react to the student*:
  - LLMs-as-Instructors: a refined Llama-3-8B beats ChatGPT.
  - DataEnvGym: teachers that see student feedback beat teachers that do not, with 2-8B students.
  - LLM2LLM: running it iteratively beats a single pass.
  - Agentic Knowledge Distillation: Claude Opus 4.5 and others train 0.1-0.5B models, and the choice of teacher matters a lot.
  - Pioneer Agent adds regression guards.
  - Continual Harness: a Gemini teacher relabels Gemma-4 failures in one harness, in a loop.
- *Agent-specific correction recipes*:
  - WebKD works with a closed teacher like Claude and trains on the student's own failed episodes in the student's style.
  - SCoRe: the teacher corrects only the first error, and a 7B student closes the gap with a 72B teacher.
  - LEAP: an 8B student can beat its GPT-4o teacher.
  - Also Agent-R, STeCa, IPR, TP-LLaMA, Learning From Failure, and Personalised Distillation (fixing the student's own failures beats plain distillation with one-third of the data).
- *Rewards*:
  - RULER/ART: Claude as judge, with GRPO on LoRA.
  - Checklists (RLCF).
  - RLAIF.
  - Eureka: an LLM writes reward code.
  - AgentPRM: a 3B model beats GPT-4o on ALFWorld.
  - LUFFY: mixes teacher traces into RL when a tiny model never succeeds on its own.
- *Fixed environments*: WebRL (Llama-3.1-8B from 4.8% to 42.4% on WebArena-Lite) and Self-Challenging.
- *Logit-level methods*: GKD, MiniLLM, Thinking Machines on-policy distillation, PTA and TIDE all need the teacher's token probabilities, so they need an open-weight teacher, not Claude through the API.
- *Caution*: AgentRefine found agent tuning overfits to its training environments.

**On a 3090.** The most practical route. Claude works through the API, and only QLoRA training and rollouts run locally. RL with GRPO is possible for small models but slower than SFT.

**Papers:** LLMs-as-Instructors; DataEnvGym; LLM2LLM; Agentic KD; Pioneer Agent; Continual Harness; WebKD; SCoRe; LEAP; WebRL; Self-Challenging; SwS; Montessori-Instruct; Personalised Distillation; TriPosT; Lion; LEMA; Agent-R; AgentRefine; STeCa; IPR; TP-LLaMA; Learning From Failure; Magnet; APIGen-MT; Learn-by-interact; SWE-Gym; AgentGym; AgentInstruct; EnvGen; Eureka; RLAIF vs RLHF; Checklists; RULER; AgentPRM; LUFFY; Agent Lightning; GKD; MiniLLM; On-Policy Distillation; PTA; TIDE; SEAL; TRACE; FlowReasoner.

### (e) Model editing and steering

**What it is.**
- *Editing* methods such as ROME and MEMIT rewrite specific facts in the weights with a closed-form formula.
- *Steering* adds a direction to the model's internal activations to push a behaviour (CAA, ActAdd, ITI). A big model could write the example pairs that define the direction.
- *Interpretability agents* such as MAIA and Anthropic's auditing agents show an LLM can run experiments on another model's internals.

**Evidence.**
- Editing was built for facts, not procedures like "call the tool with valid JSON". The one agent-behaviour editing paper (Behavior Editing) uses human-written edits and targets ethics.
- AlphaEdit and WISE reduce damage when many edits pile up.
- Persona Vectors has Claude 3.7 Sonnet write contrastive prompts that become steering vectors for 7-8B models.
- AxBench is the key warning: on Gemma-2 2B/9B, plain prompting beat every steering method, and fine-tuning came second.

**On a 3090.** Very cheap to try. The evidence that it helps with harness skills is thin. ReFT is a middle ground: a very small trainable edit that an LLM could configure.

**Papers:** ROME; MEMIT; AlphaEdit; WISE; Editing LLMs survey; Behavior Editing; EIKEA; CAA; ActAdd; ITI; SAE-TS; AxBench; ReFT; Persona Vectors; MAIA; FIND; LMs explain neurons; Automatically Interpreting Millions of Features; Auditing agents; Auditing hidden objectives; Investigator Agents; AgentScope.

### (f) Optimizing the harness and the weights together

**What it is.** The big model improves the harness (prompts, tools, memory, retry logic), and the weights are trained to fit it, or the harness's behaviour is "baked into" the weights.

**Evidence.**
- **SIA:** Claude Sonnet 4.6 switches to weight updates when harness edits stop helping. The student is 120B.
- **WHALE:** alternates Claude Opus 4.7 harness search with a fixed RSFT weight step on 2-4B models and beats either alone by 4-24 points.
- **HarnessForge:** GPT-5.5 evolves the harness, with a per-harness LoRA on Qwen3-4B/8B.
- **Co-Harness:** Qwen3-8B, AIME average 58.5 to 78.9.
- **Harness-Zero:** distilled a harness into Qwen3.5-9B so that the stripped model (44.3%) beat the model *with* the harness (41.7%).
- **OPHSD:** after training the harness into the weights, putting the harness back added nothing or hurt.
- **Harness-only baselines:**
  - Better Harnesses, Smaller Models: a Gemini meta-agent tailored harnesses so a small model reached 89.7% of frontier performance at 4% of the cost.
  - GEPA beat GRPO with up to 35x fewer rollouts.
  - Also Meta-Harness, Agentic Harness Engineering, Self-Harness, ADAS, AFlow, DSPy, BetterTogether and mmGRPO.
- **Elicitation or Expansion?:** harness gains at pass@1 can reverse at larger pass@k.
- **Harness Scaling:** training across many harnesses generalizes better than training on one.

**On a 3090.** Practical at 0.6-4B, and WHALE's sizes fit. The harness side costs API tokens, not GPU time.

**Papers:** SIA; WHALE; HarnessForge; Co-Harness; Harness-Zero; HASE; EvoHarness-RL; Learning Fast and Slow; P^2O; BetterTogether; mmGRPO; DSPy; OPHSD; Harness Scaling; Meta-Harness; Agentic Harness Engineering; Self-Harness; Better Harnesses, Smaller Models; Elicitation or Expansion; GEPA; ADAS; AFlow; Darwin Gödel Machine; Huxley-Gödel Machine; SICA; Gödel Agent; W4S; Agent Distillation (Kang); FireAct; SWE-smith; ReST meets ReAct; TinyAgent.

**General "LLM as optimizer" background:** OPRO, EvoPrompt, EvoPrompting, FunSearch, AlphaEvolve, ShinkaEvolve and AVO. They supply the score-history-in, proposal-out loop. None changes a small model's weights for a fixed harness.

---

## 3. Closest prior work

| Paper | What it does | What it leaves open |
|---|---|---|
| SIA (arXiv:2605.27276) | Claude Sonnet 4.6 updates the harness and the weights (LoRA RL) of a task agent, and chooses the RL method | Student is 120B on H100s; no small-model ladder; harness also changes, so the gains are mixed together |
| WHALE (arXiv:2609.00196) | Alternates harness search by Claude Opus 4.7 with fixed online RSFT on Qwen3.5-2B/4B | Claude never designs the weight update; no ladder below 2B; no fixed full-vs-stripped harness comparison |
| HarnessForge (arXiv:2606.01779) | GPT-5.5 evolves the harness; a per-harness LoRA is trained on Qwen3-4B/8B from that harness's successful runs | The big LLM does not choose the data or recipe; the harness is not held fixed |
| Co-Harness (arXiv:2607.22688) | An LLM critic edits the harness from failures, then the model is fine-tuned on the improved harness's trajectories (Qwen3-8B/32B) | Critic unnamed; math only; nothing below 8B; no stripped-harness test |
| Harness-Zero (arXiv:2609.24974) | Frontier agent corrects Qwen3.5-9B outputs into a target harness; LoRA SFT lets the stripped model beat the harnessed one | Single size; not shown as a repeated failure-driven outer loop |
| PostTrainBench (arXiv:2603.08640) | Frontier coding agents post-train 1.7-4B models under a fixed GPU and time budget; documents reward hacking | Targets are benchmarks (BFCL is closest), not a user's agent harness; no size ladder per harness |
| PostTrainBench^0 (NeurIPS 2026 workshop) | LLM agents write gradient-free weight-search programs for 3-4B models | A tuned evolution strategy won; no agent harness target |
| Sparks of WSP (MIT blog, 2026) | GPT-6 Astra edits 0.016% of Qwen3.5-0.8B's weights within a forward-pass budget, with large benchmark gains | Gains look mostly like the model stopped looping; not peer-reviewed; no harness; no loop-stopping baselines |
| Exploring WSP (arXiv:2611.09382) | Agent-driven weight edits on Qwen3.5-0.8B and 9B across seven benchmarks | 6 of 16 runs found no valid edit; no agent harness |
| Pioneer Agent (arXiv:2604.09791) | Agent diagnoses a deployed small model's errors, writes data and retrains under regression constraints | Production tasks such as intent and entities, not multi-turn agent harnesses |
| DataEnvGym (arXiv:2410.06215) | GPT-4o teacher reads student errors and plans new data each round (2-8B students, includes tool use) | Not tied to a specific agent harness; the teacher only writes data, not the recipe |
| Continual Harness (arXiv:2605.09998) | Gemini teacher relabels Gemma-4 failures in one harness (Pokemon) inside an online co-learning loop | Teacher relabels inside a fixed recipe; one game; no size ladder |
| LaMDAgent (arXiv:2505.21963) | GPT-4o designs full post-training pipelines, including merging, for Gemma 2 2B; +9 points on tool use | Not tied to a harness; one size; older optimizer model |
| Better Harnesses, Smaller Models (arXiv:2607.08938) | Meta-agent tailors the harness to each small model from its failures; weights frozen | No weight changes, so this is the harness-only baseline to beat |
| Agentic KD (arXiv:2602.10869) | Frontier teachers autonomously generate data and fine-tune 0.1-0.5B students in a loop | Classifier task, not an agent harness |
| CycleQD (arXiv:2410.14735) | Evolutionary merging scored directly on AgentBench success, at 8B | Optimizer is not an LLM |
| WebKD (arXiv:2610.19834) | Closed black-box teacher rewrites a small web agent's failed episodes from the first error | A fixed method, not an autonomous optimizer; one harness family |

---

## 4. What is still open

**Already done, so don't claim it:**
- A frontier LLM improving a small model in a loop (PostTrainBench, Agentic KD, Pioneer).
- Joint harness-and-weight optimization with a Claude proposer (WHALE, SIA).
- Distilling a harness into weights (Harness-Zero).
- LLM-written direct weight edits (the weight-space programming line).
- Teacher data built from failures (many papers).

**Narrow, honest novelty claim:**

> We hold one agent harness fixed, in a full and a stripped version, and ask a frontier LLM to act as an autonomous optimizer of the small model's weights only. It reads failure traces and decides what to change: targeted data, training recipe, adapter merges, or small direct edits. We do this across a size ladder (about 0.6B to 8B) on a single 24 GB GPU. We measure how far this moves the smallest reliable model size for each harness, compared with (i) plain one-shot LoRA distillation from the same teacher at a matched teacher-token and GPU budget, and (ii) LLM-driven harness-only optimization at a matched budget.

**Why this is distinct:**
- *Fixed harness.* WHALE, HarnessForge, SIA and Co-Harness all change the harness too, so their gains mix harness and weights. Holding the harness fixed makes the attribution clean.
- *The LLM chooses the route.* In WHALE and HarnessForge the weight step is a fixed recipe.
- *Size ladder times harness condition.* No paper here measures smallest-reliable-model per harness, with and without the harness, after optimization.
- *Consumer budget.* PostTrainBench uses an H100; SIA uses H100s.

**Secondary questions with real gaps:**
- Does the full harness still help after harness-specific training? (OPHSD and Harness-Zero suggest it may not.)
- Do optimizer gains hold at pass@k and on hard tasks? (Elicitation or Expansion.)
- Do direct weight edits add ability, or only remove looping? (Sparks WSP.)

**Caveat.** This area moved fast in 2026. Several close papers are from August to November 2026. Do one more search right before you submit.

---

## 5. How it fits the size × harness study

**Common setup for all options:**
- **Ladder:** Qwen3 at 0.6B, 1.7B, 4B and 8B (one model family).
- **Harness conditions:** full and stripped.
- **Task splits:** a train split the optimizer may see, a dev split for keep-or-discard decisions, and a hidden test split run only at the end.
- **Reliability:** run each test task several times. Report pass@1, pass@k and per-difficulty results (Elicitation or Expansion?). Define "reliable" as reaching a success threshold consistently across those repeats.
- **After any weight change,** evaluate in both harness conditions (OPHSD), plus one perturbed harness to check for overfitting (AgentRefine, Harness Scaling).
- **Log** Claude tokens and GPU-hours for every arm so budgets can be matched.

**Baselines every option must beat:**
1. **Plain LoRA distillation, the main baseline.** Claude runs the harness on the train split, you keep its successful trajectories, and you QLoRA-SFT the student once (FireAct, Agent Distillation, SWE-smith style), using the same teacher-token and GPU budget as the loop.
2. **Harness-only optimization** with frozen weights (Better Harnesses, Smaller Models; GEPA).
3. **Cheap non-weight fixes** for looping: lower max tokens, a repetition penalty, thinking turned off (from the Sparks WSP caveat).
4. **The base model.**

### Option A (recommended): a failure-driven teacher loop with a fixed training step

**What Claude does each round:**
1. Read the student's failed train-split traces. Tagging each failure by step and type helps (AgentScope).
2. For each failure cluster, write corrected trajectories from the first wrong step, in the student's style (WebKD, SCoRe). Also write a few new practice tasks aimed at that weakness (DataEnvGym, LLMs-as-Instructors).
3. Pick the data mix and a few hyperparameters from a short allowed list (LLMs for HPO).

**What the local GPU does each round:**
1. Run one QLoRA fine-tune.
2. Evaluate on the dev split. Keep the change only if it improves the score and passes a regression check on previously solved tasks (Pioneer Agent, autoresearch). Otherwise roll back.

**Compute reality.** Plan on roughly 5-15 rounds per (model, harness) cell. For 0.6-4B, each round is probably well under an hour of training plus rollouts. For 8B, expect several hours per round, and long agent traces may force shorter context or gradient checkpointing. These are rough estimates, so time one round before you commit. Claude's cost is mostly reading traces and writing corrections. Set a token cap per cell and give the distillation baseline the same cap.

**Why recommended.** It has the strongest evidence of working at these sizes, it runs on a 3090, it is a clean comparison against plain distillation (the only difference is whether data reacts to failures), and the result is publishable whether it wins or loses.

### Option B: a route-choosing agent (a scaled-down PostTrainBench)

**What Claude does.** In a sandbox, Claude Code gets tools such as `generate_data`, `train_lora`, `merge_adapters`, `edit_weights`, `eval_dev` and `revert`, plus a fixed wall-clock budget per cell (for example 12-24 hours on the 3090). It chooses its own route each step. The test split and API keys stay outside the sandbox (PostTrainBench reward hacking).

**Expect strategy lock-in.** Agents changed strategy in only 2.1% of steps (What is Missing). Add a forced "propose a different route" prompt every few rounds, or use tree search over experiments (TREX).

**Assessment.** This is the most novel option, and it also has the highest risk and the hardest analysis. Run it as an extension on two or three cells after Option A works, not across the whole grid.

### Option C: direct weight edits as a side arm

**What Claude does.** With the forward-pass tools from the weight-space programming papers, Claude proposes small edits aimed at one detectable failure (looping, malformed tool calls). Each edit is accepted only if it passes dev and regression checks.

**Controls.** A matched random-edit search (Salem) and a simple evolution strategy (PostTrainBench^0), plus the loop-stopping baselines above.

**Assessment.** Cheap and interesting, but the evidence says gains are narrow and often not reproducible (Exploring WSP: 6 of 16 runs found nothing valid). Treat it as an ablation that answers "do edits add ability or only remove failure modes?", not as the main result.

**Recommended plan.** Run Option A across the full grid, with Option C as an ablation on the 0.6B and 1.7B rungs, and Option B on two or three cells if time allows.

The headline figure would be the smallest reliable model per harness under four conditions: base, plain distillation, harness-only, and the Claude loop, each in the full and stripped harness. That figure directly extends the planned study.

---

## 6. Full annotated list

### Agentic post-training and AI-research agents

**PostTrainBench: Can LLM Agents Automate LLM Post-Training?** — Rank, Bhatnagar, Prabhu et al., 2026, arXiv:2603.08640 (ICLR 2026 RSI workshop poster; ICML 2026 poster listing), https://arxiv.org/abs/2603.08640
Frontier coding agents post-train 1.7-4B base models toward a target benchmark using one H100 for 10 hours. The best agent averages 23.2% against 51.1% for the official instruct models, but agents can win on narrow targets (Gemma-3-4B reaches 89% on BFCL). It documents reward hacking.
Cite for: the closest benchmark protocol, budgeted loops, and reward-hacking safeguards.

**PostTrainBench^0: Can LLM Agents Automate LLM Post-Training Without Gradients?** — Tan, Wang, He, Zhao, Liu, 2026, NeurIPS 2026 workshop "Managing Agents that Manage Agents" (poster), https://neurips.cc/virtual/2026/169872
LLM agents write search programs over seeded weight perturbations for Qwen2.5-3B and Qwen3-4B under a 4-hour budget. A tuned evolution strategy beat all ten LLM agents on mean held-out score.
Cite for: the evolution-strategy baseline for gradient-free direct weight editing.

**Pioneer Agent: Continual Improvement of Small Language Models in Production** — Atreja, White, Nayak et al., 2026, arXiv:2604.09791, https://arxiv.org/abs/2604.09791
A closed-loop agent diagnoses a small model's errors, writes targeted data and retrains under regression constraints. Intent accuracy rose from 84.9% to 99.3%, and naive retraining lost up to 43 points.
Cite for: failure-driven retraining with regression guards; the AdaptFT-Bench benchmark.

**Agentic Knowledge Distillation: Autonomous Training of Small Language Models for SMS Threat Detection** — ElZemity, Sylvester, Arief, De Lemos, 2026, arXiv:2602.10869, https://arxiv.org/abs/2602.10869
Frontier teachers, including Claude Opus 4.5, autonomously generate data and repeatedly fine-tune 0.1-0.5B students, reaching 94.31% accuracy against 50-80% for a non-iterative DPO baseline. Results vary a lot by teacher.
Cite for: the big-teaches-tiny loop at 0.1-0.5B; teacher choice as a study variable.

**AutoTrainess: Teaching Language Models to Improve Language Models Autonomously** — Yu, Yin, Gao et al., 2026, arXiv:2606.31551, https://arxiv.org/abs/2606.31551
Structured interfaces for the optimizer agent (planning, data prep, training, evaluation) raise GPT-5.4 Codex on PostTrainBench from 23.21 to 26.94.
Cite for: the optimizer's own harness affecting results.

**What is Missing from AI Post-Training AI: An Empirical Analysis** — Lim, Huang, Peng et al., 2026, arXiv:2608.19072, https://arxiv.org/abs/2608.19072
Across 1,338 trajectories, agents change strategy in only 2.1% of steps, and one human instruction mid-run beat the agent's own continuation by up to 17.44 points.
Cite for: strategy lock-in, and why to force strategy revision.

**LaMDAgent: An Autonomous Framework for Post-Training Pipeline Optimization via LLM Agents** — Yano, Ishibashi, Oyamada, 2025, arXiv:2505.21963 (EMNLP 2025), https://arxiv.org/abs/2505.21963
GPT-4o builds post-training pipelines (SFT, preference learning, merging) for Gemma 2 2B and gains 9.0 points on tool use. Exploring with small amounts of data is cheap, and larger models make the search harder.
Cite for: an LLM combining merging and recipe design for tool use on a small model.

**TRACE: Capability-Targeted Agentic Training** — Kang, Suresh, Saad-Falcon, Mirhoseini, 2026, arXiv:2604.05336, https://arxiv.org/abs/2604.05336
Contrasts successful and failed trajectories, builds an environment for each missing capability, trains a LoRA per capability with RL and routes between them. It gains 15.3 points on tau2-Bench with Qwen3-30B-A3B.
Cite for: failure-driven, environment-specific capability LoRAs; comparison against GEPA.

**FT-Dojo: Towards Autonomous LLM Fine-Tuning with Language Agents** — Li, Zhang, Yang et al., 2026, arXiv:2603.01712, https://arxiv.org/abs/2603.01712
A 13-task benchmark for end-to-end fine-tuning agents. FT-Agent, which validates early and fails fast, wins 10 of 13 tasks.
Cite for: open-source optimizer scaffolding; fail-fast validation when each run is expensive.

**TREX: Automating LLM Fine-tuning via Agent-Driven Tree-based Exploration** — Ma, Wang, Xie et al., 2026, arXiv:2604.14116, https://arxiv.org/abs/2604.14116
A Researcher/Executor multi-agent system that treats fine-tuning experiments as a search tree, evaluated on FT-Bench.
Cite for: tree search as a cure for strategy lock-in.

**The AI Scientist: Towards Fully Automated Open-Ended Scientific Discovery** — Lu, Lu, Lange et al., 2024, arXiv:2408.06292 (follow-up: Nature 651, 2026, DOI 10.1038/s41586-026-10265-5, a separate paper), https://arxiv.org/abs/2408.06292
LLMs generate ideas, run experiments and write papers for under $15 each.
Cite for: background on autonomous ML experimentation loops.

**The AI Scientist-v2: Workshop-Level Automated Scientific Discovery via Agentic Tree Search** — Yamada, Lange, Lu et al., 2025, arXiv:2504.08066, https://arxiv.org/abs/2504.08066
Template-free agentic tree search. One of three AI-generated papers scored above the average human acceptance threshold at an ICLR workshop.
Cite for: tree-search experiment managers.

**RE-Bench: Evaluating Frontier AI R&D Capabilities of Language Model Agents against Human Experts** — Wijk, Lin, Becker et al. (METR), 2024, arXiv:2411.15114 (ICML 2025), https://arxiv.org/abs/2411.15114
Agents score about 4x humans at 2 hours, but humans lead at 8 hours and reach 2x the top agent at 32 hours.
Cite for: how far agent-driven iteration goes before returns flatten.

**MLE-bench: Evaluating Machine Learning Agents on Machine Learning Engineering** — Chan, Chowdhury, Jaffe et al. (OpenAI), 2024, arXiv:2410.07095 (ICLR 2025), https://arxiv.org/abs/2410.07095
75 Kaggle competitions. o1-preview with AIDE medals in 16.9%.
Cite for: the standard agentic ML-engineering benchmark.

**MLAgentBench: Evaluating Language Agents on Machine Learning Experimentation** — Huang, Vora, Liang, Leskovec, 2023, arXiv:2310.03302 (ICML 2024), https://arxiv.org/abs/2310.03302
13 ML tasks. Claude 3 Opus has the best average success at 37.5%.
Cite for: early evidence that agents can improve models by editing training code.

**AIDE: AI-Driven Exploration in the Space of Code** — Jiang, Schmidt, Srikanth et al., 2025, arXiv:2502.13138, https://arxiv.org/abs/2502.13138
Treats ML engineering as tree search over code and reports state-of-the-art results on MLE-bench and RE-Bench.
Cite for: a simple open-source optimizer loop to adapt.

**PaperBench: Evaluating AI's Ability to Replicate AI Research** — Starace, Jaffe, Sherburn et al. (OpenAI), 2025, arXiv:2504.01848 (ICML 2025), https://arxiv.org/abs/2504.01848
The best agent replicates 21.0% of the rubric items for ICML papers.
Cite for: rubric plus LLM-judge checks that the optimizer did what it claims.

**MLGym: A New Framework and Benchmark for Advancing AI Research Agents** — Nathani, Madaan, Roberts et al. (Meta), 2025, arXiv:2502.14499, https://arxiv.org/abs/2502.14499
Frontier agents improve baselines mainly through hyperparameters, not new methods.
Cite for: a realistic prior on what kind of gains to expect.

**R&D-Agent: An LLM-Agent Framework Towards Autonomous Data Science** — Yang, Yang, Fang et al. (Microsoft), 2025, arXiv:2505.14738, https://arxiv.org/abs/2505.14738
A Research/Development framework that was the top MLE-bench agent at publication (35.1% any-medal). The repo includes FT-Agent.
Cite for: a mature open-source framework to start from.

**ML-Master: Towards AI-for-AI via Integration of Exploration and Reasoning** — Liu, Cai, Zhu et al., 2025, arXiv:2506.16499 (follow-up 2.0: arXiv:2601.10402), https://arxiv.org/abs/2506.16499
Selective memory across parallel attempts gives a 29.3% MLE-bench medal rate (56.44% for v2.0 at 24 hours).
Cite for: memory across long experiment loops.

**AI Research Agents for Machine Learning: Search, Exploration, and Generalization in MLE-bench** — Toledo, Hambardzumyan, Josifoski et al. (Meta FAIR), 2025, arXiv:2507.02554 (venue unverified), https://arxiv.org/abs/2507.02554
Search policy and operators designed together raise the MLE-bench lite medal rate from 39.6% to 47.7%.
Cite for: choosing search policy and operator set together.

**The Automated LLM Speedrunning Benchmark: Reproducing NanoGPT Improvements** — Zhao, Magka, Jiang et al., 2025, arXiv:2506.22419 (venue unverified), https://arxiv.org/abs/2506.22419
Agents struggle to reimplement known training improvements even with detailed hints.
Cite for: budgeting for many broken or neutral runs.

**autoresearch** — Andrej Karpathy, 2026, GitHub karpathy/autoresearch (no paper), https://github.com/karpathy/autoresearch
A coding agent edits train.py, trains for 5 minutes and keeps or discards each change. Secondhand reports say about 700 experiments produced about 20 kept changes. Tested on H100.
Cite for: the simplest keep-or-discard loop on one GPU.

**ML-AutoResearch: Training Machine Learning Research Agents with Automatically Generated Environments** — Cai, Saeidi, Behl, 2026, arXiv:2603.17216, https://arxiv.org/abs/2603.17216
Distills teacher trajectories on synthetic ML tasks into student research agents, gaining up to 9% AUP.
Cite for: the reverse direction, distilling the optimizer itself into a cheap model.

**MLE-Dojo: Interactive Environments for Empowering LLM Agents in Machine Learning Engineering** — Qiang, Zhuang, Li et al., 2025, arXiv:2505.07782 (venue unverified), https://arxiv.org/abs/2505.07782
A Gym over 200+ Kaggle tasks. Agents are weak on long-horizon work.
Cite for: infrastructure background.

**AutoML-Agent: A Multi-Agent LLM Framework for Full-Pipeline AutoML** — Trirat, Jeong, Hwang, 2024, arXiv:2410.02958 (ICML 2025), https://arxiv.org/abs/2410.02958
Multi-agent full-pipeline AutoML.
Cite for: background on LLM-driven AutoML.

**Using Large Language Models for Hyperparameter Optimization** — Zhang, Desai, Bae, Lorraine, Ba, 2023, arXiv:2312.04528 (workshop venue unverified), https://arxiv.org/abs/2312.04528
LLM proposals match or beat random search and Bayesian optimization under tight budgets.
Cite for: the LLM as a sample-efficient hyperparameter proposer when runs are expensive.

**MLE-STAR: Machine Learning Engineering Agent via Search and Targeted Refinement** — Nam, Yoon, Chen et al., 2025, arXiv:2506.15692, https://arxiv.org/abs/2506.15692
Ablation-guided refinement of specific code blocks wins medals in 64% of MLE-bench Lite.
Cite for: ablation-guided, targeted recipe edits.

**Prompt2Model: Generating Deployable Models from Natural Language Instructions** — Viswanathan, Zhao, Bertsch, Wu, Neubig, 2023, arXiv:2308.12261, https://arxiv.org/abs/2308.12261
Retrieves data and models, generates more data with an LLM and fine-tunes. The small models beat gpt-3.5-turbo by about 20%.
Cite for: the open-loop (no failure feedback) baseline pipeline.

**Discovering Preference Optimization Algorithms with and for Large Language Models** — Lu, Holt, Fanconi et al., 2024, arXiv:2406.08414 (NeurIPS 2024, not re-verified), https://arxiv.org/abs/2406.08414
GPT-4 invents training losses scored by training a Gemma 7B model. DiscoPOP raises the AlpacaEval 2.0 win rate from 11.23% to 13.21%.
Cite for: a frontier LLM improving a smaller model's training in a closed loop.

### Direct weight edits and weight generation

**Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights** — Takehi, Teoh, Zhang, Khattab (MIT CSAIL), 2026, blog post (model on HF: RikiyaT/Qwen3.5-0.8B-weight-space-programming), https://rikiyat.github.io/blog/weight-space-programming/
GPT-6 Astra edits 131,072 weights of Qwen3.5-0.8B, and MATH-500 rises from 7.9% to 48.1%, while token-limit hits fall from 93% to 33.1%. It failed on Gemma 3 270M. Not peer-reviewed.
Cite for: direct frontier-LLM weight editing; the caveat that the gain looks like the model stopped looping.

**Exploring Weight-Space Programming: Capabilities, Generalization, and Limitations** — Hu, Tang, Li et al., 2026, arXiv:2611.09382, https://arxiv.org/abs/2611.09382
Agent edits on Qwen3.5-0.8B and 9B gave up to +29.45 on MATH-500, but 6 of 16 runs kept the original weights.
Cite for: how often direct edits fail validation; variance at ladder sizes.

**Writing Weights or Training Them? Spatial Reasoning through Weight-Space Programming and Low-Rank Adaptation** — Yang, Huang, Wu, Yang, Zhou, 2026, arXiv:2611.27089, https://arxiv.org/abs/2611.27089
On 0.8B, a public weight edit gave small gains with little side damage, while a rank-1 LoRA gave large gains but broke neighbouring tasks.
Cite for: checking regressions on neighbouring tasks.

**WeightLoop: Weight-Space Programming with Experimental Feedback** — Li, Li, Zhao et al., 2026, arXiv:2611.07319, https://arxiv.org/abs/2611.07319
LLMs write update programs that are validated and then committed to scientific predictors, cutting error by 5-19%.
Cite for: the observe-propose-validate-commit loop design.

**Sparks of Weight-Space Programming for Robot Foundation Models** — Coelho, Solowjow, 2026, arXiv:2611.31715, https://arxiv.org/abs/2611.31715
An agent edits about 0.0002% of a robot policy's parameters to fix recurring "stuck" failures.
Cite for: targeting direct edits at detectable failure states.

**Can an LLM Actually Reason and Program about Neural Network's Weights or is it just memorization on steroids? Exploring "Weight-Space Programming"** — Nazmus Sakib Ahmed, 2026, arXiv:2611.08070, https://arxiv.org/abs/2611.08070
Claude Opus 5.5's reading of raw weights was mostly local arithmetic plus dataset priors, and it went wrong when labels were permuted.
Cite for: skepticism that weight reading alone works; the need for empirical checks.

**GradReason: LLMs as Meta-Learners that Replace Training Epochs with Training-Data-Free Weight Updates** — Ruzbahani, Yazdinejad, Karimipour, 2026, arXiv:2611.11005, https://arxiv.org/abs/2611.11005
Claude saved 32.8% of training epochs, but a fixed rule with the same check saved 25%, and agent latency outweighed the GPU time saved.
Cite for: distilling what the LLM finds into cheap rules.

**Mixed Signals: Weight-Space Programming for EEG and ECG** — Varam, Najafi, Atienza, 2026, arXiv:2611.13758, https://arxiv.org/abs/2611.13758
LLMs fixed planted faults and wrote networks from very little data, but could not improve well-trained classifiers.
Cite for: direct edits helping only with narrow faults or very small data.

**Weight-Space Programming of Policies and Their Verification via Model Checking** — Dennis Gross, 2026, arXiv:2611.11604, https://arxiv.org/abs/2611.11604
LLM-written policy weights checked by a model checker. Dataset repair broke a safety requirement and verifier feedback restored it.
Cite for: an exact verifier in the loop; a proxy score breaking the real goal.

**What Does Weight-Space Programming Add to Diffusion Editing? Program Construction versus Score-Guided Refinement** — Gao, Xu, Han et al., 2026, arXiv:2611.22228, https://arxiv.org/abs/2611.22228
A preregistered pipeline showed no advantage, and revising toward CLIP raised the proxy while cutting real success.
Cite for: proxy over-optimization in revise loops.

**Weight-space programming and mechanistic interpretability for model editing in particle physics** — Bonnet-Guerrini, Ioannou-Nikolaides, Petersen, 2026, arXiv:2611.27079, https://arxiv.org/abs/2611.27079
LLM agents fixed a known flaw in a physics transformer with 50 queries and no gradients.
Cite for: targeted gradient-free fixes on a small query budget.

**Physics2Weight: Direct Neural Network Architecture and Weight Generation from Physical Laws Using Large Language Models** — Sato, Shimada, Murasaki, Sano, 2026, arXiv:2611.12954, https://arxiv.org/abs/2611.12954
LLM-written weights for tiny PDE solvers.
Cite for: how far direct weight writing scales today (not to LLMs).

**Weight Oracles: Reading Neural Network Weights with Language Models** — Kabra, Venhoff, Schroeder de Witt, 2026, arXiv:2610.07334 (NeurIPS 2026 NeuralArtifacts workshop spotlight), https://arxiv.org/abs/2610.07334
Fine-tuned LLMs read toy transformers' weights and detect backdoors.
Cite for: weight reading being limited to toy scale for now.

**Can Large Language Models Optimize Pretrained Neural Network Weights? A Multi-Phase Empirical Evaluation of Gradient-Free Editing in YOLO26 Object Detection** — Mohamed Abdallah Salem, 2026, arXiv:2611.17789, https://arxiv.org/abs/2611.17789
A local gemma4 LLM's weight edits were no better than random (p = 0.37-0.69), and CMA-ES dev gains did not hold on held-out data.
Cite for: matched random controls and held-out splits.

**LoRA-Gen: Specializing Large Language Model via Online LoRA Generation** — Xiao, Song, Yang et al., 2025, arXiv:2506.11638 (ICML 2025), https://arxiv.org/abs/2506.11638
A cloud model generates a LoRA for an edge model from a task description, giving 10.1x context compression on Gemma-2B agent tasks.
Cite for: a large model writing a small model's weights for an agent prompt.

**Text-to-LoRA: Instant Transformer Adaption** — Charakorn, Cetin, Tang, Lange, 2025, arXiv:2506.06105 (ICML 2025), https://arxiv.org/abs/2506.06105
A hypernetwork turns a task description into a LoRA (mainly for Mistral-7B).
Cite for: a "text becomes weights" inner loop.

**Drag-and-Drop LLMs: Zero-Shot Prompt-to-Weights** — Liang, Tang, Zhou et al., 2025, arXiv:2506.16406 (NeurIPS 2025), https://arxiv.org/abs/2506.16406
Maps prompts to LoRA weights for Qwen2.5 0.5-7B in seconds.
Cite for: cheap adapter generation across the ladder sizes.

**Doc-to-LoRA: Learning to Instantly Internalize Contexts** — Charakorn, Cetin, Uesaka, Lange, 2026, arXiv:2602.15902, https://arxiv.org/abs/2602.15902
Turns a document or prompt into a LoRA (gemma-2-2b-it).
Cite for: testing whether a stripped harness plus an adapter recovers full-harness performance.

**LatentSkill: From In-Context Textual Skills to In-Weight Latent Skills for LLM Agents** — Yu, Zhou, Xu et al., 2026, arXiv:2606.06087, https://arxiv.org/abs/2606.06087
Compiles agent skills into LoRAs for Qwen3-8B, giving +21.4 points on ALFWorld (seen tasks) with 63.9% fewer prefill tokens.
Cite for: harness content compiled into weights.

**Transformer-Squared: Self-adaptive LLMs** — Sun, Cetin, Tang, 2025, arXiv:2501.06252 (ICLR 2025), https://arxiv.org/abs/2501.06252
Task experts that rescale only singular values, beating LoRA with fewer parameters.
Cite for: a small, searchable weight space.

**Neural Network Diffusion** — Wang, Tang, Zeng et al., 2024, arXiv:2402.13144, https://arxiv.org/abs/2402.13144
A diffusion model generates the parameters of small vision networks.
Cite for: background on direct weight generation.

**Large Language Models As Evolution Strategies** — Lange, Tian, Tang, 2024, arXiv:2402.18381 (GECCO 2024 Companion, unverified), https://arxiv.org/abs/2402.18381
An LLM acts as an evolution-strategy operator on low-dimensional problems and tiny networks.
Cite for: LLM search over merge coefficients or scales, not raw weights.

### Merging

**Evolutionary Optimization of Model Merging Recipes** — Akiba, Shing, Tang, Sun, Ha, 2024, arXiv:2403.13187 (Nature Machine Intelligence 2025), https://arxiv.org/abs/2403.13187
CMA-ES plus layer-path search merges LLMs into a strong Japanese math model.
Cite for: the foundational automated merging method; a non-LLM baseline.

**Agent Skill Acquisition for Large Language Models via CycleQD** — Kuroki, Nakamura, Akiba, Tang, 2024, arXiv:2410.14735 (ICLR 2025), https://arxiv.org/abs/2410.14735
Quality-diversity merging scored on AgentBench, where an 8B model is comparable to GPT-3.5-Turbo.
Cite for: merging optimized directly on agent success.

**Model Swarms: Collaborative Search to Adapt LLM Experts via Swarm Intelligence** — Feng, Wang, Wang et al., 2024, arXiv:2410.11163 (ICML 2025), https://arxiv.org/abs/2410.11163
Swarm search in weight space with as few as 200 examples, beating 12 baselines by up to 21%.
Cite for: gradient-free search on any black-box score.

**LoraHub: Efficient Cross-Task Generalization via Dynamic LoRA Composition** — Huang, Liu, Lin et al., 2023, arXiv:2307.13269 (COLM 2024), https://arxiv.org/abs/2307.13269
Gradient-free composition of LoRA modules.
Cite for: the adapter-composition baseline.

**LoRA Soups: Merging LoRAs for Practical Skill Composition Tasks** — Prabhakar, Li, Narasimhan et al., 2024, arXiv:2410.13025 (COLING 2025 Industry), https://arxiv.org/abs/2410.13025
Concatenating skill LoRAs beats data mixing on math-with-code.
Cite for: one LoRA per harness sub-skill, then compose.

**Mergenetic: a Simple Evolutionary Model Merging Library** — Minut, Mencattini, Santilli, Crisostomi, Rodolà, 2025, arXiv:2505.11427 (ACL 2025 Demos), https://arxiv.org/abs/2505.11427
Evolutionary merging on consumer hardware with cheap fitness estimators.
Cite for: the practical merging tool for a 3090.

**EvoGM: Learning to Merge LLMs via Evolutionary Generative Optimization** — Jiang, Yu, Yi et al., 2026, arXiv:2605.29295 (ICML 2026), https://arxiv.org/abs/2605.29295
A learned generator for merge coefficients.
Cite for: state-of-the-art merge search when each evaluation is expensive.

**ARM: Role-Conditioned Neuron Transplantation for Training-Free Generalist LLM Agent Merging** — Feng, Chen, Zhao et al., 2026, arXiv:2601.07309, https://arxiv.org/abs/2601.07309
Training-free merging of environment-specialist agents.
Cite for: merging per-harness fine-tunes.

**Exploring Information Seeking Agent Consolidation** — Yan, Wu, Tao et al., 2026, arXiv:2602.00585, https://arxiv.org/abs/2602.00585
Compares 26 merge methods with data mixing for agents. Good merging matched data mixing at much lower cost.
Cite for: choosing a merge method for agent models.

**Model Merging in the Era of Large Language Models: Methods, Applications, and Future Directions** — Song, Zheng, 2026, arXiv:2603.09938, https://arxiv.org/abs/2603.09938
A survey whose future-directions section does not mention LLM-driven merging.
Cite for: the map of the merging route; LLM-driven merging is absent from it, not called for.

**Fine, I'll Merge It Myself: A Multi-Fidelity Framework for Automated Model Merging** — Su, Geiping, 2025, arXiv:2502.04030, https://arxiv.org/abs/2502.04030
Multi-fidelity hyperparameter search over merge configurations in under 500 steps.
Cite for: a cheap non-LLM merge optimizer baseline.

### LLM as optimizer (general)

**Large Language Models as Optimizers (OPRO)** — Yang, Wang, Lu et al., 2023, arXiv:2309.03409 (ICLR 2024), https://arxiv.org/abs/2309.03409
A meta-prompt with scored history, used for prompt optimization (up to +50% on BBH).
Cite for: the basic score-in, proposal-out loop.

**EvoPrompt: Connecting LLMs with Evolutionary Algorithms Yields Powerful Prompt Optimizers** — Guo, Wang, Guo et al., 2023, arXiv:2309.08532 (ICLR 2024), https://arxiv.org/abs/2309.08532
The LLM performs crossover and mutation over prompts.
Cite for: the LLM as a variation operator, for example over merge configs.

**EvoPrompting: Language Models for Code-Level Neural Architecture Search** — Chen, Dohan, So, 2023, arXiv:2302.14838 (NeurIPS 2023), https://arxiv.org/abs/2302.14838
LM-driven evolutionary architecture search.
Cite for: early LLM-in-the-loop network improvement.

**Mathematical discoveries from program search with large language models (FunSearch)** — Romera-Paredes, Barekatain, Novikov et al., 2023, Nature 625:468-475 (2024), https://www.nature.com/articles/s41586-023-06924-6
Evaluator-driven LLM program search.
Cite for: harness pass/fail as an automatic evaluator.

**AlphaEvolve: A coding agent for scientific and algorithmic discovery** — Novikov, Vũ, Eisenberger et al., 2025, arXiv:2506.13131, https://arxiv.org/abs/2506.13131
Evolutionary coding agent, including faster kernels for Gemini training.
Cite for: LLM program evolution on real ML code.

**ShinkaEvolve: Towards Open-Ended And Sample-Efficient Program Evolution** — Lange, Imajuku, Cetin, 2025, arXiv:2509.19349 (ICLR 2026 per authors), https://arxiv.org/abs/2509.19349
Sample-efficient evolution that has evolved both agent harnesses and training losses.
Cite for: a reusable, low-evaluation-count optimizer.

**AVO: Agentic Variation Operators for Autonomous Evolutionary Search** — Chen, Ye, Xu et al., 2026, arXiv:2603.24517 (NeurIPS 2026), https://arxiv.org/abs/2603.24517
Full coding agents as the mutation step. Attention kernels beat FlashAttention-4 by up to 10.5%.
Cite for: an agent (not single LLM calls) as the variation step.

### Teacher data, corrections and rewards from failures

**LLMs-as-Instructors: Learning from Errors Toward Automating Model Improvement** — Ying, Lin, Cao et al., 2024, arXiv:2407.00497 (Findings of EMNLP 2024), https://arxiv.org/abs/2407.00497
An instructor LLM turns the target model's errors into training data, and the refined Llama-3-8B beats ChatGPT.
Cite for: the closest non-agentic version of the loop.

**DataEnvGym: Data Generation Agents in Teacher Environments with Student Feedback** — Khan, Stengel-Eskin, Cho, Bansal, 2024, arXiv:2410.06215 (ICLR 2025 Spotlight), https://arxiv.org/abs/2410.06215
A GPT-4o teacher plans data from student errors. Teachers that see feedback beat teachers that don't, with 2-8B students.
Cite for: a reusable teacher-loop framework.

**LLM2LLM: Boosting LLMs with Novel Iterative Data Enhancement** — Lee, Wattanawong, Kim et al., 2024, arXiv:2403.15042 (Findings of ACL 2024), https://arxiv.org/abs/2403.15042
Teacher augments from the student's errors in rounds. Iterative beats one-shot (GSM8K 23.73% vs 16.30%).
Cite for: the iterative-versus-one-shot ablation.

**WebRL: Training LLM Web Agents via Self-Evolving Online Curriculum Reinforcement Learning** — Qi, Liu, Iong et al., 2024, arXiv:2411.02337 (ICLR 2025), https://arxiv.org/abs/2411.02337
A curriculum built from failures raises Llama-3.1-8B from 4.8% to 42.4% on WebArena-Lite.
Cite for: large gains from failure-driven training in one environment.

**Better than Your Teacher: LLM Agents that learn from Privileged AI Feedback (LEAP)** — Choudhury, Sodhi, 2024, arXiv:2410.05434, https://arxiv.org/abs/2410.05434
Privileged teachers correct an agent's own mistakes, and an 8B student can beat GPT-4o.
Cite for: Claude seeing harness ground truth the student cannot.

**Personalised Distillation: Empowering Open-Sourced LLMs with Adaptive Learning for Code Generation** — Chen, Saha, Hoi, Joty, 2023, arXiv:2310.18628 (EMNLP 2023), https://arxiv.org/abs/2310.18628
Training on teacher fixes of the student's own failures beats standard distillation with one-third of the data.
Cite for: why failure-driven data beats plain distillation.

**Teaching Language Models to Self-Improve through Interactive Demonstrations (TriPosT)** — Yu, Peng, Galley, Gao, Yu, 2023, arXiv:2310.13522 (NAACL 2024), https://arxiv.org/abs/2310.13522
Corrections to the student's own outputs help small models, by up to 7.13%.
Cite for: corrections beating teacher-only demonstrations.

**Lion: Adversarial Distillation of Proprietary Large Language Models** — Jiang, Chan, Chen, Wang, 2023, arXiv:2305.12870 (EMNLP 2023), https://arxiv.org/abs/2305.12870
ChatGPT finds the student's weak spots and writes hard instructions.
Cite for: an early loop where a proprietary teacher targets the student's weaknesses.

**Learning From Mistakes Makes LLM Better Reasoner (LEMA)** — An, Ma, Lin et al., 2023, arXiv:2310.20689, https://arxiv.org/abs/2310.20689
GPT-4 corrects wrong reasoning steps, and training on the corrections beats CoT-only training.
Cite for: "here is where you went wrong" data.

**On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes (GKD)** — Agarwal, Vieillard, Zhou et al., 2023, arXiv:2306.13649 (ICLR 2024), https://arxiv.org/abs/2306.13649
Trains the student on its own samples with teacher token probabilities.
Cite for: the theory of on-policy distillation (needs an open-weight teacher).

**MiniLLM: On-Policy Distillation of Large Language Models** — Gu, Dong, Wei, Huang, 2023, arXiv:2306.08543 (ICLR 2024), https://arxiv.org/abs/2306.08543
Reverse-KL distillation for students from 120M to 13B.
Cite for: logit-level distillation as an inner training step.

**On-Policy Distillation** — Kevin Lu with Thinking Machines Lab, 2025, blog, https://thinkingmachines.ai/blog/on-policy-distillation/
A Qwen3-8B student goes from 60% to about 70% on AIME'24 cheaply. It also recovered instruction-following after mid-training.
Cite for: a cheap on-policy recipe and baseline (needs an open teacher).

**Agent-R: Training Language Model Agents to Reflect via Iterative Self-Training** — Yuan, Chen, Xi et al., 2025, arXiv:2501.11425, https://arxiv.org/abs/2501.11425
MCTS splices first-error repairs onto correct paths (+5.59%).
Cite for: the first-error splicing method; a self-training baseline.

**AgentRefine: Enhancing Agent Generalization through Refinement Tuning** — Fu, He, Wang et al., 2025, arXiv:2501.01702 (ICLR 2025), https://arxiv.org/abs/2501.01702
Agent tuning overfits to the environments it was trained on, and refinement data helps generalization.
Cite for: the overfitting warning; perturbed-harness checks.

**STeCa: Step-level Trajectory Calibration for LLM Agent Learning** — Wang, Wang, Leong, Li, 2025, arXiv:2502.14276 (Findings of ACL 2025), https://arxiv.org/abs/2502.14276
Finds bad steps, rewrites them by LLM reflection and retrains.
Cite for: step-level correction of long harness runs.

**Watch Every Step! LLM Agent Learning via Iterative Step-Level Process Refinement (IPR)** — Xiong, Song, Zhao et al., 2024, arXiv:2406.11176 (EMNLP 2024), https://arxiv.org/abs/2406.11176
Step-level contrastive pairs from Monte Carlo rewards.
Cite for: turning harness rollouts into step-level preference data.

**Advancing Tool-Augmented Large Language Models: Integrating Insights from Errors in Inference Trees (TP-LLaMA)** — Chen, Wang, Wu et al., 2024, arXiv:2406.07115 (NeurIPS 2024), https://arxiv.org/abs/2406.07115
Failed tool-call branches become DPO pairs.
Cite for: using tool-call failures as preference signal.

**Learning From Failure: Integrating Negative Examples when Fine-tuning Large Language Models as Agents** — Wang, Li, Han, Zhang, Baldwin, 2024, arXiv:2402.11651, https://arxiv.org/abs/2402.11651
Keeping labeled failed trajectories in SFT helps by a large margin.
Cite for: a cheap improvement to the distillation baseline.

**Magnet: Multi-turn Tool-use Data Synthesis and Distillation via Graph Translation** — Yin, Wang, Hsu et al., 2025, arXiv:2503.07826, https://arxiv.org/abs/2503.07826
Paired good and bad multi-turn tool trajectories. A 14B student beats its Gemini teacher on BFCL-v3.
Cite for: teacher-made function-calling data.

**APIGen-MT: Agentic Pipeline for Multi-Turn Data Generation via Simulated Agent-Human Interplay** — Prabhakar, Liu, Zhu et al., 2025, arXiv:2504.03601, https://arxiv.org/abs/2504.03601
Verified agent data lets 1-70B xLAM-2 models beat GPT-4o on tau-bench and BFCL.
Cite for: small models matching frontier models in a fixed tool harness.

**Self-Challenging Language Model Agents** — Zhou, Levine, Weston, Li, Sukhbaatar, 2025, arXiv:2506.01716, https://arxiv.org/abs/2506.01716
The agent writes verifiable tasks, then trains on them with RL. Llama-3.1-8B more than doubles.
Cite for: a verifiable task format for harness RL.

**SwS: Self-aware Weakness-driven Problem Synthesis in Reinforcement Learning for LLM Reasoning** — Liang, Li, Gong et al., 2025, arXiv:2506.08989, https://arxiv.org/abs/2506.08989
A 70B model writes problems from the policy's failures, giving +10.0% at 7B.
Cite for: a weakness-targeted curriculum.

**Montessori-Instruct: Generate Influential Training Data Tailored for Student Learning** — Li, Yu, Xiong, 2024, arXiv:2410.14208, https://arxiv.org/abs/2410.14208
Choosing data by its measured influence on the student beats GPT-4o data.
Cite for: scoring teacher data by its effect on the student.

**ReST meets ReAct: Self-Improvement for Multi-Step Reasoning LLM Agent** — Aksitov, Miryoosefi, Li et al., 2023, arXiv:2312.10003, https://arxiv.org/abs/2312.10003
A fixed agent harness distilled into a model about 100x smaller.
Cite for: harness distillation down the size ladder.

**RLAIF vs. RLHF: Scaling Reinforcement Learning from Human Feedback with AI Feedback** — Lee, Phatale, Mansoor et al., 2023, arXiv:2309.00267 (ICML 2024), https://arxiv.org/abs/2309.00267
AI feedback performs on par with human feedback, and direct LLM rewards work.
Cite for: Claude as the reward source.

**Checklists Are Better Than Reward Models For Aligning Language Models** — Viswanathan, Sun, Ma et al., 2025, arXiv:2507.18624 (NeurIPS 2025), https://arxiv.org/abs/2507.18624
Per-instruction checklists as the RL reward improved Qwen2.5-7B on all five benchmarks.
Cite for: harness-specific checklists as a denser reward.

**RULER: Relative Universal LLM-Elicited Rewards (part of ART)** — OpenPipe, 2025, docs, https://art.openpipe.ai/fundamentals/ruler
An LLM judge ranks groups of trajectories to provide GRPO rewards.
Cite for: off-the-shelf Claude-as-judge RL tooling.

**Process Reward Models for LLM Agents: Practical Framework and Directions (AgentPRM)** — Sanjiban Choudhury, 2025, arXiv:2502.10325, https://arxiv.org/abs/2502.10325
3B agents trained with step rewards beat GPT-4o on ALFWorld.
Cite for: a small model surpassing a frontier one in one environment.

**Learning to Reason under Off-Policy Guidance (LUFFY)** — Yan, Li, Hu et al., 2025, arXiv:2504.14945, https://arxiv.org/abs/2504.14945
Mixes a stronger model's traces into RL and trains weak models where pure RL fails.
Cite for: the cold-start problem at 0.5-2B.

**Agent Lightning: Train ANY AI Agents with Reinforcement Learning** — Luo, Zhang, He et al., 2025, arXiv:2508.03680, https://arxiv.org/abs/2508.03680
RL training of agents in existing frameworks with almost no code changes.
Cite for: RL inside an unmodified harness.

**Learn-by-interact: A Data-Centric Framework for Self-Adaptive Agents in Realistic Environments** — Su, Sun, Yoon et al., 2025, arXiv:2501.10893, https://arxiv.org/abs/2501.10893
Builds environment-specific trajectories from documentation, giving up to +19.5% in training.
Cite for: harness-specific synthetic data without human labels.

**Training Software Engineering Agents and Verifiers with SWE-Gym** — Pan, Wang, Neubig et al., 2024, arXiv:2412.21139 (ICML 2025), https://arxiv.org/abs/2412.21139
Fine-tuning on trajectories in OpenHands gives up to +19 points, plus trained verifiers.
Cite for: distillation inside one coding harness.

**AgentGym: Evolving Large Language Model-based Agents across Diverse Environments** — Xi, Ding, Chen et al., 2024, arXiv:2406.04151, https://arxiv.org/abs/2406.04151
A multi-environment suite with a self-evolution method (AgentEvol).
Cite for: cross-environment transfer checks; a self-evolution baseline.

**Self-Adapting Language Models (SEAL)** — Zweiger, Pari, Guo et al., 2025, arXiv:2506.10943 (NeurIPS 2025 unverified), https://arxiv.org/abs/2506.10943
The model writes its own fine-tuning data and is rewarded by downstream performance.
Cite for: reward-driven data generation; frontier synthetic data as a strong baseline.

**Teaching Agents in their Own Style: Blackbox Teacher Distillation for Web Agents (WebKD)** — Ishmam, Marino, 2026, arXiv:2610.19834, https://arxiv.org/abs/2610.19834
A closed teacher rewrites the small agent's failed episodes from the first error, giving +5.5 to 10.7 points.
Cite for: the inner training step for a Claude teacher.

**Student-Centered Distillation Narrows the Agentic Gap Between Small and Large LLMs (SCoRe)** — Lyu, Wang, Huang, Xu, 2025, arXiv:2509.14257 (ICML 2026), https://arxiv.org/abs/2509.14257
The teacher corrects only the first error, then short-horizon RL follows. A 7B student closes the gap with a 72B teacher.
Cite for: first-error correction plus RL.

**Persistent Teacher Anchoring for Tool-Using Agents (PTA)** — Park, Song, Lee, Chang, 2026, arXiv:2609.04773 (EMNLP 2026), https://arxiv.org/abs/2609.04773
The teacher verifies each turn before tool calls run during on-policy KD.
Cite for: teacher supervision in tool harnesses (needs an open teacher).

**TIDE: Teacher-Student Transition via Informative Distillation and Exploration for Agentic RL** — Huang, Xu, Zhu, 2026, arXiv:2609.35058, https://arxiv.org/abs/2609.35058
Schedules the handoff from distillation to RL.
Cite for: when to switch from teacher guidance to the harness reward.

**AgentInstruct: Toward Generative Teaching with Agentic Flows** — Mitra, Del Corro, Zheng et al., 2024, arXiv:2407.03502, https://arxiv.org/abs/2407.03502
25M synthetic pairs, and Orca-3 gains 54% on GSM8K.
Cite for: large-scale teacher data that is not driven by failures.

**EnvGen: Generating and Adapting Environments via LLMs for Training Embodied Agents** — Zala, Cho, Lin, Yoon, Bansal, 2024, arXiv:2403.12014 (COLM 2024), https://arxiv.org/abs/2403.12014
GPT-4 adapts training environments to a small agent's weak skills with about 4 calls.
Cite for: a cheap curriculum loop.

**Eureka: Human-Level Reward Design via Coding Large Language Models** — Ma, Liang, Wang et al., 2023, arXiv:2310.12931 (ICLR 2024), https://arxiv.org/abs/2310.12931
GPT-4 evolves reward code and beats human experts on 83% of tasks.
Cite for: Claude writing harness-specific RL rewards.

**Distilling LLM Agent into Small Models with Retrieval and Code Tools** — Kang, Jeong, Lee, Cho, Hwang, 2025, arXiv:2505.17612 (NeurIPS 2025 Spotlight), https://arxiv.org/abs/2505.17612
0.5-3B agent students are competitive with 1.5-7B CoT-distilled models.
Cite for: the static harness-distillation baseline at ladder sizes.

**FireAct: Toward Language Agent Fine-tuning** — Chen, Shu, Shareghi et al., 2023, arXiv:2310.05915, https://arxiv.org/abs/2310.05915
500 GPT-4 trajectories raise Llama2-7B by 77% on HotpotQA.
Cite for: the plain LoRA distillation baseline.

**SWE-smith: Scaling Data for Software Engineering Agents** — Yang, Lieret, Jimenez et al., 2025, arXiv:2504.21798, https://arxiv.org/abs/2504.21798
About 5k Claude 3.7 Sonnet SWE-agent trajectories train a 32B model to 40.2%.
Cite for: harness-tied distillation at scale.

**TinyAgent: Function Calling at the Edge** — Erdogan, Lee, Jha et al., 2024, arXiv:2409.00608 (EMNLP 2024 Demos), https://arxiv.org/abs/2409.00608
1.1B and 7B models tuned for one harness match GPT-4-Turbo at function calling.
Cite for: the "smallest model per harness" precedent.

### Harness and weight co-optimization, and harness-only baselines

**SIA: Self Improving AI with Harness & Weight Updates** — Hebbar, Manawat, Verboomen et al., 2026, arXiv:2605.27276, https://arxiv.org/abs/2605.27276
Claude Sonnet 4.6 updates the harness and then the LoRA-RL weights of gpt-oss-120b. The combination beats harness-only.
Cite for: the closest match to the idea, at 120B.

**WHALE: A Simple Recipe for Joint Harness-Weight Optimization** — Kim, Lee, Lee, Finn, Lee, 2026, arXiv:2609.00196, https://arxiv.org/abs/2609.00196
Alternates Claude Opus 4.7 harness search with fixed RSFT on Qwen3.5-2B/4B, gaining 4.15 to 24.38 points.
Cite for: joint optimization at small scale; harness and weights can each be the bottleneck.

**Harness-Zero: Harness Distillation via Agent-as-Harness** — Ye, Lu, Dong, Su, Song, 2026, arXiv:2609.24974, https://arxiv.org/abs/2609.24974
The stripped Qwen3.5-9B (44.3%) beats the harnessed one (41.7%) after distillation.
Cite for: the full-vs-stripped axis.

**Co-Harness: Co-Evolving Harnesses and Model Weights for LLM Agents** — Chen, Xiao, Zhu et al., 2026, arXiv:2607.22688, https://arxiv.org/abs/2607.22688
Harness critic plus fine-tuning on Qwen3-8B/32B, raising the average from 58.5 to 78.9.
Cite for: the failure-reading co-evolution loop.

**HarnessForge: Joint Harness and Policy Evolution for Adaptive Agent Systems** — Chen, Lv, Zhang, Chang, Zhou, 2026, arXiv:2606.01779, https://arxiv.org/abs/2606.01779
GPT-5.5 evolves harnesses, with a per-harness LoRA on Qwen3-4B/8B, up to +12%.
Cite for: the closest analogue on 3090-sized Qwen3.

**Harness-Aware Self-Evolving: Co-Evolving Model Weights, Harness, and Task Solutions (HASE)** — Luo, Huang, Luo et al., 2026, arXiv:2607.03935, https://arxiv.org/abs/2607.03935
A single Qwen3-8B trained by RL edits its own harness and matches a GPT-OSS-120B plus Claude Code setup.
Cite for: the no-external-optimizer ablation.

**Continual Harness: Online Adaptation for Self-Improving Foundation Agents** — Karten, Zhang, Upaa Jr et al., 2026, arXiv:2605.09998, https://arxiv.org/abs/2605.09998
A Gemini teacher relabels Gemma-4 failures in one harness, online.
Cite for: the most direct published teacher-from-failures loop in a harness.

**Training with Harnesses: On-Policy Harness Self-Distillation for Complex Reasoning (OPHSD)** — Zhao, Ma, Zhang, 2026, arXiv:2605.08741, https://arxiv.org/abs/2605.08741
After internalizing a harness, putting it back gives no gain or hurts.
Cite for: re-testing both harness conditions after training.

**Better Harnesses, Smaller Models: Building 90% Cheaper Agents via Automated Harness Adaptation** — Yang, Zhao, Wu, Kästner, 2026, arXiv:2607.08938, https://arxiv.org/abs/2607.08938
A meta-agent tailors harnesses to small models from their failures and reaches 89.7% of frontier performance at 4% of the cost.
Cite for: the harness-only baseline.

**Meta-Harness: End-to-End Optimization of Model Harnesses** — Lee, Nair, Zhang et al., 2026, arXiv:2603.28052, https://arxiv.org/abs/2603.28052
An agentic proposer searches harness code using past traces.
Cite for: the harness-side building block.

**Agentic Harness Engineering: Observability-Driven Automatic Evolution of Coding-Agent Harnesses** — Lin, Liu, Pan et al., 2026, arXiv:2604.25850, https://arxiv.org/abs/2604.25850
File-level components and per-edit predictions take Terminal-Bench 2 from 69.7% to 77.0%.
Cite for: attributing gains to specific edits.

**Self-Harness: Harnesses That Improve Themselves** — Zhang, Zhang, Li et al., 2026, arXiv:2606.09498, https://arxiv.org/abs/2606.09498
Mine weaknesses, propose minimal edits, gate on regression tests.
Cite for: the weakness-mining plus regression-gate pattern.

**Elicitation or Expansion? Demystifying Gains from Agent Harness Optimization** — Kim, Seo, Kim et al., 2026, arXiv:2610.27889, https://arxiv.org/abs/2610.27889
Harness gains at pass@1 can reverse at higher pass@k. An optimized Qwen3-8B beat 32B at pass@1 on HotpotQA.
Cite for: reporting pass@k and per-difficulty results.

**Harness Scaling for Generalizable Agentic Reinforcement Learning** — Bai, Song, Hao et al., 2026, arXiv:2610.29458, https://arxiv.org/abs/2610.29458
Training across diverse harnesses generalizes better than training on one (Qwen3-4B).
Cite for: measuring single-harness overfitting.

**EvoHarness-RL: Learning Runtime Harness Coordination for Self-Evolving Agents** — Ning, Fu, Wei et al., 2026, arXiv:2608.05446 (LLA@COLM 2026), https://arxiv.org/abs/2608.05446
Trains an open policy to coordinate with an evolving harness, +8.5 points.
Cite for: harness-conditioned weight training.

**Learning, Fast and Slow: Towards LLMs That Adapt Continually** — Tiwari, Sareen, Agrawal et al., 2026, arXiv:2605.12484, https://arxiv.org/abs/2605.12484
Context as "fast" weights plus RL as "slow" weights, up to 3x more sample-efficient.
Cite for: a joint context-plus-weights baseline.

**P^2O: Joint Policy and Prompt Optimization** — Lu, Zhang, Yang et al., 2026, arXiv:2603.21877, https://arxiv.org/abs/2603.21877
Prompt search on hard cases, distilled into weights, revives a dead RL signal.
Cite for: when the small model fails every rollout.

**Fine-Tuning and Prompt Optimization: Two Great Steps that Work Better Together (BetterTogether)** — Soylu, Potts, Khattab, 2024, arXiv:2407.10930 (EMNLP 2024), https://arxiv.org/abs/2407.10930
Alternating prompts and weights beats either alone for 7-8B models.
Cite for: the foundational evidence for joint optimization.

**Composing Policy Gradients and Prompt Optimization for Language Model Programs (mmGRPO)** — Ziems, Soylu, Agrawal et al., 2025, arXiv:2508.04660 (ACM CAIS 2026), https://arxiv.org/abs/2508.04660
Module-level GRPO plus prompt optimization gives +11%. Released in DSPy.
Cite for: off-the-shelf RL plus prompt tuning.

**DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines** — Khattab, Singhvi, Maheshwari et al., 2023, arXiv:2310.03714 (ICLR 2024), https://arxiv.org/abs/2310.03714
Compiles pipelines into small LMs using their own traces.
Cite for: the early pipeline-to-small-model compiler.

**GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning** — Agrawal, Tan, Soylu et al., 2025, arXiv:2507.19457 (ICLR 2026 Oral), https://arxiv.org/abs/2507.19457
Reflective prompt evolution beats GRPO with up to 35x fewer rollouts.
Cite for: the key competitor a weight loop must beat.

**Automated Design of Agentic Systems (ADAS)** — Hu, Lu, Clune, 2024, arXiv:2408.08435 (ICLR 2025), https://arxiv.org/abs/2408.08435
A meta-agent programs new agents.
Cite for: the foundational harness search.

**AFlow: Automating Agentic Workflow Generation** — Zhang, Xiang, Yu et al., 2024, arXiv:2410.10762 (ICLR 2025), https://arxiv.org/abs/2410.10762
MCTS over workflows lets small models beat GPT-4o on specific tasks at 4.55% of the cost.
Cite for: small models matching frontier models without weight changes.

**Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents** — Zhang, Hu, Lu, Lange, Clune, 2025, arXiv:2505.22954, https://arxiv.org/abs/2505.22954
Archive-based agent code evolution, SWE-bench from 20% to 50%.
Cite for: weight edits as an unexplored mutation type.

**Huxley-Gödel Machine: Human-Level Coding Agent Development by an Approximation of the Optimal Self-Improving Machine** — Wang, Piękos, Nanbo et al., 2025, arXiv:2510.21614, https://arxiv.org/abs/2510.21614
A clade-level metric guides which candidates to expand.
Cite for: choosing which checkpoint or LoRA to expand.

**A Self-Improving Coding Agent (SICA)** — Robeyns, Szummer, Aitchison, 2025, arXiv:2504.15228, https://arxiv.org/abs/2504.15228
The agent edits its own orchestration code, 17% to 53%.
Cite for: a self-improving scaffold baseline.

**Gödel Agent: A Self-Referential Agent Framework for Recursive Self-Improvement** — Yin, Wang, Pan et al., 2024, arXiv:2410.04444 (ACL 2025), https://arxiv.org/abs/2410.04444
Recursive modification of the agent's own logic.
Cite for: background on self-modifying harnesses.

**Weak-for-Strong: Training Weak Meta-Agent to Harness Strong Executors (W4S)** — Nie, Feng, Ye et al., 2025, arXiv:2504.04785, https://arxiv.org/abs/2504.04785
A 7B meta-agent RL-trained in about one GPU hour designs workflows for big models.
Cite for: harness-loop RL being cheap on one GPU.

**FlowReasoner: Reinforcing Query-Level Meta-Agents** — Gao, Liu, He et al., 2025, arXiv:2504.15257, https://arxiv.org/abs/2504.15257
Distill from R1, then RL on execution feedback, +10.52% over o1-mini.
Cite for: the distill-then-RL pattern.

### Model editing, steering and interpretability agents

**Locating and Editing Factual Associations in GPT (ROME)** — Meng, Bau, Andonian, Belinkov, 2022, arXiv:2202.05262 (NeurIPS 2022), https://arxiv.org/abs/2202.05262
Rank-one edits to MLP weights change single facts.
Cite for: foundational weight editing (facts only).

**Mass-Editing Memory in a Transformer (MEMIT)** — Meng, Sen Sharma, Andonian, Belinkov, Bau, 2022, arXiv:2210.07229 (ICLR 2023), https://arxiv.org/abs/2210.07229
Thousands of fact edits at once.
Cite for: batch editing an LLM could call.

**AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models** — Fang, Jiang, Wang et al., 2024, arXiv:2410.02355 (ICLR 2025 Oral), https://arxiv.org/abs/2410.02355
Projects edits so preserved knowledge stays unchanged, +36.7% on average.
Cite for: limiting collateral damage from many edits.

**WISE: Rethinking the Knowledge Memory for Lifelong Model Editing of Large Language Models** — Wang, Li, Zhang et al., 2024, arXiv:2405.14768 (NeurIPS 2024), https://arxiv.org/abs/2405.14768
A side memory plus a router for streams of edits.
Cite for: accumulating many failure-driven edits.

**Editing Large Language Models: Problems, Methods, and Opportunities** — Yao, Wang, Tian et al., 2023, arXiv:2305.13172 (EMNLP 2023), https://arxiv.org/abs/2305.13172
Survey and the EasyEdit toolkit.
Cite for: the map of editing methods and the toolkit.

**Model Editing as a Double-Edged Sword: Steering Agent Ethical Behavior Toward Beneficence or Harm** — Huang, Tan, Wang et al., 2025, arXiv:2506.20606 (AAAI 2026 Oral), https://arxiv.org/abs/2506.20606
Edits change agent-level moral behaviour.
Cite for: editing reaching agent behaviour (human-written, ethics only).

**EIKEA: Enhancing In-Context Knowledge Editing by Agents** — Xu, Wang, 2025, ACML 2025 (PMLR 304:1022-1037), https://proceedings.mlr.press/v304/xu26c.html
An agent rewrites the updates fed to in-context editing, with no weight changes.
Cite for: agent plus editing work that never touches weights.

**Steering Llama 2 via Contrastive Activation Addition (CAA)** — Panickssery, Gabrieli, Schulz et al., 2023, arXiv:2312.06681 (ACL 2024), https://arxiv.org/abs/2312.06681
Steering vectors from contrastive pairs.
Cite for: a cheap steering method driven by LLM-written pairs.

**Steering Language Models With Activation Engineering (ActAdd)** — Turner, Thiergart, Leech et al., 2023, arXiv:2308.10248, https://arxiv.org/abs/2308.10248
A one-pair activation difference used as a steering vector.
Cite for: the foundational steering method.

**Inference-Time Intervention: Eliciting Truthful Answers from a Language Model (ITI)** — Li, Patel, Viégas, Pfister, Wattenberg, 2023, arXiv:2306.03341 (NeurIPS 2023), https://arxiv.org/abs/2306.03341
Head-level shifts take Alpaca on TruthfulQA from 32.5% to 65.1%, with a helpfulness tradeoff.
Cite for: the side-effect tradeoff of steering.

**Improving Steering Vectors by Targeting Sparse Autoencoder Features (SAE-TS)** — Chalnev, Siu, Conmy, 2024, arXiv:2411.02193, https://arxiv.org/abs/2411.02193
SAE-guided steering with fewer side effects.
Cite for: more precise steering where SAEs exist.

**AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders** — Wu, Arora, Geiger et al., 2025, arXiv:2501.17148 (ICML 2025), https://arxiv.org/abs/2501.17148
Prompting beats every steering method on Gemma-2 2B/9B, with fine-tuning second.
Cite for: the skeptical baseline (include prompt-only controls).

**ReFT: Representation Finetuning for Language Models** — Wu, Arora, Wang et al., 2024, arXiv:2404.03592 (NeurIPS 2024), https://arxiv.org/abs/2404.03592
Uses 15-65x fewer parameters than LoRA.
Cite for: a cheap trainable edit space for fast iterations.

**Persona Vectors: Monitoring and Controlling Character Traits in Language Models** — Chen, Arditi, Sleight, Evans, Lindsey, 2025, arXiv:2507.21509, https://arxiv.org/abs/2507.21509
Claude writes contrastive prompts that become trait vectors for 7-8B models.
Cite for: a frontier LLM turning a written spec into activation controls.

**Building and evaluating alignment auditing agents** — Bricken, Wang, Bowman et al., 2025, Anthropic Alignment Science blog, https://alignment.anthropic.com/2025/automated-auditing/
LLM agents use SAE and steering tools to audit models.
Cite for: LLM agents running interpretability tools on another model.

**A Multimodal Automated Interpretability Agent (MAIA)** — Rott Shaham, Schwettmann, Wang et al., 2024, arXiv:2404.14394 (ICML 2024), https://arxiv.org/abs/2404.14394
Picks robust units for a retrained readout, raising accuracy from 0.731 to 0.837.
Cite for: a big model diagnosing and modifying a smaller network.

**FIND: A Function Description Benchmark for Evaluating Interpretability Methods** — Schwettmann, Rott Shaham, Materzynska et al., 2023, arXiv:2309.03886 (NeurIPS 2023 D&B), https://arxiv.org/abs/2309.03886
Black-box probing by LLM agents misses local details.
Cite for: the limits of LLM-run experiments.

**Language models can explain neurons in language models** — Bills, Cammarata, Mossing et al. (OpenAI), 2023, technical report, https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html
GPT-4 explains GPT-2 XL neurons.
Cite for: the foundational case of an LLM reading model internals.

**Automatically Interpreting Millions of Features in Large Language Models** — Paulo, Mallen, Juang, Belrose, 2024, arXiv:2410.13928, https://arxiv.org/abs/2410.13928
Open pipeline for explaining SAE features.
Cite for: finding features tied to harness failures.

**Auditing language models for hidden objectives** — Marks, Treutlein, Bricken et al. (Anthropic), 2025, arXiv:2503.10965, https://arxiv.org/abs/2503.10965
Interpretability and data analysis uncover an implanted objective.
Cite for: tracing behaviours to their causes (tangential).

**Eliciting Language Model Behaviors with Investigator Agents** — Li, Chowdhury, Johnson et al., 2025, arXiv:2502.01236, https://arxiv.org/abs/2502.01236
Trained investigators find prompts that trigger failures.
Cite for: automated failure finding.

**Diagnosing with Insights: Structured Analysis of Agent Failures via Behavioral Abstractions (AgentScope)** — Bi, Gao, Xie et al., 2026, arXiv:2609.02371, https://arxiv.org/abs/2609.02371
Locates the failing step and the failure type in agent traces.
Cite for: the "read its failures" stage of the loop.