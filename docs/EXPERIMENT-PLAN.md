# Experiment plan: which Claude can hand-tune a small model's weights?

Working title: **"Does weight-editing skill scale with the editor? Haiku, Sonnet, Opus and Fable directly edit small open models for one tool-use task"**

Draft 2, 26 Nov 2026. The author chose the design: compare Anthropic's current models (Haiku 5.5, Sonnet 5.5, Opus 5.5, Fable 5.2) on directly adjusting a small model's weights to improve it on one task inside one harness.
Background is in READING-LIST.md and BIG-MODEL-TUNES-SMALL.md in this folder.

## The question
Each editor model gets the same small open model, the same task in the same fixed harness, and the same budget. It may read weights and activations, run the small model, and apply edits, but it may not do gradient training. How much does each editor improve the small model, and does the stronger editor win?

## Why it's new
- **Direct LLM weight editing is new as of this fall.** "Sparks of Weight-Space Programming" (MIT CSAIL blog, Nov 2026) and "Exploring Weight-Space Programming" (arXiv 2611.09382) each used one frontier model on Qwen3.5 0.8B/9B, on math and general tasks.
- **PostTrainBench^0** (NeurIPS 2026 workshop) compared ten LLMs doing gradient-free weight search on 3-4B models. A hand-tuned evolution strategy beat them all.
- **The gap:** nobody has compared one model family's tiers (Haiku → Fable) as editors, on an agent task inside a fixed harness, on consumer hardware, against random and evolution-strategy controls.

## Known risk, designed in
In the weight-space programming work, most of the gain came from the model **stopping looping**, not from new ability. Six of 16 runs found no edit worth keeping. So the controls below are essential, and "edits only fix failure modes" is itself a publishable answer.

## Setup
- **Students:** Qwen3 0.6B and 1.7B (the main grid), plus 4B if time allows. Use one family and the same precision throughout. Edits only need forward passes, so the 3090 handles them easily.
- **Task:** BFCL v3 multi-turn tool use, in one fixed harness. Split it into train (the editor may inspect), dev (keep or revert each edit) and hidden test (run once at the end). Optionally add the stripped harness version as a second condition.
- **Editor tools:**
  - Read: layer and neuron statistics, activations on chosen inputs, and failing transcripts.
  - Edit: scale or zero neurons and attention heads, add a small low-rank change, or add a steering vector.
  - Test: run the dev split, and revert.
- **Budget:** every editor gets the same number of forward-pass evaluations (for example 50 to 200) and a token cap.
- **"Reliable":** success on the same task across repeated runs (pass^k).
- **Repeats:** 3 runs per editor per student, because these searches vary from run to run.

## Arms
1. **Base model**, untouched.
2. **Cheap fixes, no weight changes:** a repetition penalty, a token cap, and thinking switched off. These show whether an edit did anything a setting couldn't.
3. **Random edits** of the same kinds and the same budget.
4. **Evolution strategy:** a simple automated search with the same budget. It's the baseline that beat the LLMs in PostTrainBench^0.
5. **Haiku 5.5, Sonnet 5.5, Opus 5.5 and Fable 5.2 as editors**, each with the same tools, budget and prompt.
6. **Optional reference ceiling:** one ordinary LoRA fine-tune. This is not a competitor; it shows how much room there was.

## Results
1. **Main chart:** test score gain by editor (Haiku → Fable), with the random and evolution-strategy lines for comparison, one panel per student size.
2. **Cost per point gained** for each editor, in tokens, dollars and wall-clock time. Haiku might win on this even if Fable wins on raw score.
3. **What the edits changed:** sort every kept edit into "fixed a failure mode" (looping, malformed tool calls) or "the model now solves tasks it couldn't", by re-scoring with the cheap fixes applied.
4. **Do the edits transfer?** Rerun edited models on a perturbed harness and on held-out tasks.

## Guardrails
- The test split and any keys stay outside the editor's sandbox.
- Every token, edit and forward pass is logged.
- Failed runs are published too.

## Usage reality
- **Runs on your plan:** the editors run through Claude Code (`claude -p --model haiku|sonnet|opus|fable`), so they use your weekly usage. Haiku and Sonnet are cheap; Opus and Fable aren't.
- **Order of runs:** build everything and run all the non-Claude arms first, since those cost no usage. Then run Haiku and Sonnet. Run Opus and Fable right after a weekly reset, with a fixed cap per run.
- **Rough scale:** 4 editors × 2 students × 3 repeats = 24 editor runs, plus controls. To be confirmed by timing one Haiku run first.

## Milestones
1. On the desktop, set up the harness, the BFCL split and the eval script. Get base and cheap-fix scores for 0.6B and 1.7B. **This needs no Claude usage beyond building.**
2. The edit toolkit (inspect, edit, revert), plus the random and evolution-strategy arms. **This also uses no editor usage.**
3. One Haiku run end to end, to time it and fix the tools.
4. Haiku and Sonnet, all repeats.
5. Opus and Fable after a weekly reset.
6. Analysis and write-up. Get a DOI on Zenodo right away, and post to arXiv once someone endorses you.

## Before starting
Re-check for new weight-space programming papers. That line of work started in November 2026 and is moving fast.
