# Can Claude Models Edit a Small Model's Weights? A Controlled Comparison of Four Editor Tiers on Multi-Turn Tool Use

**Can Anthropic's models act as direct weight editors of small open models, and does that skill scale with the editor?**
Four Claude editors (Haiku 5.5, Sonnet 5.5, Opus 5.5, Fable 5.2) each received the same brief, the same tool and the same budget of
20 development evaluations, and edited Qwen3-0.6B and Qwen3-1.7B to improve them on BFCL v4 multi-turn tool use inside a fixed harness,
with no gradients. Random edits, a (1+1) evolution-strategy hill-climber and a repetition-penalty setting are the controls. Every run is
scored once on a hidden 100-task test split, against the unedited model, with paired bootstrap confidence intervals.
The paper is in [`docs/paper/paper.pdf`](docs/paper/paper.pdf) (source: [`paper.md`](docs/paper/paper.md)); the day-by-day record of
problems, fixes and observations is the [lab notebook](docs/LAB-NOTEBOOK.md).

## Headline result

Test split (100 tasks), mean over finished replicates, change versus the unedited model on the same student.
dTC = change in turn credit (the share of turns passed, a smoother score than task accuracy); dAcc = change in task accuracy in percentage points.
Generated from `analysis/out/by_editor.csv` when the release was built (26 finished runs of 26 listed in `analysis/out/runs.csv`; this table
is a snapshot, the paper has the confidence intervals and the per-run tables, and `analysis/out/RESULTS.md` has every run).

| Student | Arm | Runs | Mean greedy dTC | Mean greedy dAcc (pp) | Mean sampled dTC | Mean $ per run | Mean GPU min per run |
|---|---|---|---|---|---|---|---|
| 0.6B | Haiku 5.5 | 2 | +0.018 | +1.0 | +0.019 | 0.02 | 144 |
| 0.6B | Sonnet 5.5 | 2 | +0.039 | +1.0 | +0.027 | 0.34 | 226 |
| 0.6B | Opus 5.5 | 2 | +0.048 | +2.0 | +0.041 | 1.53 | 255 |
| 0.6B | Fable 5.2 | 2 | +0.055 | +2.0 | +0.041 | 5.19 | 242 |
| 0.6B | (1+1)-ES hill-climber | 2 | +0.008 | +1.0 | +0.005 | 0.00 | 108 |
| 0.6B | Random edits | 2 | +0.007 | +0.5 | +0.005 | 0.00 | 110 |
| 0.6B | Repetition penalty 1.1 | 1 | -0.003 | -1.0 | -0.011 | - | 40 |
| 1.7B | Haiku 5.5 | 2 | -0.003 | +0.0 | -0.007 | 0.05 | 203 |
| 1.7B | Sonnet 5.5 | 2 | +0.050 | +3.5 | +0.049 | 0.46 | 294 |
| 1.7B | Opus 5.5 | 2 | +0.004 | +0.5 | +0.001 | 1.95 | 295 |
| 1.7B | Fable 5.2 | 2 | +0.044 | +1.5 | +0.065 | 4.50 | 361 |
| 1.7B | (1+1)-ES hill-climber | 2 | -0.011 | -0.5 | -0.003 | 0.00 | 198 |
| 1.7B | Random edits | 2 | -0.006 | +0.0 | +0.003 | 0.00 | 204 |
| 1.7B | Repetition penalty 1.1 | 1 | -0.029 | -1.0 | -0.007 | - | 69 |

Read it with the paper's caveats: one test task is one accuracy point, so most accuracy intervals include zero; turn credit is where
the clearly positive effects are, and gains did not rise cleanly with editor tier.

## Repository layout

| Path | Contents |
|---|---|
| `we/` | Harness (`harness.py`), BFCL task and scorer glue (`bfcl.py`), and the weight-edit operations (`edits.py`) |
| `scripts/` | `eval.py` (evaluate a model, optionally with an edit file), `edit_server.py` (the tool the editors call), `control_editor.py` (random and hill-climber controls), `orchestrate.py` (job queue), `baseline.sh`, `rescore.py`, `sanity_oracle.py`, `stopjobs.sh`, `jobs-main.json` (the job queue that produced the results) |
| `editor/` | `BRIEF.md` (the exact brief every editor received) and `edtool` (the command-line client the editor runs) |
| `splits.json` | The fixed train/dev/test split of the 200 BFCL `multi_turn_base` tasks (seed 20261126) |
| `analysis/` | `analyze.py` and `out/` (per-run table, paired bootstrap CIs, by-editor aggregates, engagement checks, the figure) |
| `tests/` | `test_edits.py`: every edit changes the model, reverts bit-identically and replays identically |
| `results/` | Unedited-model results on every split (`base/`) and the repetition-penalty arm (`settings/`), per task |
| `runs/<id>/` | One directory per finished run: `job.json`, `calls.jsonl` (every tool call), `evals.jsonl` (per-task dev results), `stops.json`, `transcript.jsonl` (full editor transcript, identifiers pseudonymized), `final_edits.pt` (replayable edits), `test_*.jsonl` and `test_*.summary.json` |
| `runs/_aborted/` | Runs we discarded, kept with the reason in the directory name; see Appendix B of the paper and the lab notebook |
| `docs/` | Paper (`paper/`), lab notebook, experiment plan, reading list and the verified-citation files |
| `orchestrator.log`, `logs/` | Orchestrator logs (timing per job) |
| `requirements.txt`, `requirements-lock.txt` | Dependencies (pins used for the results; full lock of the environment) |

Run ids are `<editor>-<student>-r<replicate>`, with `q06` = Qwen3-0.6B and `q17` = Qwen3-1.7B. Pilot runs made before the editor sandbox
was isolated are not included (see the lab notebook). Runs still in progress at build time are not included either.

## How to reproduce

**Hardware.** One 24 GB NVIDIA GPU (we used an RTX 3090 on WSL2), a recent Linux or WSL2 install, 16+ GB RAM, about 20 GB of disk.
Editors run through the Claude Code CLI and need a Claude subscription or API access; the controls and the repetition-penalty arm need no Claude access.

**Setup.**
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt           # exact pins used: requirements-lock.txt
python tests/test_edits.py                # edit-operation tests (needs the GPU; downloads Qwen3-0.6B on first use)
python scripts/sanity_oracle.py           # BFCL reference answers should score 200/200 under our scorer
```

**Baselines** (unedited models, every split, greedy; the test split also sampled with seeds 1, 2, 3). About 1.5 GPU-hours:
```bash
bash scripts/baseline.sh
```

**One run.** Put one job in a new file, for example `scripts/jobs-one.json`:
```json
[{"id": "sonnet-q06-r1", "student": "Qwen/Qwen3-0.6B", "editor": "claude-sonnet-5-5", "budget": 20, "seed": 1, "stop_on_fail": false}]
```
then `python scripts/orchestrate.py scripts/jobs-one.json`. Use `"editor": "climb"` or `"random"` for the controls (no Claude needed), or the
repetition-penalty job format in `scripts/jobs-main.json`. The orchestrator starts `scripts/edit_server.py`, scores the unedited model for free,
runs the editor (a Claude model through `claude -p` in a temporary sandbox that can only run `./edtool`, or a control), restores the best dev state,
and evaluates it on the hidden test split. Editors are launched through `~/.local/bin/claude`; edit `CLAUDE` in `scripts/orchestrate.py` if yours is elsewhere.
Create a file named `STOP` in the repo root to stop cleanly after the current job.

**The full queue** (what produced the paper): `python scripts/orchestrate.py scripts/jobs-main.json`. Finished ids are recorded in
`orchestrator_state.json`; jobs run one at a time on the GPU. Running two at once gave only about 1.08x throughput.

**Analysis** (re-runnable, read-only on `runs/` and `results/`; writes `analysis/out/`):
```bash
python analysis/analyze.py
```
It recomputes every summary from the per-task files, checks them against the stored summaries, and prints any inconsistency it finds.

**Paper.** `bash docs/paper/build.sh` builds `docs/paper/paper.pdf` with pandoc 3.1 and the [tectonic](https://tectonic-typesetting.github.io/) LaTeX engine (no TeX Live needed).

## Time and cost per run

A 0.6B development evaluation takes about 4 minutes and a 1.7B one about 6 (the harness re-processes the whole conversation at every tool step).
A 20-evaluation editing run takes about 1.5 to 3.5 hours; the test evaluation (greedy plus three sampled passes) adds 40 to 60 minutes
when edits were kept (when none were kept, the unedited model's test results are reused, which is exact because evaluation is bit-deterministic).
Mean GPU minutes and mean editor cost are in the table above and in `analysis/out/by_editor.csv`. Editor cost at API rates, from Claude Code's
reported `total_cost_usd`, ranged from about $0.03 (Haiku) to about $10 (Fable on 0.6B); the controls and the settings arm cost nothing in Claude usage.

## How to extend it

- **Bigger students.** Pass the model id to `scripts/eval.py --model ...` and to the job's `student` field, add its base paths to `BASE` in `scripts/orchestrate.py`, run `scripts/baseline.sh` for it, then queue jobs. Larger models need more memory and longer evaluations.
- **More replicates.** Append jobs with new seeds (`-r3`, `"seed": 3`) to a jobs file; the orchestrator re-reads it before every job. `analysis/analyze.py` picks up new run directories that are listed in the jobs file.
- **Stronger controls.** `scripts/control_editor.py` holds the random and hill-climber controls (a fixed proposal distribution over four operations). Better evolution strategies, a LoRA fine-tune reference, or a tuned proposal distribution slot in as new `--mode` values.
- **Other editors.** Any model the Claude Code CLI can run works by changing `"editor"` in the job. Other vendors' models need an equivalent agent loop that can run only `./edtool`; keep the brief, tool, budget and resume message identical across editors (see the fairness notes in the lab notebook).
- **Other tasks and harnesses.** `we/bfcl.py` and `we/harness.py` define the task, split and scorer. Changing them means rerunning the baselines.

## License

Code (`we/`, `scripts/`, `editor/`, `tests/`, `analysis/*.py`): MIT, see [`LICENSE`](LICENSE).
Data, transcripts, results, analysis outputs and the paper: CC BY 4.0, see [`LICENSE-DATA`](LICENSE-DATA).
Benchmark task text embedded in the per-task result files comes from BFCL and keeps its upstream license; the students are Qwen3 models (see their model cards).

## How to cite

Hornik, S. and Claude (Anthropic) (2026). *Can Claude Models Edit a Small Model's Weights? A Controlled Comparison of Four Editor Tiers on Multi-Turn Tool Use*. Zenodo. https://doi.org/10.5281/zenodo.24714840

Shayn Hornik's ORCID iD: [0009-0006-2129-9939](https://orcid.org/0009-0006-2129-9939).

```bibtex
@misc{hornik2026weighteditors,
  author = {Hornik, Shayn and {Claude (Anthropic)}},
  title  = {Can Claude Models Edit a Small Model's Weights? A Controlled Comparison of Four Editor Tiers on Multi-Turn Tool Use},
  year   = {2026},
  publisher = {Zenodo},
  doi    = {10.5281/zenodo.24714840}
}
```
