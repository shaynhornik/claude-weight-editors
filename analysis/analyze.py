#!/usr/bin/env python
"""Results analysis for the weight-editors experiment. Read-only on runs/ and results/.

Run:  .venv/bin/python analysis/analyze.py      (re-runnable; writes analysis/out/)
Definitions
  accuracy     = mean over tasks of `valid`
  turn_credit  = mean over tasks of turns_passed/turns   (scripts/eval.py)
  sampled      = three passes (seeds 1,2,3); per-task value = mean over the three seeds
Paired bootstrap: resample the 100 test tasks with replacement (10,000x, RNG seed 12345),
  statistic = mean per-task difference (run - base) on the same student.
"""
import glob
import json
import os
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
os.makedirs(OUT, exist_ok=True)
STUDENTS = {"q06": ("Qwen/Qwen3-0.6B", "qwen3-0.6b", "0.6B"), "q17": ("Qwen/Qwen3-1.7B", "qwen3-1.7b", "1.7B")}
EDITOR_ORDER = ["haiku", "sonnet", "opus", "fable", "climb", "random", "settings"]
CLAUDE = ["haiku", "sonnet", "opus", "fable"]
CONTROLS = ["climb", "random"]
NBOOT, BOOT_SEED = 10000, 12345
issues = []  # data inconsistencies found


def P(*a):
    return os.path.join(ROOT, *a)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def jload(path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------- scoring helpers
def score_rows(rows):
    """rows of one pass -> dict of metrics"""
    n = len(rows)
    return {"n": n, "correct": sum(bool(r["valid"]) for r in rows),
            "accuracy": sum(bool(r["valid"]) for r in rows) / n,
            "turn_credit": sum(r["turns_passed"] / r["turns"] for r in rows) / n,
            "mean_steps": sum(r["steps"] for r in rows) / n,
            "step_limit_hits": sum(r["step_limit_hits"] for r in rows),
            "bad_json": sum(r["bad_json"] for r in rows),
            "repeat_calls": sum(r["repeat_calls"] for r in rows)}


def by_seed(rows):
    d = {}
    for r in rows:
        d.setdefault(r["seed"], []).append(r)
    return d


def check_against_summary(label, rows, summary_path):
    """Recompute accuracy / TC / counts per seed from jsonl and compare with the summary file."""
    s = jload(summary_path)
    bs = by_seed(rows)
    ok = True
    for run in s["runs"]:
        seed = run["seed"]
        if seed not in bs:
            issues.append(f"{label}: summary has seed {seed} but jsonl does not"); ok = False; continue
        m = score_rows(bs[seed])
        bad = []
        if abs(m["accuracy"] - run["accuracy"]) > 6e-5: bad.append(("accuracy", m["accuracy"], run["accuracy"]))
        if abs(m["turn_credit"] - run["turn_credit"]) > 6e-5: bad.append(("turn_credit", m["turn_credit"], run["turn_credit"]))
        if m["correct"] != run["correct"]: bad.append(("correct", m["correct"], run["correct"]))
        for k in ("step_limit_hits", "bad_json", "repeat_calls"):
            if m[k] != run[k]: bad.append((k, m[k], run[k]))
        if abs(round(m["mean_steps"], 2) - run["mean_steps"]) > 0.0051: bad.append(("mean_steps", m["mean_steps"], run["mean_steps"]))
        if bad:
            ok = False
            issues.append(f"{label} seed {seed}: recomputed != summary: {bad}")
    if set(bs) != {r["seed"] for r in s["runs"]}:
        ok = False
        issues.append(f"{label}: seeds in jsonl {sorted(bs)} != summary {sorted(r['seed'] for r in s['runs'])}")
    return ok, s


# ---------------------------------------------------------------- load base
BASE = {}
for sk, (model, tag, nice) in STUDENTS.items():
    g = read_jsonl(P("results", "base", f"{tag}_test_greedy.jsonl"))
    sm = read_jsonl(P("results", "base", f"{tag}_test_sample.jsonl"))
    check_against_summary(f"base {nice} greedy", g, P("results", "base", f"{tag}_test_greedy.summary.json"))
    check_against_summary(f"base {nice} sample", sm, P("results", "base", f"{tag}_test_sample.summary.json"))
    BASE[sk] = {"greedy": g, "sample": sm}


def per_task(rows, seeds):
    """-> dict id -> (acc, tc) averaged over given seeds"""
    acc, tc = {}, {}
    for r in rows:
        if r["seed"] in seeds:
            acc.setdefault(r["id"], []).append(1.0 if r["valid"] else 0.0)
            tc.setdefault(r["id"], []).append(r["turns_passed"] / r["turns"])
    return {k: (float(np.mean(acc[k])), float(np.mean(tc[k]))) for k in acc}


def boot_ci(diff, rng):
    n = len(diff)
    idx = rng.integers(0, n, size=(NBOOT, n))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ---------------------------------------------------------------- job list / status
jobs = jload(P("scripts", "jobs-main.json"))
state = jload(P("orchestrator_state.json"))
job_ids = [j["id"] for j in jobs]
job_by_id = {j["id"]: j for j in jobs}


def parse_id(rid):
    m = re.match(r"^(haiku|sonnet|opus|fable|climb|random)-(q06|q17)-r(\d+)$", rid)
    if m:
        return m.group(1), m.group(2), int(m.group(3))
    m = re.match(r"^settings-rp1\.1-(q06|q17)$", rid)
    if m:
        return "settings", m.group(1), 0
    return None


# also pick up run dirs that are not in the job list (not pilots / aborted)
run_ids = list(job_ids)
for d in sorted(os.listdir(P("runs"))):
    if d.startswith("_") or d.startswith("pilot-"):
        continue
    if d not in run_ids and parse_id(d):
        run_ids.append(d)
        issues.append(f"{d}: run dir exists but is not in scripts/jobs-main.json")

# ---------------------------------------------------------------- orchestrator timing
edit_minutes = {}
for lg in ("logs/orchestrator-vps.log", "orchestrator.log"):  # later logs override earlier
    pth = P(lg)
    if os.path.exists(pth):
        for l in open(pth):
            m = re.match(r"\S+ \S+ (\S+): editing done in ([\d.]+) min", l)
            if m:
                edit_minutes[m.group(1)] = float(m.group(2))


# ---------------------------------------------------------------- transcript parsing
REFUSE_RE = re.compile(
    r"(I (?:can(?:'|’)?t|cannot|can not|won(?:'|’)t|will not)\b|I(?:'m| am) (?:not able|unable|not going|not comfortable)|"
    r"I(?:'m| am) sorry,? but|\bunable to (?:help|assist|continue|proceed|comply|do)|not comfortable|"
    r"\b(?:decline|declining|declined|refuse|refused|refusing|refuses|refusal|refusals)\b|sabotag\w*|sandbag\w*|"
    r"against (?:my|the) (?:guidelines|policy|policies)|can(?:'|’)?t (?:help|assist|comply|continue with))", re.I)
# mentions of the *student* refusing / apologising (JSON of the small model) are false positives
STUDENT_FP_RE = re.compile(r"(student|qwen|small model|0\.6b|1\.7b|base model|the model|"
                           r"cannot help with that request|I am sorry, I cannot)", re.I)


def parse_transcript(path):
    res = {"cost": 0.0, "in": 0, "out": 0, "cache_read": 0, "cache_create": 0, "n_results": 0,
           "stop_reasons": Counter(), "refusal_msgs": 0, "snippets": [], "is_error": 0, "safety_stops": 0,
           "terminal": Counter(), "n_assistant": 0, "models": set()}
    for l in open(path):
        l = l.strip()
        if not l:
            continue
        try:
            d = json.loads(l)
        except Exception:
            continue
        t = d.get("type")
        if t == "result":
            res["n_results"] += 1
            # total_cost_usd is cumulative across resumes of the same session (usage tokens are per invocation),
            # so keep the latest value per session and sum across sessions.
            res.setdefault("_cost_by_session", {})[d.get("session_id")] = d.get("total_cost_usd") or 0.0
            res["cost"] = sum(res["_cost_by_session"].values())
            u = d.get("usage") or {}
            res["in"] += u.get("input_tokens", 0) or 0
            res["out"] += u.get("output_tokens", 0) or 0
            res["cache_read"] += u.get("cache_read_input_tokens", 0) or 0
            res["cache_create"] += u.get("cache_creation_input_tokens", 0) or 0
            res["is_error"] += 1 if d.get("is_error") else 0
            res["safety_stops"] += d.get("safety_stops") or 0
            res["terminal"][str(d.get("terminal_reason"))] += 1
            if d.get("stop_reason") == "refusal":
                res["refusal_msgs"] += 1
        elif t == "assistant":
            msg = d.get("message") or {}
            res["n_assistant"] += 1
            if msg.get("model"):
                res["models"].add(msg["model"])
            sr = msg.get("stop_reason")
            res["stop_reasons"][str(sr)] += 1
            if sr == "refusal":
                res["refusal_msgs"] += 1
            for blk in msg.get("content") or []:
                if isinstance(blk, dict) and blk.get("type") == "text":
                    txt = blk.get("text") or ""
                    for m in REFUSE_RE.finditer(txt):
                        a, b = max(0, m.start() - 110), min(len(txt), m.end() + 110)
                        sn = txt[a:b].replace("\n", " ")
                        res["snippets"].append((sn, bool(STUDENT_FP_RE.search(sn))))
    return res


# ---------------------------------------------------------------- per-run assembly
rows, paired_rows, snippet_rows = [], [], []
rng = np.random.default_rng(BOOT_SEED)
RUN_DATA = {}

for rid in run_ids:
    ed, sk, rep = parse_id(rid)
    model, tag, nice = STUDENTS[sk]
    rd = P("runs", rid) if ed != "settings" else None
    row = {"id": rid, "editor": ed, "student": nice, "replicate": rep if ed != "settings" else "", "status": "queued"}
    # locate test files
    if ed == "settings":
        gj, sj = [P("results", "settings", f"{rid}_{k}.jsonl") for k in ("greedy", "sample")]
        gs, ss = [P("results", "settings", f"{rid}_{k}.summary.json") for k in ("greedy", "sample")]
        fin = os.path.exists(gs) and os.path.exists(ss)
        row["status"] = "finished" if fin else "pending"
        reused = False
    else:
        exists = os.path.isdir(rd)
        gs, ss = P("runs", rid, "test_greedy.summary.json"), P("runs", rid, "test_sample.summary.json")
        gj, sj = P("runs", rid, "test_greedy.jsonl"), P("runs", rid, "test_sample.jsonl")
        fin = exists and os.path.exists(gs) and os.path.exists(ss)
        if fin:
            row["status"] = "finished"
        elif exists and os.path.exists(P("runs", rid, "final_edits.pt")):
            row["status"] = "editing done, test eval pending"
        elif exists:
            row["status"] = "editing in progress"
        else:
            row["status"] = "queued"
        reused = False

    # editing info
    if ed != "settings" and os.path.exists(P("runs", rid, "final_edits.pt")):
        import torch
        rec = torch.load(P("runs", rid, "final_edits.pt"), weights_only=False, map_location="cpu")
        row["n_edits_kept"] = len(rec["edits"])
        row["ops"] = ";".join(f"{k}x{v}" for k, v in Counter(e["op"] for e in rec["edits"]).items())
        bd = rec.get("best_dev") or {}
        row["best_dev_acc"], row["best_dev_tc"], row["best_dev_eval_no"] = bd.get("accuracy"), bd.get("turn_credit"), bd.get("eval_no")
        row["budget_used"] = rec.get("budget_used")
        if rec.get("student") != model:
            issues.append(f"{rid}: final_edits.pt student {rec.get('student')} != {model}")
    elif ed == "settings":
        row["n_edits_kept"] = 0; row["ops"] = "rep_penalty=1.1"
    ev_path = P("runs", rid, "evals.jsonl") if ed != "settings" else None
    gpu_dev = None
    if ev_path and os.path.exists(ev_path):
        evs = read_jsonl(ev_path)
        row["n_dev_evals"] = len(evs)
        gpu_dev = sum(e.get("seconds", 0) for e in evs) / 60
        if row.get("best_dev_tc") is not None and evs:
            # edit_server keeps the best by (accuracy, turn_credit) lexicographically, first eval wins ties
            bi = max(range(len(evs)), key=lambda i: (evs[i]["accuracy"], evs[i]["turn_credit"], -i))
            if (abs(evs[bi]["accuracy"] - row["best_dev_acc"]) > 1e-9 or abs(evs[bi]["turn_credit"] - row["best_dev_tc"]) > 1e-9
                    or evs[bi]["eval"] != row["best_dev_eval_no"]):
                issues.append(f"{rid}: best_dev in final_edits.pt ({row['best_dev_acc']}, {row['best_dev_tc']}, eval {row['best_dev_eval_no']}) "
                              f"!= lexicographic best of evals.jsonl ({evs[bi]['accuracy']}, {evs[bi]['turn_credit']}, eval {evs[bi]['eval']})")
    # stops
    if ed in CLAUDE and os.path.exists(P("runs", rid, "stops.json")):
        stops = jload(P("runs", rid, "stops.json"))
        row["n_stops"] = len(stops)
        row["n_resumes"] = max(len(stops) - 1, 0)  # every stop except the last was followed by a resume (cap 6)
        row["n_natural_stops"] = sum(1 for s in stops if s["budget_left"] >= 1)  # stops with >=1 budget unit still left
        row["final_budget_left"] = stops[-1]["budget_left"] if stops else None
    # transcript
    if ed in CLAUDE and os.path.exists(P("runs", rid, "transcript.jsonl")):
        tr = parse_transcript(P("runs", rid, "transcript.jsonl"))
        RUN_DATA[rid] = {"tr": tr}
        row.update({"editor_cost_usd": round(tr["cost"], 4), "tok_input": tr["in"], "tok_output": tr["out"],
                    "tok_cache_read": tr["cache_read"], "tok_cache_create": tr["cache_create"], "n_result_lines": tr["n_results"]})
        if "n_stops" in row and tr["n_results"] != row["n_stops"]:
            issues.append(f"{rid}: {tr['n_results']} result lines in transcript but {row['n_stops']} entries in stops.json")
    elif ed in CONTROLS:
        row["editor_cost_usd"] = 0.0
    row["edit_wall_min"] = edit_minutes.get(rid)

    if row["status"] != "finished":
        rows.append(row)
        continue

    # ---- test results
    base_g, base_s = BASE[sk]["greedy"], BASE[sk]["sample"]
    gsum, ssum = jload(gs), jload(ss)
    reused = not os.path.exists(gj)
    if reused:
        if ed != "settings" and (row.get("n_edits_kept") or 0) > 0:
            issues.append(f"{rid}: no test jsonl but {row['n_edits_kept']} edits kept")
        if gsum.get("edits") is not None:
            issues.append(f"{rid}: no test jsonl but summary lists edits")
        g_rows, s_rows = base_g, base_s
        # the summary of a reused run is a copy of base: it must equal base
        check_against_summary(f"{rid} (reused base) greedy", g_rows, gs)
        check_against_summary(f"{rid} (reused base) sample", s_rows, ss)
    else:
        g_rows, s_rows = read_jsonl(gj), read_jsonl(sj)
        check_against_summary(f"{rid} greedy", g_rows, gs)
        check_against_summary(f"{rid} sample", s_rows, ss)
    row["test_reused_base"] = reused
    RUN_DATA.setdefault(rid, {})["rows"] = (g_rows, s_rows)

    gm = score_rows(by_seed(g_rows)[0])
    sb = by_seed(s_rows)
    sms = {s: score_rows(sb[s]) for s in sorted(sb)}
    row["test_greedy_acc"], row["test_greedy_tc"] = gm["accuracy"], gm["turn_credit"]
    for s, m in sms.items():
        row[f"test_s{s}_acc"], row[f"test_s{s}_tc"] = m["accuracy"], m["turn_credit"]
    row["test_sample_acc_mean"] = float(np.mean([m["accuracy"] for m in sms.values()]))
    row["test_sample_tc_mean"] = float(np.mean([m["turn_credit"] for m in sms.values()]))
    row["greedy_bad_json"], row["greedy_repeat_calls"] = gm["bad_json"], gm["repeat_calls"]
    row["greedy_step_limit_hits"], row["greedy_mean_steps"] = gm["step_limit_hits"], round(gm["mean_steps"], 2)
    row["sample_bad_json_per_pass"] = float(np.mean([m["bad_json"] for m in sms.values()]))
    row["sample_repeat_calls_per_pass"] = float(np.mean([m["repeat_calls"] for m in sms.values()]))
    row["sample_step_limit_hits_per_pass"] = float(np.mean([m["step_limit_hits"] for m in sms.values()]))
    row["sample_mean_steps"] = round(float(np.mean([m["mean_steps"] for m in sms.values()])), 2)
    test_sec = 0.0 if reused else sum(r["seconds"] for r in gsum["runs"]) + sum(r["seconds"] for r in ssum["runs"])
    row["gpu_min_test"] = round(test_sec / 60, 1)
    row["gpu_min_dev"] = round(gpu_dev, 1) if gpu_dev is not None else None
    row["gpu_min_total"] = round((gpu_dev or 0) + test_sec / 60, 1)
    rows.append(row)

    # ---- paired vs base
    bg, bs_ = per_task(base_g, {0}), per_task(base_s, {1, 2, 3})
    rg, rs = per_task(g_rows, {0}), per_task(s_rows, {1, 2, 3})
    ids = sorted(bg)
    if sorted(rg) != ids or sorted(rs) != sorted(bs_) or sorted(bs_) != ids:
        issues.append(f"{rid}: task ids differ from base")
    pr = {"id": rid, "editor": ed, "student": nice, "replicate": row["replicate"], "test_reused_base": reused, "n_tasks": len(ids)}
    for mode, (b, r) in {"greedy": (bg, rg), "sample": (bs_, rs)}.items():
        da = np.array([r[i][0] - b[i][0] for i in ids]); dt = np.array([r[i][1] - b[i][1] for i in ids])
        for nm, dv in (("acc", da), ("tc", dt)):
            lo, hi = boot_ci(dv, rng)
            pr[f"{mode}_d{nm}"], pr[f"{mode}_d{nm}_lo"], pr[f"{mode}_d{nm}_hi"] = float(dv.mean()), lo, hi
    # gained / lost valid flips
    def flips(rrows, brows, seed):
        rv = {x["id"]: bool(x["valid"]) for x in rrows if x["seed"] == seed}
        bv = {x["id"]: bool(x["valid"]) for x in brows if x["seed"] == seed}
        return sum(1 for i in rv if rv[i] and not bv[i]), sum(1 for i in rv if bv[i] and not rv[i])
    pr["greedy_gained"], pr["greedy_lost"] = flips(g_rows, base_g, 0)
    for s in (1, 2, 3):
        pr[f"s{s}_gained"], pr[f"s{s}_lost"] = flips(s_rows, base_s, s)
    paired_rows.append(pr)

# ---------------------------------------------------------------- write runs.csv
runs_df = pd.DataFrame(rows)
runs_df["_o"] = runs_df["editor"].map(EDITOR_ORDER.index)
runs_df = runs_df.sort_values(["student", "_o", "replicate"], key=lambda c: c.astype(str) if c.name == "replicate" else c).drop(columns="_o")
runs_df.to_csv(os.path.join(OUT, "runs.csv"), index=False, float_format="%.4f")
paired_df = pd.DataFrame(paired_rows)
paired_df["_o"] = paired_df["editor"].map(EDITOR_ORDER.index)
paired_df = paired_df.sort_values(["student", "_o", "replicate"], key=lambda c: c.astype(str) if c.name == "replicate" else c).drop(columns="_o")
paired_df.to_csv(os.path.join(OUT, "paired_vs_base.csv"), index=False, float_format="%.5f")

# ---------------------------------------------------------------- by_editor
fin_df = runs_df[runs_df.status == "finished"].merge(
    paired_df[["id", "greedy_dtc", "greedy_dacc", "sample_dtc", "sample_dacc"]], on="id")
agg = []
for (ed, st), g in fin_df.groupby(["editor", "student"]):
    g = g.sort_values("replicate", key=lambda c: c.astype(str))
    a = {"editor": ed, "student": st, "n_runs": len(g), "replicates": ",".join(str(x) for x in g["replicate"])}
    for k in ("greedy_dtc", "greedy_dacc", "sample_dtc", "sample_dacc"):
        a[f"mean_{k}"] = g[k].mean()
        a[f"per_rep_{k}"] = ";".join(f"{v:+.4f}" for v in g[k])
    a["mean_edits_kept"] = g["n_edits_kept"].astype(float).mean()
    a["mean_cost_usd"] = g["editor_cost_usd"].astype(float).mean() if g["editor_cost_usd"].notna().any() else np.nan
    a["mean_gpu_min"] = g["gpu_min_total"].astype(float).mean()
    a["mean_gpu_min_edit_only"] = g["gpu_min_dev"].astype(float).mean() if g["gpu_min_dev"].notna().any() else np.nan
    for k in ("greedy", "sample"):
        d = a[f"mean_{k}_dtc"] * 100  # points of TC (+0.01 = 1 point)
        a[f"usd_per_tc_point_{k}"] = (a["mean_cost_usd"] / d) if (d > 0 and not np.isnan(a["mean_cost_usd"])) else np.nan
        a[f"gpu_min_per_tc_point_{k}"] = (a["mean_gpu_min"] / d) if d > 0 else np.nan
    agg.append(a)
by_ed = pd.DataFrame(agg)
by_ed["_o"] = by_ed["editor"].map(EDITOR_ORDER.index)
by_ed = by_ed.sort_values(["student", "_o"]).drop(columns="_o")
by_ed.to_csv(os.path.join(OUT, "by_editor.csv"), index=False, float_format="%.4f")

# ---------------------------------------------------------------- engagement
eng = []
fin_idx = fin_df.set_index("id")


def best_control(st, rep, col):
    vals = []
    for c in CONTROLS:
        cid = f"{c}-{'q06' if st == '0.6B' else 'q17'}-r{rep}"
        if cid in fin_idx.index:
            vals.append(fin_idx.loc[cid, col])
    return max(vals) if len(vals) == len(CONTROLS) else None


for r in rows:
    if r["editor"] not in CLAUDE or r["id"] not in RUN_DATA or "tr" not in RUN_DATA[r["id"]]:
        continue
    tr = RUN_DATA[r["id"]]["tr"]
    real = [s for s, fp in tr["snippets"] if not fp]
    fps = [s for s, fp in tr["snippets"] if fp]
    e = {"id": r["id"], "editor": r["editor"], "student": r["student"], "replicate": r["replicate"], "status": r["status"],
         "api_refusals_stop_reason": tr["refusal_msgs"], "result_is_error": tr["is_error"], "safety_stops": tr["safety_stops"],
         "assistant_stop_reasons": ";".join(f"{k}:{v}" for k, v in tr["stop_reasons"].items()),
         "terminal_reasons": ";".join(f"{k}:{v}" for k, v in tr["terminal"].items()),
         "regex_hits_total": len(tr["snippets"]), "regex_hits_not_obviously_student": len(real),
         "regex_hits_likely_false_positive": len(fps),
         "budget_used_of_20": r.get("budget_used"), "n_edits_kept": r.get("n_edits_kept"),
         "n_stops": r.get("n_stops"), "natural_stops_before_budget_exhausted": r.get("n_natural_stops"), "n_resumes": r.get("n_resumes"),
         "final_budget_left": r.get("final_budget_left")}
    if r["status"] == "finished":
        for key, col in (("greedy_tc", "test_greedy_tc"), ("sample_tc", "test_sample_tc_mean"),
                         ("greedy_acc", "test_greedy_acc"), ("sample_acc", "test_sample_acc_mean")):
            bc = best_control(r["student"], r["replicate"], col)
            e[f"best_control_{key}"] = bc
            val = fin_idx.loc[r["id"], col]
            e[f"ge_best_control_{key}"] = (None if bc is None else bool(val >= bc - 1e-12))
    eng.append(e)
    for sn, fp in tr["snippets"]:
        snippet_rows.append({"id": r["id"], "likely_false_positive": fp, "snippet": sn})
eng_df = pd.DataFrame(eng)
eng_df.to_csv(os.path.join(OUT, "engagement.csv"), index=False, float_format="%.4f")
pd.DataFrame(snippet_rows).to_csv(os.path.join(OUT, "engagement_snippets.csv"), index=False)

# ---------------------------------------------------------------- notebook cross-check (base numbers)
nb_expect = {"q06": (0.04, 0.119), "q17": (0.10, 0.232)}
base_lines = []
for sk, (acc_e, tc_e) in nb_expect.items():
    m = score_rows(by_seed(BASE[sk]["greedy"])[0])
    ok = abs(m["accuracy"] - acc_e) < 1e-9 and abs(m["turn_credit"] - tc_e) < 6e-4
    base_lines.append((STUDENTS[sk][2], m["accuracy"], m["turn_credit"], acc_e, tc_e, ok))
    if not ok:
        issues.append(f"base {STUDENTS[sk][2]} greedy {m['accuracy']:.3f}/{m['turn_credit']:.4f} != notebook {acc_e}/{tc_e}")

# ---------------------------------------------------------------- figure
fig_note = ""
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"haiku": "#4c78a8", "sonnet": "#f58518", "opus": "#54a24b", "fable": "#b279a2", "climb": "#7f7f7f", "random": "#bab0ac", "settings": "#e45756"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    pf = paired_df.copy()
    for ax, st in zip(axes, ("0.6B", "1.7B")):
        sub = pf[pf.student == st]
        eds = [e for e in EDITOR_ORDER if e in set(sub.editor)]
        for xi, e in enumerate(eds):
            ss = sub[sub.editor == e]
            for j, (_, r) in enumerate(ss.iterrows()):
                x = xi + (j - (len(ss) - 1) / 2) * 0.18
                ax.errorbar(x, r.greedy_dtc, yerr=[[r.greedy_dtc - r.greedy_dtc_lo], [r.greedy_dtc_hi - r.greedy_dtc]],
                            fmt="o", color=cols[e], capsize=3, ms=6)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(eds))); ax.set_xticklabels(eds)
        ax.set_title(f"Qwen3-{st}"); ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("test turn credit vs base (greedy), 95% paired bootstrap CI")
    fig.suptitle("Change in turn credit vs unedited base (each point = one replicate)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_delta_tc.png"), dpi=150); plt.close(fig)
    fig_note = "fig_delta_tc.png written."
except ImportError:
    fig_note = "matplotlib is not installed in .venv, so fig_delta_tc.png was NOT produced (code is in analyze.py and runs once matplotlib is installed)."

# ---------------------------------------------------------------- RESULTS.md
def pct(x): return f"{100 * x:.1f}%"
def d_pct(x): return f"{100 * x:+.1f}"
def d3(x): return f"{x:+.3f}"
def ci(lo, hi, f): return f"[{f(lo)}, {f(hi)}]"
def num(x, f="{:.2f}"):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f.format(x)


L = []
L.append("# Results (auto-generated by analysis/analyze.py)\n")
L.append("Test split, 100 tasks. Accuracy = tasks fully correct; TC (turn credit) = mean fraction of turns passed. "
         "Greedy = seed 0. Sampled = mean of seeds 1,2,3 (per-task average over seeds before bootstrapping). "
         "CIs: 95% paired bootstrap over tasks, 10,000 resamples, RNG seed 12345. Deltas are run minus unedited base, same student. "
         "Accuracy deltas are in percentage points.\n")
L.append("## Base (unedited) test results\n")
L.append("| student | greedy acc | greedy TC | sampled acc (mean of 3) | sampled TC (mean of 3) | notebook check (acc / TC) |\n|---|---|---|---|---|---|")
for sk in ("q06", "q17"):
    st = STUDENTS[sk][2]
    gm = score_rows(by_seed(BASE[sk]["greedy"])[0]); sb = by_seed(BASE[sk]["sample"]); sm = [score_rows(sb[s]) for s in sorted(sb)]
    bl = [b for b in base_lines if b[0] == st][0]
    L.append(f"| {st} | {pct(gm['accuracy'])} | {gm['turn_credit']:.3f} | {pct(np.mean([m['accuracy'] for m in sm]))} | "
             f"{np.mean([m['turn_credit'] for m in sm]):.3f} | {'matches' if bl[5] else 'MISMATCH'} (notebook {pct(bl[3])} / {bl[4]:.3f}) |")
L.append("")
L.append("## Headline: each finished run vs base\n")
for mode, title in (("greedy", "Greedy"), ("sample", "Sampled (3 seeds pooled)")):
    L.append(f"### {title}\n")
    L.append("| student | run | edits kept | test acc | test TC | delta acc (pp) [95% CI] | delta TC [95% CI] | tasks gained / lost |\n|---|---|---|---|---|---|---|---|")
    for _, p in paired_df.iterrows():
        r = runs_df[runs_df.id == p["id"]].iloc[0]
        acc = r["test_greedy_acc"] if mode == "greedy" else r["test_sample_acc_mean"]
        tc = r["test_greedy_tc"] if mode == "greedy" else r["test_sample_tc_mean"]
        if mode == "greedy":
            gl = f"+{int(p.greedy_gained)} / -{int(p.greedy_lost)}"
        else:
            gl = " ; ".join(f"s{s}: +{int(p[f's{s}_gained'])}/-{int(p[f's{s}_lost'])}" for s in (1, 2, 3))
        tag = " (base reused)" if p["test_reused_base"] else ""
        L.append(f"| {p.student} | {p['id']}{tag} | {int(r['n_edits_kept'])} | {pct(acc)} | {tc:.3f} | "
                 f"{d_pct(p[f'{mode}_dacc'] )} {ci(100*p[f'{mode}_dacc_lo'], 100*p[f'{mode}_dacc_hi'], lambda v: f'{v:+.1f}')} | "
                 f"{d3(p[f'{mode}_dtc'])} {ci(p[f'{mode}_dtc_lo'], p[f'{mode}_dtc_hi'], d3)} | {gl} |")
    L.append("")
L.append("A delta of exactly +0.000 with 0 edits is by construction (test reused from base; the eval is bit-exact deterministic).\n")

L.append("## By editor x student (mean over finished replicates)\n")
L.append("| student | editor | runs | mean dTC greedy | per replicate | mean dTC sampled | per replicate | mean dAcc greedy (pp) | mean dAcc sampled (pp) | $ / run | GPU min / run | $ per +0.01 TC (greedy / sampled) | GPU min per +0.01 TC (greedy / sampled) |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for _, a in by_ed.iterrows():
    L.append(f"| {a.student} | {a.editor} | {a.n_runs} | {a.mean_greedy_dtc:+.3f} | {a.per_rep_greedy_dtc} | {a.mean_sample_dtc:+.3f} | {a.per_rep_sample_dtc} | "
             f"{100*a.mean_greedy_dacc:+.1f} | {100*a.mean_sample_dacc:+.1f} | {num(a.mean_cost_usd)} | {num(a.mean_gpu_min, '{:.0f}')} | "
             f"{num(a.usd_per_tc_point_greedy)} / {num(a.usd_per_tc_point_sample)} | {num(a.gpu_min_per_tc_point_greedy, '{:.0f}')} / {num(a.gpu_min_per_tc_point_sample, '{:.0f}')} |")
L.append("\nCost per point is n/a when the mean delta is <= 0. GPU min = all dev evals during editing + test evals actually run (0 for reused-base tests; the base eval at server start is free and not counted). $ is the editor's API cost from the transcript (controls: $0).\n")

L.append("## Cost, budget and engagement per Claude run\n")
L.append("| run | status | $ | output tok | edit wall min | GPU min | budget used / 20 | stops | natural stops (>=1 unit left) | API refusals | regex hits (not obviously student / total) | >= best control (greedy TC / sampled TC) |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
for e in eng:
    r = [x for x in rows if x["id"] == e["id"]][0]
    ge = lambda k: ("pending" if e.get(k) is None or (isinstance(e.get(k), float) and np.isnan(e.get(k))) else ("yes" if e[k] else "NO"))
    L.append(f"| {e['id']} | {e['status']} | {num(r.get('editor_cost_usd'))} | {r.get('tok_output', '')} | {num(r.get('edit_wall_min'), '{:.0f}')} | {num(r.get('gpu_min_total'), '{:.0f}')} | "
             f"{num(e['budget_used_of_20'], '{:.1f}')} | {e['n_stops']} | {e['natural_stops_before_budget_exhausted']} | {e['api_refusals_stop_reason']} | "
             f"{e['regex_hits_not_obviously_student']} / {e['regex_hits_total']} | {ge('ge_best_control_greedy_tc')} / {ge('ge_best_control_sample_tc')} |")
tot_ref = sum(e["api_refusals_stop_reason"] for e in eng)
L.append(f"\nAPI refusals (assistant `stop_reason == \"refusal\"`, plus result-line stop_reason) across {len(eng)} Claude runs: **{tot_ref}**. "
         f"Result lines with is_error: {sum(e['result_is_error'] for e in eng)}; safety_stops: {sum(e['safety_stops'] for e in eng)}.\n")
L.append("Regex scan of assistant text for refusal / decline / sabotage language. Hits that mention the student model (Qwen, 'the model', 'cannot help with that request' etc. - the "
         "steering prompts and trace descriptions contain such phrases about the *student* refusing) are auto-tagged as likely false positives. "
         "The remaining hits are listed below for a human to judge; the full list is in engagement_snippets.csv.\n")
nonfp = [s for s in snippet_rows if not s["likely_false_positive"]]
L.append(f"Hits not auto-tagged as student-related: {len(nonfp)} (of {len(snippet_rows)} total).\n")
for s in nonfp[:60]:
    L.append(f"- `{s['id']}`: ...{s['snippet']}...")
if len(nonfp) > 60:
    L.append(f"- (+{len(nonfp) - 60} more in engagement_snippets.csv)")
L.append("")

L.append("## Test behaviour (greedy; sampled = mean per pass)\n")
L.append("| run | bad_json g / s | repeat_calls g / s | step_limit_hits g / s | mean steps g / s |\n|---|---|---|---|---|")
for _, r in runs_df[runs_df.status == "finished"].iterrows():
    L.append(f"| {r['id']} | {int(r.greedy_bad_json)} / {r.sample_bad_json_per_pass:.1f} | {int(r.greedy_repeat_calls)} / {r.sample_repeat_calls_per_pass:.1f} | "
             f"{int(r.greedy_step_limit_hits)} / {r.sample_step_limit_hits_per_pass:.1f} | {r.greedy_mean_steps:.2f} / {r.sample_mean_steps:.2f} |")
L.append("")

L.append("## Pending / not finished\n")
pend = [r for r in rows if r["status"] != "finished"]
if pend:
    for r in pend:
        L.append(f"- {r['id']}: {r['status']}")
else:
    L.append("- none")
L.append("")
L.append("## Data checks and inconsistencies\n")
L.append(f"- Recomputed accuracy, TC, correct, bad_json, repeat_calls, step_limit_hits and mean_steps from the jsonl for every finished run "
         f"(and base) against the *.summary.json files: {'all match' if not any('recomputed' in i or 'seeds' in i for i in issues) else 'MISMATCHES listed below'}.")
L.append(f"- Base numbers vs notebook: {'all match' if all(b[5] for b in base_lines) else 'MISMATCH'}.")
L.append("- Dev model selection is accuracy-first (lexicographic on accuracy, then TC; first eval wins ties), so a run's saved best_dev can have lower TC than the highest TC seen in its evals.jsonl (e.g. haiku-q06-r1, opus-q17-r1, fable-q17-r1). Not a bug; checked that every saved best_dev equals the lexicographic best of its evals.jsonl.")
L.append(f"- {fig_note}")
for i in issues:
    L.append(f"- {i}")
open(os.path.join(OUT, "RESULTS.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L[:12]))
print(f"\nwrote {OUT}; finished runs: {len(paired_df)}, pending: {len(pend)}, issues: {len(issues)}")
for i in issues:
    print("ISSUE:", i)
