"""Evaluate one model (optionally with an edit file applied) on a split, write per-episode JSONL and a summary.

python scripts/eval.py --model Qwen/Qwen3-0.6B --split dev --out results/base/qwen3-0.6b_dev_greedy
"""
import argparse
import json
import os
import platform
import subprocess
import sys

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from we.bfcl import split  # noqa: E402
from we.harness import Harness  # noqa: E402


def env_info():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(__file__), text=True).strip()
    except Exception:
        commit = None
    return {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0), "commit": commit}


def load(model_id, dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, attn_implementation="sdpa").cuda().eval()
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--seeds", default="0", help="comma list; one full pass per seed")
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--edits", help="final_edits.pt from an editing session; replayed before evaluation")
    ap.add_argument("--repetition-penalty", type=float, default=None, help="settings-only arm")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    model, tok = load(a.model)
    edits_meta = None
    if a.edits:
        from we.edits import Editor
        rec = torch.load(a.edits, weights_only=False)
        assert rec["student"] == a.model, "edit file is for a different student"
        Editor(model, tok).replay(rec["edits"])
        edits_meta = {"file": a.edits, "n_edits": len(rec["edits"]), "best_dev": rec.get("best_dev"), "ops": [e["op"] for e in rec["edits"]]}
    gk = {"repetition_penalty": a.repetition_penalty} if a.repetition_penalty else None
    h = Harness(model, tok, max_steps=a.max_steps, gen_kwargs=gk)
    ents = split(a.split)[: a.limit or None]
    summary = {"model": a.model, "split": a.split, "n": len(ents), "sample": a.sample, "max_steps": a.max_steps,
               "edits": edits_meta, "repetition_penalty": a.repetition_penalty, "env": env_info(), "runs": []}
    with open(a.out + ".jsonl", "w") as f:
        for s in [int(x) for x in a.seeds.split(",")]:
            res, meta = h.run(ents, sample=a.sample, seed=s, label=f"s{s}")
            for r in res:
                f.write(json.dumps({"seed": s, **r}) + "\n")
            acc = sum(r["valid"] for r in res) / len(res)
            partial = sum(r["turns_passed"] / r["turns"] for r in res) / len(res)
            run = {"seed": s, "accuracy": round(acc, 4), "correct": sum(r["valid"] for r in res),
                   "turn_credit": round(partial, 4), **meta,
                   "mean_steps": round(sum(r["steps"] for r in res) / len(res), 2),
                   "step_limit_hits": sum(r["step_limit_hits"] for r in res),
                   "bad_json": sum(r["bad_json"] for r in res), "repeat_calls": sum(r["repeat_calls"] for r in res)}
            summary["runs"].append(run)
            print(json.dumps(run), flush=True)
    json.dump(summary, open(a.out + ".summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
