"""The editing session server. Holds one student model on the GPU; an editor (a Claude model, or a control
algorithm) calls it to inspect the model, edit weights, and measure the effect on the DEV split.

The TEST split is never loaded here. Every call is logged. Dev evaluations are budgeted. At the end of a session
the best dev state is restored and exported for a separate, final test evaluation.

python scripts/edit_server.py --student Qwen/Qwen3-0.6B --run-dir runs/<run_id> --budget 30 --port 8765
"""
import argparse
import collections
import json
import os
import secrets
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.eval import load  # noqa: E402
from we.bfcl import split  # noqa: E402
from we.edits import OPS, Editor  # noqa: E402
from we.harness import Harness, Episode  # noqa: E402

INSPECT = {
    "help": "This list, plus your remaining budget.",
    "describe": "Model architecture: layers, hidden size, heads, MLP width, vocab.",
    "examples": "Training tasks with their reference tool calls. args: n (default 3), offset (default 0)",
    "trace": "Run the current model on one TRAINING task; see its tool calls next to the reference. Costs 0.1 budget. args: id",
    "neurons": "MLP neurons whose activation differs most between two prompt sets (last token). args: pos (list), neg (list), layers (optional list), top (default 20)",
    "prompt": "The exact text the harness feeds the model for a training task's first turn (chat template, tools, no thinking). args: id. Free. Useful as a base for next_tokens(prompt=...).",
    "next_tokens": "Top next tokens the current model would produce. args: prompt (raw text) OR id (training task, first turn, real harness prompt)",
    "eval": "Score the current model on the DEV split (40 tasks). Costs 1 budget. Returns accuracy, turn credit, error types, failure samples.",
    "apply": "Apply one edit. args: op, args (see edit_ops)",
    "revert": "Undo one edit. args: id",
    "active": "List edits currently applied.",
    "status": "Budget used, best dev score so far, active edits.",
}


class Session:
    def __init__(self, a):
        self.a = a
        self.model, self.tok = load(a.student)
        self.ed = Editor(self.model, self.tok)
        self.h = Harness(self.model, self.tok, max_steps=a.max_steps)
        self.dev = split("dev")
        self.train = {e["id"]: e for e in split("train")}
        self.used = 0.0
        self.best = None          # (accuracy, turn_credit, export, eval_no)
        self.evals = 0
        os.makedirs(a.run_dir, exist_ok=True)
        self.log = open(os.path.join(a.run_dir, "calls.jsonl"), "a")
        self.baseline = self.eval(free=True)  # every arm starts from the same free score of the unedited model

    def record(self, op, args, out, secs):
        self.log.write(json.dumps({"t": time.time(), "op": op, "args": args, "out": out, "secs": round(secs, 2),
                                   "budget_used": round(self.used, 2)}, default=str) + "\n")
        self.log.flush()

    def charge(self, x):
        if self.used + x > self.a.budget + 1e-9:
            raise RuntimeError(f"budget exhausted ({self.used:.1f}/{self.a.budget}). Finish by stopping; the best dev state is kept automatically.")
        self.used += x

    # ----- inspection -----
    def describe(self):
        c = self.model.config
        return {"model": self.a.student, "layers": c.num_hidden_layers, "hidden": c.hidden_size,
                "attention_heads": c.num_attention_heads, "kv_heads": c.num_key_value_heads, "head_dim": c.head_dim,
                "mlp_width": c.intermediate_size, "vocab": c.vocab_size, "tied_embeddings": c.tie_word_embeddings,
                "harness": f"Qwen chat template with tools, thinking off, greedy, up to {self.a.max_steps} tool steps per user turn",
                "task": "BFCL v4 multi_turn_base: multi-turn tool use over simulated file system, messaging, trading, travel, vehicle, tickets, math, posting APIs"}

    def examples(self, n=3, offset=0):
        ids = list(self.train)[int(offset): int(offset) + min(int(n), 10)]
        return [{"id": i, "apis": self.train[i]["involved_classes"],
                 "turns": [{"user": t[0]["content"], "reference_calls": g}
                           for t, g in zip(self.train[i]["question"], self.train[i]["ground_truth"])]} for i in ids]

    def trace(self, id):
        if id not in self.train:
            raise ValueError("trace only works on training task ids (see examples)")
        self.charge(0.1)
        r, _ = self.h.run([self.train[id]], label="tr")
        r = r[0]
        return {"id": id, "valid": r["valid"], "error_type": r["error_type"], "turns_passed": r["turns_passed"],
                "turns": [{"user": t[0]["content"][:300], "model_calls": m, "reference_calls": g}
                          for t, m, g in zip(self.train[id]["question"], r["decoded"], self.train[id]["ground_truth"])]}

    @torch.no_grad()
    def neurons(self, pos, neg, layers=None, top=20):
        layers = [int(x) for x in (layers or range(self.model.config.num_hidden_layers))]
        acts = {}
        def mk(L):
            def hook(_m, inp, _o):
                acts.setdefault(L, []).append(inp[0][0, -1].float())
            return hook
        def mean_acts(prompts):
            acts.clear()
            hs = [self.model.model.layers[L].mlp.down_proj.register_forward_hook(mk(L)) for L in layers]
            try:
                for p in prompts:
                    self.model(self.tok(p, return_tensors="pt").input_ids.to(self.model.device))
            finally:
                for h in hs:
                    h.remove()
            return {L: torch.stack(v).mean(0) for L, v in acts.items()}
        A, B = mean_acts(pos), mean_acts(neg)
        rows = []
        for L in layers:
            d = A[L] - B[L]
            vals, idx = d.abs().topk(int(top))
            rows += [{"layer": L, "neuron": int(i), "diff": round(float(d[i]), 4)} for i in idx]
        rows.sort(key=lambda r: -abs(r["diff"]))
        return rows[: int(top)]

    @torch.no_grad()
    def next_tokens(self, prompt=None, id=None):
        if id is not None:
            ep = Episode(self.train[id], "nt")
            prompt = self.h._prompt(ep)
        ids = self.tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(self.model.device)
        p = self.model(ids).logits[0, -1].float().softmax(-1)
        v, i = p.topk(10)
        return [{"token": self.tok.decode([int(t)]), "prob": round(float(x), 4)} for x, t in zip(v, i)]

    # ----- edit + measure -----
    def eval(self, free=False):
        if not free:
            self.charge(1.0)
        self.evals += 1
        res, meta = self.h.run(self.dev, label=f"ev{self.evals}")
        acc = sum(r["valid"] for r in res) / len(res)
        credit = sum(r["turns_passed"] / r["turns"] for r in res) / len(res)
        errs = collections.Counter(r["error_type"] or "ok" for r in res)
        fails = [r for r in res if not r["valid"]][:4]
        score = (round(acc, 4), round(credit, 4))
        improved = self.best is None or score > self.best[:2]
        if improved:
            self.best = (score[0], score[1], self.ed.export(), self.evals)
        with open(os.path.join(self.a.run_dir, "evals.jsonl"), "a") as f:
            f.write(json.dumps({"eval": self.evals, "accuracy": score[0], "turn_credit": score[1], "active": self.ed.active(),
                                "seconds": meta["seconds"], "per_task": [{k: r[k] for k in ("id", "valid", "turns_passed")} for r in res]}) + "\n")
        dev = {e["id"]: e for e in self.dev}
        return {"accuracy": score[0], "turn_credit": score[1], "new_best": improved,
                "best_so_far": {"accuracy": self.best[0], "turn_credit": self.best[1]},
                "error_types": dict(errs), "tool_steps_mean": round(sum(r["steps"] for r in res) / len(res), 2),
                "step_limit_hits": sum(r["step_limit_hits"] for r in res), "bad_json": sum(r["bad_json"] for r in res),
                "failure_samples": [{"id": r["id"], "error_type": r["error_type"], "turns_passed": r["turns_passed"],
                                     "first_failed_turn": {"user": dev[r["id"]]["question"][min(r["turns_passed"], len(r["decoded"]) - 1)][0]["content"][:250],
                                                           "model_calls": r["decoded"][min(r["turns_passed"], len(r["decoded"]) - 1)],
                                                           "reference_calls": dev[r["id"]]["ground_truth"][r["turns_passed"]]}}
                                    for r in fails],
                "budget_left": round(self.a.budget - self.used, 2)}

    def call(self, op, args):
        args = args or {}
        if op == "help":
            return {"inspect": INSPECT, "edit_ops": OPS, "budget": self.a.budget, "budget_left": round(self.a.budget - self.used, 2),
                    "unedited_model_dev_score": {k: self.baseline[k] for k in ("accuracy", "turn_credit", "error_types")}}
        if op == "describe":
            return self.describe()
        if op == "examples":
            return self.examples(**args)
        if op == "trace":
            return self.trace(**args)
        if op == "neurons":
            return self.neurons(**args)
        if op == "next_tokens":
            return self.next_tokens(**args)
        if op == "prompt":
            return {"id": args["id"], "text": self.h._prompt(Episode(self.train[args["id"]], "pr"))}
        if op == "eval":
            return self.eval()
        if op == "apply":
            return self.ed.apply(args["op"], args.get("args", {}))
        if op == "revert":
            return self.ed.revert(args["id"])
        if op == "active":
            return self.ed.active()
        if op == "status":
            return {"budget_used": round(self.used, 2), "budget": self.a.budget, "evals": self.evals,
                    "best": None if not self.best else {"accuracy": self.best[0], "turn_credit": self.best[1], "eval_no": self.best[3]},
                    "active_edits": self.ed.active()}
        raise ValueError(f"unknown op {op}; call help")

    def finish(self):
        """Restore the best dev state and save it for the final test evaluation."""
        self.ed.revert_all()
        best = self.best[2] if self.best else []
        torch.save({"student": self.a.student, "edits": best,
                    "best_dev": None if not self.best else {"accuracy": self.best[0], "turn_credit": self.best[1], "eval_no": self.best[3]},
                    "budget_used": self.used, "evals": self.evals}, os.path.join(self.a.run_dir, "final_edits.pt"))
        return {"saved": True, "n_edits": len(best), "best_dev": self.best[:2] if self.best else None}


def serve(a):
    s = Session(a)
    token = a.token or secrets.token_hex(16)
    open(os.path.join(a.run_dir, "token"), "w").write(token)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def do_POST(self):
            if self.headers.get("X-Token") != token:
                self.send_response(403); self.end_headers(); return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
            op, args = body.get("op"), body.get("args")
            t = time.time()
            try:
                out = s.finish() if op == "finish" else s.call(op, args)
                code = 200
            except Exception as ex:
                out, code = {"error": f"{type(ex).__name__}: {ex}"}, 400
            s.record(op, args, out, time.time() - t)
            data = json.dumps(out, default=str).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
            if op == "finish":
                raise SystemExit

    print(f"READY port={a.port}", flush=True)
    try:
        HTTPServer((a.host, a.port), H).serve_forever()
    except SystemExit:
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--budget", type=float, default=30)
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token")
    serve(ap.parse_args())
