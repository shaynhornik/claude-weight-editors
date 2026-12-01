"""The fixed agent harness.

One loop for every model and every arm of the experiment:
  for each user turn: the model answers; any <tool_call> blocks are executed against BFCL's simulated APIs
  and the results returned as tool messages; repeat until the model answers without a tool call or the
  per-turn step limit is reached. Scoring is BFCL's own state-and-response checker.
Generation is batched across episodes for speed; each episode's state is isolated by a unique run tag.
"""
import itertools
import json
import re
import time

import torch
from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import execute_multi_turn_func_call

from .bfcl import tools_for

TOOL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_tag = itertools.count()


def parse_calls(text):
    """Return (calls, n_bad): calls as dicts {'name', 'arguments'}; n_bad = tool_call blocks that weren't valid JSON."""
    calls, bad = [], 0
    for m in TOOL_RE.findall(text):
        try:
            c = json.loads(m)
            if isinstance(c, dict) and isinstance(c.get("name"), str):
                args = c.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                calls.append({"name": c["name"], "arguments": args if isinstance(args, dict) else {}})
            else:
                bad += 1
        except Exception:
            bad += 1
    return calls, bad


def to_python(call):
    return f"{call['name']}({', '.join(f'{k}={v!r}' for k, v in call['arguments'].items())})"


class Episode:
    def __init__(self, entry, run_tag):
        self.e = entry
        self.tag = run_tag
        self.tools = tools_for(entry)
        self.messages = []
        self.turn = -1
        self.step = 0
        self.decoded = []          # [turn][step][python call strings]
        self.stats = {"steps": 0, "calls": 0, "bad_json": 0, "step_limit_hits": 0, "gen_tokens": 0,
                      "repeat_calls": 0, "exec_errors": 0}
        self.done = False
        self._last_calls = None
        self.next_turn()

    def next_turn(self):
        self.turn += 1
        if self.turn >= len(self.e["question"]):
            self.done = True
            return
        self.messages.extend(self.e["question"][self.turn])
        self.decoded.append([])
        self.step = 0


def _cleanup(tag):
    g = vars(multi_turn_utils)
    for k in [k for k in g if k.startswith(tag)]:
        del g[k]


def score(decoded, entry, tag, upto=None):
    """BFCL's checker on the first `upto` turns (all by default)."""
    gt = entry["ground_truth"][:upto] if upto else entry["ground_truth"]
    t = f"{tag}_k{upto or 'all'}"
    try:
        r = multi_turn_checker(decoded[: len(gt)], gt, entry, "multi_turn_base", t)
    except Exception as ex:  # a checker crash counts as a failure, and is recorded
        r = {"valid": False, "error_type": "checker_exception", "error_message": str(ex)[:300]}
    _cleanup(t)
    r["turns"] = len(gt)
    return r


def turns_passed(decoded, entry, tag):
    """Partial credit: how many turns, from the start, the model completes correctly before its first failure."""
    n = 0
    for k in range(1, len(entry["ground_truth"]) + 1):
        if not score(decoded, entry, tag, upto=k).get("valid"):
            break
        n = k
    return n


class Harness:
    def __init__(self, model, tok, max_steps=10, max_new_tokens=256, token_budget=48000, max_batch=32, gen_kwargs=None):
        self.model, self.tok = model, tok
        self.max_steps, self.max_new = max_steps, max_new_tokens
        self.token_budget, self.max_batch = token_budget, max_batch
        self.gen_kwargs = gen_kwargs or {}
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

    def _prompt(self, ep):
        return self.tok.apply_chat_template(ep.messages, tools=ep.tools, add_generation_prompt=True,
                                            tokenize=False, enable_thinking=False)

    @torch.no_grad()
    def _generate(self, prompts, sample=False, seed=0, temperature=0.7):
        enc = [self.tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
        order = sorted(range(len(prompts)), key=lambda i: len(enc[i]))
        outs = [None] * len(prompts)
        i = 0
        while i < len(order):
            batch = [order[i]]
            longest = len(enc[order[i]])
            while i + len(batch) < len(order) and len(batch) < self.max_batch:
                nxt = order[i + len(batch)]
                if (len(batch) + 1) * (max(longest, len(enc[nxt])) + self.max_new) > self.token_budget:
                    break
                batch.append(nxt); longest = max(longest, len(enc[nxt]))
            x = self.tok.pad({"input_ids": [enc[j] for j in batch]}, return_tensors="pt").to(self.model.device)
            kw = dict(max_new_tokens=self.max_new, pad_token_id=self.tok.pad_token_id, **self.gen_kwargs)
            if sample:
                torch.manual_seed(seed + i)
                kw.update(do_sample=True, temperature=temperature, top_p=0.95)
            else:
                kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            y = self.model.generate(**x, **kw)[:, x["input_ids"].shape[1]:]
            for j, row in zip(batch, y):
                n = int((row != self.tok.pad_token_id).sum())
                outs[j] = (self.tok.decode(row, skip_special_tokens=True), n)
            i += len(batch)
        return outs

    def run(self, entries, sample=False, seed=0, label="run"):
        t0 = time.time()
        base = f"we{next(_tag)}x{label}"
        eps = [Episode(e, f"{base}_{k}") for k, e in enumerate(entries)]
        rounds = 0
        while True:
            active = [ep for ep in eps if not ep.done]
            if not active:
                break
            rounds += 1
            gens = self._generate([self._prompt(ep) for ep in active], sample, seed + rounds * 1000)
            for ep, (text, ntok) in zip(active, gens):
                ep.stats["gen_tokens"] += ntok
                ep.stats["steps"] += 1
                calls, bad = parse_calls(text)
                ep.stats["bad_json"] += bad
                if not calls:
                    ep.messages.append({"role": "assistant", "content": text})
                    ep.next_turn()
                    continue
                strs = [to_python(c) for c in calls]
                if strs == ep._last_calls:
                    ep.stats["repeat_calls"] += 1
                ep._last_calls = strs
                ep.decoded[ep.turn].append(strs)
                ep.stats["calls"] += len(strs)
                results, _ = execute_multi_turn_func_call(strs, ep.e["initial_config"], ep.e["involved_classes"],
                                                          ep.tag, ep.e["id"])
                ep.stats["exec_errors"] += sum(1 for r in results if str(r).startswith("Error during execution"))
                ep.messages.append({"role": "assistant", "content": "",
                                    "tool_calls": [{"type": "function", "function": c} for c in calls]})
                for r in results:
                    ep.messages.append({"role": "tool", "content": str(r)[:4000]})
                ep.step += 1
                if ep.step >= self.max_steps:
                    ep.stats["step_limit_hits"] += 1
                    ep.next_turn()
        results = []
        for ep in eps:
            chk = score(ep.decoded, ep.e, ep.tag)
            passed = chk["turns"] if chk.get("valid") else turns_passed(ep.decoded, ep.e, ep.tag)
            results.append({"id": ep.e["id"], "valid": bool(chk.get("valid")), "error_type": chk.get("error_type"),
                            "turns_passed": passed, "turns": len(ep.e["ground_truth"]), **ep.stats, "decoded": ep.decoded})
        return results, {"seconds": round(time.time() - t0, 1), "rounds": rounds}
