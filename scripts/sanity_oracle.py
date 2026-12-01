"""Scorer sanity check: the reference answers, fed through the same checker, must score 100%."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
from we.bfcl import entries
from we.harness import _cleanup
ok = bad = 0
for i, e in entries().items():
    decoded = [[gt] if gt else [] for gt in e["ground_truth"]]
    tag = f"oracle_{i}"
    r = multi_turn_checker(decoded, e["ground_truth"], e, "multi_turn_base", tag)
    _cleanup(tag)
    ok += bool(r["valid"]); bad += (not r["valid"])
    if not r["valid"]: print(i, r.get("error_type"))
print(f"oracle valid {ok}/{ok+bad}")
