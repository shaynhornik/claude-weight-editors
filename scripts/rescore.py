"""Add turn-level partial credit to result files written before it existed (uses the saved decoded calls)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from we.bfcl import entries
from we.harness import turns_passed
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    for i, r in enumerate(rows):
        if "turns_passed" not in r:
            e = entries()[r["id"]]
            r["turns"] = len(e["ground_truth"])
            r["turns_passed"] = r["turns"] if r["valid"] else turns_passed(r["decoded"], e, f"rs{i}_{r['id']}")
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(path, round(sum(r["turns_passed"] / r["turns"] for r in rows) / len(rows), 4))
