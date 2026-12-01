"""Non-Claude controls, run against the same edit server, budget and edit operations as the Claude editors.

  random : each proposal is a fresh random set of 1-3 edits on the base model; the best by dev is kept.
  climb  : a (1+1) evolution strategy: add one random edit; keep it if dev improves, otherwise revert it.
"""
import argparse, json, random, urllib.request

LAYERS_FALLBACK = 28
TOKENS = ["<tool_call>", "</tool_call>", "{", "}", '"', "\n", " I", " The", " Sorry", "name", "arguments"]


def call(url, token, op, args=None):
    req = urllib.request.Request(url, data=json.dumps({"op": op, "args": args or {}}).encode(),
                                 headers={"X-Token": token, "Content-Type": "application/json"})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=3600).read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read())


def random_edit(rng, d):
    L = rng.randrange(d["layers"])
    op = rng.choice(["scale_mlp_neurons", "scale_attn_heads", "scale_norm", "token_logit_shift"])
    if op == "scale_mlp_neurons":
        return op, {"layer": L, "neurons": rng.sample(range(d["mlp_width"]), rng.choice([1, 4, 16, 64])),
                    "factor": rng.choice([0.0, 0.5, 1.5, 2.0])}
    if op == "scale_attn_heads":
        return op, {"layer": L, "heads": rng.sample(range(d["attention_heads"]), rng.choice([1, 2])),
                    "factor": rng.choice([0.0, 0.5, 1.5])}
    if op == "scale_norm":
        return op, {"layer": rng.choice([L, "final"]), "which": rng.choice(["input", "post_attention"]),
                    "factor": rng.choice([0.9, 0.95, 1.05, 1.1])}
    return op, {"token": rng.choice(TOKENS), "delta": rng.choice([-2, -1, -0.5, 0.5, 1, 2])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--token", required=True)
    ap.add_argument("--mode", choices=["random", "climb"], required=True); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    d = call(a.url, a.token, "describe")
    while True:
        st = call(a.url, a.token, "status")
        if st["budget"] - st["budget_used"] < 1:
            break
        if a.mode == "random":
            for e in call(a.url, a.token, "active"):
                call(a.url, a.token, "revert", {"id": e["id"]})
            ids = []
            for _ in range(rng.choice([1, 2, 3])):
                op, args = random_edit(rng, d)
                r = call(a.url, a.token, "apply", {"op": op, "args": args})
                if "id" in r: ids.append(r["id"])
            out = call(a.url, a.token, "eval")
        else:
            op, args = random_edit(rng, d)
            r = call(a.url, a.token, "apply", {"op": op, "args": args})
            out = call(a.url, a.token, "eval")
            if "id" in r and not out.get("new_best"):
                call(a.url, a.token, "revert", {"id": r["id"]})
        print(json.dumps({k: out.get(k) for k in ("accuracy", "turn_credit", "new_best", "budget_left", "error")}), flush=True)
        if "error" in out:
            break
    print(json.dumps(call(a.url, a.token, "finish")), flush=True)


if __name__ == "__main__":
    main()
