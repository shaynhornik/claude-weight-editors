"""Every edit must change the model, revert to bit-identical weights, and replay identically on a fresh copy."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from we.edits import Editor

M = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(M)
def fresh():
    return AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16).cuda().eval()
ids = tok("List the files and then send a message to Alice.", return_tensors="pt").input_ids.cuda()
@torch.no_grad()
def logits(m): return m(ids).logits.float()

m = fresh(); ed = Editor(m, tok); base = logits(m)
sd0 = {k: v.clone() for k, v in m.state_dict().items()}
cases = [("scale_mlp_neurons", {"layer": 5, "neurons": [1, 2, 300], "factor": 0.0}),
         ("scale_attn_heads", {"layer": 10, "heads": [0, 3], "factor": 1.5}),
         ("scale_norm", {"layer": 3, "which": "post_attention", "factor": 1.1}),
         ("scale_norm", {"layer": "final", "factor": 0.95, "dims": [0, 5, 9]}),
         ("token_logit_shift", {"token": "<tool_call>", "delta": 1.5}),
         ("steer", {"layer": 12, "pos": ["Call a tool now."], "neg": ["Just chat."], "alpha": 2.0})]
for op, a in cases:
    r = ed.apply(op, a)
    assert not torch.equal(logits(m), base), op
    ed.revert(r["id"])
    assert torch.allclose(logits(m), base, atol=0, rtol=0), f"revert {op}"
    print("ok", op)
for op, a in cases:
    ed.apply(op, a)
edited = logits(m); rec = ed.export()
m2 = fresh(); Editor(m2, tok).replay(rec)
assert torch.equal(logits(m2), edited), "replay mismatch"
ed.revert_all()
assert torch.equal(logits(m), base)
for k, v in m.state_dict().items():
    if k in sd0: assert torch.equal(v, sd0[k]), k
print("ALL EDIT TESTS PASS")

# token_logit_shift must move exactly that token's logit by delta, at every position, and nothing else
m2 = fresh(); ed2 = Editor(m2, tok); b2 = logits(m2)
tid = tok("<tool_call>", add_special_tokens=False).input_ids[0]
r = ed2.apply("token_logit_shift", {"token": "<tool_call>", "delta": 3.0})
d = logits(m2) - b2
assert torch.allclose(d[..., tid], torch.full_like(d[..., tid], 3.0), atol=0.15), d[..., tid]
d[..., tid] = 0
assert d.abs().max() == 0, "other logits changed"
ed2.revert(r["id"]); assert torch.equal(logits(m2), b2)
r = ed2.apply("token_logit_shift", {"token": "The", "delta": -8.0})
tt = tok("The", add_special_tokens=False).input_ids[0]
assert ((logits(m2) - b2)[..., tt] < -7.5).all(), "negative delta must lower the logit"
print("ok token_logit_shift exact")
print("ALL EDIT TESTS PASS (incl. logit-shift exactness)")

