"""Gradient-free weight edits on a Qwen3 model: apply, log, revert, replay.

Every edit is a small, named operation on the weights (or, for `steer`, a fixed activation offset equivalent to
adding a bias). Each one records exactly what it touched so it can be reverted, and enough data (including any
computed vectors) to replay it bit-for-bit on a fresh copy of the model.
"""
import torch

OPS = {
    "scale_mlp_neurons": "Multiply the output of chosen MLP neurons in one layer by a factor. args: layer, neurons (list of ints), factor",
    "scale_attn_heads": "Multiply the output of chosen attention heads in one layer by a factor. args: layer, heads (list), factor",
    "scale_norm": "Multiply RMSNorm gains. args: layer (int, or 'final'), which ('input'|'post_attention', ignored for final), factor, dims (optional list)",
    "token_logit_shift": "Raise or lower how readily the model emits one token, by adding a bias to that token's output logit (an output-layer bias term). args: token (string that is exactly one token), delta (added to the logit at every position, e.g. -4..4)",
    "steer": "Add a fixed direction to the residual stream after one layer: alpha * (mean activation on pos prompts - mean on neg prompts). args: layer, pos (list of strings), neg (list of strings), alpha",
}


class Editor:
    def __init__(self, model, tok):
        self.m, self.tok = model, tok
        self.cfg = model.config
        self.layers = model.model.layers
        self.edits = []          # {"id", "op", "args", "active"}
        self._undo = {}          # id -> list of (tensor, index, original values)
        self._hooks = {}         # id -> hook handle
        self._payload = {}       # id -> tensors needed for replay
        self.n = 0

    # ---------- helpers ----------
    def _save(self, eid, tensor, index):
        self._undo.setdefault(eid, []).append((tensor, index, tensor.data[index].clone()))

    def _untie(self):
        lm, emb = self.m.lm_head, self.m.model.embed_tokens
        if lm.weight.data_ptr() == emb.weight.data_ptr():
            lm.weight = torch.nn.Parameter(emb.weight.detach().clone())

    def _layer(self, i):
        i = int(i)
        if not 0 <= i < len(self.layers):
            raise ValueError(f"layer must be 0..{len(self.layers) - 1}")
        return self.layers[i]

    @torch.no_grad()
    def _resid(self, layer, prompts):
        """Mean residual-stream vector after `layer`, at the last token of each prompt."""
        acc = []
        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            acc.append(h[0, -1].float())
        hd = self._layer(layer).register_forward_hook(hook)
        try:
            for p in prompts:
                ids = self.tok(p, return_tensors="pt").input_ids.to(self.m.device)
                self.m(ids)
        finally:
            hd.remove()
        return torch.stack(acc).mean(0)

    # ---------- the operations ----------
    @torch.no_grad()
    def apply(self, op, args, payload=None):
        if op not in OPS:
            raise ValueError(f"unknown op {op}; choose from {list(OPS)}")
        self.n += 1
        eid = f"e{self.n}"
        a = dict(args)
        if op == "scale_mlp_neurons":
            W = self._layer(a["layer"]).mlp.down_proj.weight
            idx = (slice(None), torch.tensor([int(x) for x in a["neurons"]], device=W.device))
            if max(idx[1]).item() >= W.shape[1]:
                raise ValueError(f"neurons must be < {W.shape[1]}")
            self._save(eid, W, idx); W.data[idx] *= float(a["factor"])
        elif op == "scale_attn_heads":
            W = self._layer(a["layer"]).self_attn.o_proj.weight
            hd = self.cfg.head_dim
            cols = [c for h in a["heads"] for c in range(int(h) * hd, (int(h) + 1) * hd)]
            if max(cols) >= W.shape[1]:
                raise ValueError(f"heads must be < {self.cfg.num_attention_heads}")
            idx = (slice(None), torch.tensor(cols, device=W.device))
            self._save(eid, W, idx); W.data[idx] *= float(a["factor"])
        elif op == "scale_norm":
            if str(a["layer"]) == "final":
                w = self.m.model.norm.weight
            else:
                L = self._layer(a["layer"])
                w = (L.input_layernorm if a.get("which", "input") == "input" else L.post_attention_layernorm).weight
            idx = torch.tensor([int(d) for d in a["dims"]], device=w.device) if a.get("dims") else slice(None)
            self._save(eid, w, idx); w.data[idx] *= float(a["factor"])
        elif op == "token_logit_shift":
            ids = self.tok(a["token"], add_special_tokens=False).input_ids
            if len(ids) != 1:
                raise ValueError(f"'{a['token']}' is {len(ids)} tokens; pick a string that is exactly one token")
            tid, d = ids[0], float(a["delta"])
            def bias_hook(_m, _i, out, tid=tid, d=d):
                out = out.clone()
                out[..., tid] += d
                return out
            self._hooks[eid] = self.m.lm_head.register_forward_hook(bias_hook)
        elif op == "steer":
            L = int(a["layer"])
            if payload:
                v = payload["v"].to(self.m.device)
            else:
                v = self._resid(L, a["pos"]) - self._resid(L, a["neg"])
            v = (float(a["alpha"]) * v).to(self.m.dtype)
            self._payload[eid] = {"v": (v / float(a["alpha"])).float().cpu() if float(a["alpha"]) else v.float().cpu()}
            def hook(_m, _i, out, v=v):
                if isinstance(out, tuple):
                    return (out[0] + v,) + tuple(out[1:])
                return out + v
            self._hooks[eid] = self._layer(L).register_forward_hook(hook)
        rec = {"id": eid, "op": op, "args": a, "active": True}
        self.edits.append(rec)
        return rec

    @torch.no_grad()
    def _mean_final_direction(self):
        """u such that h·u ≈ 1 for a typical final hidden state h (so delta is roughly in logit units)."""
        if not hasattr(self, "_u"):
            prompts = ["Call the right tool for the user's request.", "List the files in the current directory.",
                       "Send a message to my contact.", "What is the stock price of AAPL?"]
            hs = []
            for p in prompts:
                ids = self.tok(p, return_tensors="pt").input_ids.to(self.m.device)
                out = self.m.model(ids)
                hs.append(out.last_hidden_state[0].float().mean(0))
            h = torch.stack(hs).mean(0)
            self._u = (h / (h @ h)).to(self.m.dtype)
        return self._u

    @torch.no_grad()
    def revert(self, eid):
        rec = next((e for e in self.edits if e["id"] == eid and e["active"]), None)
        if rec is None:
            raise ValueError(f"no active edit {eid}")
        for tensor, index, orig in reversed(self._undo.pop(eid, [])):
            tensor.data[index] = orig
        if eid in self._hooks:
            self._hooks.pop(eid).remove()
        rec["active"] = False
        return rec

    def revert_all(self):
        for e in [e for e in self.edits if e["active"]][::-1]:
            self.revert(e["id"])

    def active(self):
        return [e for e in self.edits if e["active"]]

    def export(self):
        """Replayable record of the currently active edits."""
        return [{"op": e["op"], "args": e["args"], "payload": self._payload.get(e["id"])} for e in self.active()]

    def replay(self, recs):
        for r in recs:
            self.apply(r["op"], r["args"], payload=r.get("payload"))
