"""BFCL v4 multi-turn-base tasks: loading, tool schemas, and fixed train/dev/test splits."""
import json
import os
import random
from functools import lru_cache

import bfcl_eval
from bfcl_eval.constants.enums import ModelStyle
from bfcl_eval.constants.executable_backend_config import MULTI_TURN_FUNC_DOC_FILE_MAPPING
from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
from bfcl_eval.model_handler.utils import convert_to_tool

ROOT = os.path.dirname(bfcl_eval.__file__)
CATEGORY = "multi_turn_base"
SPLIT_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splits.json")


def _jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


@lru_cache(None)
def entries():
    data = _jsonl(os.path.join(ROOT, "data", f"BFCL_v4_{CATEGORY}.json"))
    answers = {a["id"]: a["ground_truth"] for a in _jsonl(os.path.join(ROOT, "data", "possible_answer", f"BFCL_v4_{CATEGORY}.json"))}
    for e in data:
        e["ground_truth"] = answers[e["id"]]
    return {e["id"]: e for e in data}


@lru_cache(None)
def _class_docs(cls):
    return _jsonl(os.path.join(ROOT, "data", "multi_turn_func_doc", MULTI_TURN_FUNC_DOC_FILE_MAPPING[cls]))


def tools_for(entry):
    docs = [d for cls in entry["involved_classes"] for d in _class_docs(cls)]
    out = []
    for t in convert_to_tool(docs, GORILLA_TO_OPENAPI, ModelStyle.OSSMODEL):
        out.append(t if "function" in t else {"type": "function", "function": t})
    return out


def make_splits(seed=20261126, n_train=60, n_dev=40):
    """Stratified by the set of API classes involved, so each split sees every kind of task."""
    if os.path.exists(SPLIT_FILE):
        return json.load(open(SPLIT_FILE))
    rng = random.Random(seed)
    groups = {}
    for i, e in entries().items():
        groups.setdefault("+".join(sorted(e["involved_classes"])), []).append(i)
    ordered = []
    for k in sorted(groups):
        ids = sorted(groups[k], key=lambda x: int(x.rsplit("_", 1)[1]))
        rng.shuffle(ids)
        ordered.append(ids)
    # round-robin across groups so every split is a stratified sample
    flat = []
    while any(ordered):
        for g in ordered:
            if g:
                flat.append(g.pop())
    splits = {"seed": seed, "train": flat[:n_train], "dev": flat[n_train:n_train + n_dev], "test": flat[n_train + n_dev:]}
    json.dump(splits, open(SPLIT_FILE, "w"), indent=1)
    return splits


def split(name):
    return [entries()[i] for i in make_splits()[name]]
