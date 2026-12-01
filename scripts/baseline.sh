#!/usr/bin/env bash
# Milestone 1: untouched models, every split, greedy; test split also sampled 3x for pass^k.
set -e
cd "$(dirname "$0")/.." && source .venv/bin/activate
for m in Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B; do
  s=$(basename $m | tr A-Z a-z)
  for sp in dev train test; do
    python scripts/eval.py --model $m --split $sp --out results/base/${s}_${sp}_greedy
  done
  python scripts/eval.py --model $m --split test --sample --seeds 1,2,3 --out results/base/${s}_test_sample
done
echo BASELINE-DONE
