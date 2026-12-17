#!/usr/bin/env bash
# Full experiment suite for the paper: MetaQA test split, 50 questions per hop, seed 42.
# Usage (from anywhere):  bash scripts/run_experiments.sh
# Outputs: outputs/results/<run_name>/{summary.json,summary.csv,<hop>-hop.jsonl},
#          outputs/calibration.json, outputs/experiment_log.txt (if redirected)
set -u
cd "$(dirname "$0")/.."

echo "== 0. direct_llm baseline =="
python scripts/run_baseline.py --method direct_llm --hops 1 2 3 --limit 50 --seed 42 --workers 4

echo "== 1. calibration on dev (50 questions) =="
python scripts/calibrate.py --size 50 --hops 1 2 3 --seed 42 --workers 4 --output outputs/calibration.json

echo "== 2. kg_rag baseline =="
python scripts/run_baseline.py --method kg_rag --hops 1 2 3 --limit 50 --seed 42 --workers 4

echo "== 3. hybrid (A* + MCTS + GA + LLM guidance) =="
python scripts/run_hybrid.py --hops 1 2 3 --limit 50 --seed 42 --workers 4 --run-name hybrid-test-50

echo "== 4. full method (calibrated + contrastive RAG) =="
python scripts/run_hybrid.py --hops 1 2 3 --limit 50 --seed 42 --workers 4 \
  --calibration outputs/calibration.json --contrastive --run-name full-test-50

echo "== 5. ablation: no GA / no MCTS (A* + LLM) =="
python scripts/run_hybrid.py --hops 1 2 3 --limit 50 --seed 42 --workers 4 \
  --no-ga --no-mcts --run-name ablation-noGA-noMCTS

echo "== 6. ablation: no LLM guidance (A* + MCTS + GA, lexical heuristic) =="
python scripts/run_hybrid.py --hops 1 2 3 --limit 50 --seed 42 --workers 4 \
  --no-llm-prior --no-llm-rerank --run-name ablation-noLLM

echo "== 7. ablation: calibration only (no contrastive prompt) =="
python scripts/run_hybrid.py --hops 1 2 3 --limit 50 --seed 42 --workers 4 \
  --calibration outputs/calibration.json --run-name ablation-calibrated

echo "== 8. ablation: contrastive prompt only (no calibration) =="
python scripts/run_hybrid.py --hops 1 2 3 --limit 50 --seed 42 --workers 4 \
  --contrastive --run-name ablation-contrastive

echo "ALL DONE"
