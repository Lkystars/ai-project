"""Shared metadata + loaders for result reporting (paper tables and figures)."""
from __future__ import annotations

import json
from pathlib import Path

RUNS: dict[str, dict] = {
    "direct_llm": {
        "run": "direct_llm-test-50",
        "label": "Direct LLM（直接作答）",
        "short": "Direct LLM",
    },
    "kg_rag": {
        "run": "kg_rag-test-50",
        "label": "KG-RAG（全量路径枚举 + 证据作答）",
        "short": "KG-RAG",
    },
    "hybrid": {
        "run": "hybrid-test-50",
        "label": "Hybrid（A* + MCTS + GA + LLM 引导）",
        "short": "Hybrid",
    },
    "full": {
        "run": "full-test-50",
        "label": "Ours（校准 + 对比式检索增强）",
        "short": "Ours",
    },
    "calibrated": {
        "run": "ablation-calibrated",
        "label": "Hybrid + 仅小样本校准",
        "short": "Hybrid+cal",
    },
    "contrastive": {
        "run": "ablation-contrastive",
        "label": "Hybrid + 仅对比式检索增强",
        "short": "Hybrid+ConRAG",
    },
    "noGA_MCTS": {
        "run": "ablation-noGA-noMCTS",
        "label": "去掉 GA 与 MCTS（A* + LLM）",
        "short": "w/o GA,MCTS",
    },
    "noLLM": {
        "run": "ablation-noLLM",
        "label": "去掉大模型语义引导（仅启发式）",
        "short": "w/o LLM guide",
    },
}

MAIN_KEYS = ("direct_llm", "kg_rag", "hybrid", "full")
ABLATION_KEYS = ("noLLM", "noGA_MCTS", "hybrid", "calibrated", "contrastive", "full")


def run_dir(outputs_dir: str | Path, key: str) -> Path:
    return Path(outputs_dir) / "results" / RUNS[key]["run"]


def load_summary(outputs_dir: str | Path, key: str) -> list[dict] | None:
    path = run_dir(outputs_dir, key) / "summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_records(outputs_dir: str | Path, key: str, hop: int) -> list[dict]:
    path = run_dir(outputs_dir, key) / f"{hop}-hop.jsonl"
    if not path.exists():
        return []
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def summary_by_hop(rows: list[dict] | None, field: str) -> dict[int, float]:
    if not rows:
        return {}
    return {int(r["hop"]): float(r.get(field, 0.0)) for r in rows}


def mean_over_hops(rows: list[dict] | None, field: str) -> float:
    if not rows:
        return 0.0
    vals = [float(r.get(field, 0.0)) for r in rows]
    return sum(vals) / len(vals) if vals else 0.0
