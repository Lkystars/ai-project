#!/usr/bin/env python
"""Build Markdown result tables for the paper from outputs/results/*/summary.json.

Usage:
    python scripts/summarize_results.py                 # writes docs/paper/tables.md
    python scripts/summarize_results.py --output path.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import configure_stdio, load_config, resolve_path
from src.eval.report import (
    ABLATION_KEYS,
    MAIN_KEYS,
    RUNS,
    load_summary,
    mean_over_hops,
    summary_by_hop,
)

HOPS = (1, 2, 3)


def _fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def build_tables(outputs_dir: Path) -> str:
    lines: list[str] = ["# 实验结果汇总表（自动生成）", ""]

    # Table 1: main comparison, Hits@1 + F1 per hop
    lines.append("## 表 1 主对比实验（MetaQA test，每跳 50 题，seed=42）")
    lines.append("")
    lines.append("| 方法 | Hits@1 (1-hop) | Hits@1 (2-hop) | Hits@1 (3-hop) | Hits@1 平均 | F1 平均 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for key in MAIN_KEYS:
        rows = load_summary(outputs_dir, key)
        if not rows:
            lines.append(f"| {RUNS[key]['label']} | — | — | — | — | — |")
            continue
        h1 = summary_by_hop(rows, "hits@1")
        vals = " | ".join(_fmt(h1.get(h, 0.0)) for h in HOPS)
        lines.append(
            f"| {RUNS[key]['label']} | {vals} | "
            f"{_fmt(mean_over_hops(rows, 'hits@1'))} | {_fmt(mean_over_hops(rows, 'f1'))} |"
        )
    lines.append("")

    # Table 2: hallucination / efficiency metrics (averaged over 3 hops)
    lines.append("## 表 2 幻觉抑制与效率指标（3 跳平均）")
    lines.append("")
    lines.append(
        "| 方法 | Hits@1 | F1 | 拒答率 | 答错率 (wrong) | 证据缺失率 (unsupported) "
        "| 平均 LLM 调用/题 | 平均延时 (s) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for key in MAIN_KEYS:
        rows = load_summary(outputs_dir, key)
        if not rows:
            lines.append(f"| {RUNS[key]['label']} | — | — | — | — | — | — | — |")
            continue
        lines.append(
            f"| {RUNS[key]['label']} | {_fmt(mean_over_hops(rows, 'hits@1'))} "
            f"| {_fmt(mean_over_hops(rows, 'f1'))} "
            f"| {_fmt(mean_over_hops(rows, 'abstain_rate'))} "
            f"| {_fmt(mean_over_hops(rows, 'wrong_answered_rate'))} "
            f"| {_fmt(mean_over_hops(rows, 'unsupported_rate'))} "
            f"| {_fmt(mean_over_hops(rows, 'avg_llm_calls'), 2)} "
            f"| {_fmt(mean_over_hops(rows, 'avg_latency_s'), 2)} |"
        )
    lines.append("")

    # Table 3: ablations
    lines.append("## 表 3 消融实验（MetaQA test，每跳 50 题）")
    lines.append("")
    lines.append(
        "| 配置 | Hits@1 (1-hop) | Hits@1 (2-hop) | Hits@1 (3-hop) | Hits@1 平均 "
        "| 答错率平均 | 证据缺失率平均 | LLM 调用/题 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for key in ABLATION_KEYS:
        rows = load_summary(outputs_dir, key)
        if not rows:
            lines.append(f"| {RUNS[key]['label']} | — | — | — | — | — | — | — |")
            continue
        h1 = summary_by_hop(rows, "hits@1")
        vals = " | ".join(_fmt(h1.get(h, 0.0)) for h in HOPS)
        lines.append(
            f"| {RUNS[key]['label']} | {vals} | {_fmt(mean_over_hops(rows, 'hits@1'))} "
            f"| {_fmt(mean_over_hops(rows, 'wrong_answered_rate'))} "
            f"| {_fmt(mean_over_hops(rows, 'unsupported_rate'))} "
            f"| {_fmt(mean_over_hops(rows, 'avg_llm_calls'), 2)} |"
        )
    lines.append("")

    # Calibration summary
    cal_path = outputs_dir / "calibration.json"
    if cal_path.exists():
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        lines.append("## 校准结果（dev 小样本）")
        lines.append("")
        lines.append(
            f"- 样本数：{cal.get('n_examples')}（split={cal.get('split')}，hops={cal.get('hops')}）"
        )
        lines.append(
            f"- prior_weight={cal.get('prior_weight')}，step_weight={cal.get('step_weight')}，"
            f"llm_rerank_weight={cal.get('llm_rerank_weight')}，"
            f"abstain_threshold={cal.get('abstain_threshold')}"
        )
        dev = cal.get("dev_metrics") or {}
        lines.append(
            f"- dev（top-1 路径终点）：Hits@1={dev.get('hits@1')}，"
            f"abstain_rate={dev.get('abstain_rate')}，"
            f"wrong_answered_rate={dev.get('wrong_answered_rate')}"
        )
        lines.append("")

    # per-hop detail for hybrid/full
    for key in ("hybrid", "full"):
        rows = load_summary(outputs_dir, key)
        if not rows:
            continue
        lines.append(f"## 分跳明细：{RUNS[key]['label']}")
        lines.append("")
        lines.append("| hop | n | Hits@1 | F1 | 拒答 | 答错 | 证据缺失 | calls | lat(s) |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in sorted(rows, key=lambda x: x["hop"]):
            lines.append(
                f"| {r['hop']} | {r['n']} | {_fmt(r['hits@1'])} | {_fmt(r['f1'])} "
                f"| {_fmt(r['abstain_rate'])} | {_fmt(r['wrong_answered_rate'])} "
                f"| {_fmt(r.get('unsupported_rate', 0.0))} | {r['avg_llm_calls']:.2f} "
                f"| {r['avg_latency_s']:.2f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    configure_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="docs/paper/tables.md")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    outputs_dir = resolve_path(cfg["outputs_dir"])
    md = build_tables(outputs_dir)
    out = resolve_path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(md)
    print(f"\n[written] {out}")


if __name__ == "__main__":
    main()
