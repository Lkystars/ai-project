#!/usr/bin/env python
"""Generate the paper figures from experiment outputs into docs/paper/figures/.

Usage:
    python scripts/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.eval.report import (
    ABLATION_KEYS,
    MAIN_KEYS,
    RUNS,
    load_records,
    load_summary,
    mean_over_hops,
    summary_by_hop,
)

# ---- validated reference palette (light mode) ---------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]

plt.rcParams.update(
    {
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK,
        "axes.labelcolor": SECONDARY,
        "axes.edgecolor": BASELINE,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "font.size": 10,
    }
)


def _grouped_bars(ax, categories, series_names, matrix, colors, ylabel, title, ymax=1.05):
    n = len(series_names)
    x = list(range(len(categories)))
    width = 0.78 / n
    for i, name in enumerate(series_names):
        offsets = [xi + (i - (n - 1) / 2) * width for xi in x]
        vals = [matrix[i][j] for j in range(len(categories))]
        bars = ax.bar(
            offsets, vals, width=width * 0.9, color=colors[i], label=name, zorder=3,
            edgecolor=SURFACE, linewidth=0.8,
        )
        for rect, v in zip(bars, vals):
            ax.text(
                rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.015,
                f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, color=SECONDARY,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylim(0, ymax)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11.5, color=INK, pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=min(n, 4), fontsize=8.5)
    ax.tick_params(axis="x", length=0)


def fig_main_results(outputs_dir: Path, out_dir: Path) -> None:
    hops = (1, 2, 3)
    names, matrix = [], []
    for key in MAIN_KEYS:
        rows = load_summary(outputs_dir, key)
        if not rows:
            return
        h1 = summary_by_hop(rows, "hits@1")
        names.append(RUNS[key]["short"])
        matrix.append([h1.get(h, 0.0) for h in hops])
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    _grouped_bars(
        ax, [f"{h}-hop" for h in hops], names, matrix,
        SERIES[: len(names)], "Hits@1", "主对比实验：不同方法的 Hits@1（MetaQA test, n=50/跳）",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig_main_results.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_ablation(outputs_dir: Path, out_dir: Path) -> None:
    hops = (1, 2, 3)
    names, matrix = [], []
    for key in ABLATION_KEYS:
        rows = load_summary(outputs_dir, key)
        if not rows:
            return
        h1 = summary_by_hop(rows, "hits@1")
        names.append(RUNS[key]["short"])
        matrix.append([h1.get(h, 0.0) for h in hops])
    fig, ax = plt.subplots(figsize=(11.0, 4.4))
    _grouped_bars(
        ax, [f"{h}-hop" for h in hops], names, matrix,
        SERIES[: len(names)], "Hits@1", "消融实验：各组件对 Hits@1 的贡献",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig_ablation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_rates(outputs_dir: Path, out_dir: Path) -> None:
    keys = [k for k in MAIN_KEYS if load_summary(outputs_dir, k)]
    if not keys:
        return
    labels = [RUNS[k]["short"] for k in keys]
    wrong = [mean_over_hops(load_summary(outputs_dir, k), "wrong_answered_rate") for k in keys]
    unsup = [mean_over_hops(load_summary(outputs_dir, k), "unsupported_rate") for k in keys]
    abst = [mean_over_hops(load_summary(outputs_dir, k), "abstain_rate") for k in keys]
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    _grouped_bars(
        ax, labels, ["答错率 wrong_answered", "证据缺失率 unsupported", "拒答率 abstain"],
        [wrong, unsup, abst], SERIES[:3], "比例（3 跳平均）",
        "幻觉代理指标与拒答率（越低越好）",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig_rates.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_calls(outputs_dir: Path, out_dir: Path) -> None:
    hops = (1, 2, 3)
    names, matrix = [], []
    for key in MAIN_KEYS:
        rows = load_summary(outputs_dir, key)
        if not rows:
            return
        calls = summary_by_hop(rows, "avg_llm_calls")
        names.append(RUNS[key]["short"])
        matrix.append([calls.get(h, 0.0) for h in hops])
    vmax = max(max(row) for row in matrix)
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    _grouped_bars(
        ax, [f"{h}-hop" for h in hops], names, matrix, SERIES[: len(names)],
        "平均 LLM 调用次数 / 题", "推理开销：每题平均大模型调用次数",
        ymax=max(1.0, vmax * 1.25),
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig_calls.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_confidence(outputs_dir: Path, out_dir: Path) -> None:
    records = []
    for hop in (1, 2, 3):
        records.extend(load_records(outputs_dir, "full", hop))
    if not records:
        return
    correct, wrong, abstained = [], [], []
    for r in records:
        conf = (r.get("trace") or {}).get("confidence")
        if conf is None:
            continue
        if r.get("abstain"):
            abstained.append((float(conf), r.get("raw", "")))
        elif r.get("hits@1"):
            correct.append(float(conf))
        else:
            wrong.append(float(conf))
    if not correct and not wrong:
        return
    bins = [i / 20 for i in range(21)]
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ax.hist(correct, bins=bins, color=SERIES[0], alpha=0.85, label=f"答对 (n={len(correct)})", zorder=3)
    ax.hist(wrong, bins=bins, color=SERIES[1], alpha=0.85, label=f"答错 (n={len(wrong)})", zorder=3)
    low = [c for c, raw in abstained if raw == "ABSTAIN_LOW_CONFIDENCE"]
    if low:
        ax.hist(low, bins=bins, color=MUTED, alpha=0.6, label=f"低置信度拒答 (n={len(low)})", zorder=2)
    cal_path = outputs_dir / "calibration.json"
    if cal_path.exists():
        th = float(json.loads(cal_path.read_text(encoding="utf-8")).get("abstain_threshold", 0.0))
        if th > 0:
            ax.axvline(th, color=INK, linestyle="--", linewidth=1.2, zorder=4)
            ax.text(th + 0.01, ax.get_ylim()[1] * 0.95, f"校准阈值 = {th:.2f}",
                    color=INK, fontsize=8.5, va="top")
    ax.set_xlim(0, 1)
    ax.set_xlabel("最高候选路径置信度（校准后的融合得分）")
    ax.set_ylabel("题目数量")
    ax.set_title("Ours 方法：置信度分布与拒答阈值（3 跳合并）", loc="left", fontsize=11.5, pad=10)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_confidence.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_architecture(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.0, 5.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def box(x, y, w, h, text, edge, fill, fontsize=9.2, weight="normal"):
        patch = FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h,
            boxstyle="round,pad=0.35,rounding_size=1.2",
            linewidth=1.4, edgecolor=edge, facecolor=fill, zorder=2,
        )
        ax.add_patch(patch)
        ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
                color=INK, zorder=3, weight=weight, linespacing=1.45)

    def arrow(x1, y1, x2, y2, color=BASELINE, style="-|>", rad=0.0):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12,
                linewidth=1.4, color=color, connectionstyle=f"arc3,rad={rad}", zorder=1,
            )
        )

    c_llm, f_llm = "#eb6834", "#fdf0e8"
    c_sym, f_sym = "#2a78d6", "#eef4fc"
    c_cal, f_cal = "#1baf7a", "#e8f6ef"

    # Row 1: left-to-right (① -> ④)
    box(11, 42, 18, 9, "① 问题 (Question)\n实体识别：\n[Entity] / 最长匹配", c_sym, f_sym)
    box(36, 42, 22, 9, "② 关系先验\nDeepSeek 对 18 个\n有向关系打分 (1 次调用)", c_llm, f_llm)
    box(63, 42, 22, 9, "③ 候选路径生成\nA*（语义启发式）\n+ MCTS（PUCT 先验）", c_sym, f_sym)
    box(88, 42, 18, 9, "④ 遗传算法精化\n锦标赛选择 / 交叉 /\n后缀变异 / 精英保留", c_sym, f_sym)

    # Row 2: right-to-left (⑤ -> 输出), reached by dropping down from ④
    box(88, 21, 19, 9, "⑤ 语义重排\n启发式分 + LLM\n路径打分融合", c_llm, f_llm)
    box(63, 21, 22, 9, "⑥ 对比式检索增强\nTop-k 支持路径 +\n硬负样本路径", c_llm, f_llm)
    box(37, 21, 22, 9, "⑦ 证据约束作答\n证据必须落在路径终点\n低置信度则拒答", c_sym, f_sym)
    box(11, 21, 18, 9, "输出\n答案 + 证据路径\n+ 置信度", c_sym, f_sym)

    arrow(20, 42, 25, 42)
    arrow(47, 42, 52, 42)
    arrow(74, 42, 79, 42)
    arrow(88, 37.5, 88, 25.5, rad=0.0)
    arrow(78.5, 21, 74, 21)
    arrow(52, 21, 48, 21)
    arrow(26, 21, 20, 21)

    ax.text(36, 34.3, "先验分同时注入 ③ A*/MCTS 与 ④ GA", ha="center", va="center",
            fontsize=8, color=SECONDARY)

    # Offline calibration layer feeding the weights / threshold used above
    box(49.5, 5.0, 78, 5.5,
        "离线小样本校准（dev 50 题网格搜索，不消耗测试集）：产出 prior_weight / step_weight / "
        "llm_rerank_weight / abstain_threshold\n分别作用于 ③④ 启发式打分、⑤ 融合权重与 ⑦ 拒答判定",
        c_cal, f_cal, fontsize=8.2)

    ax.set_title(
        "基于混合路径搜索的多跳知识图谱问答框架（蓝色：符号搜索/系统组件；橙色：大模型调用；绿色：小样本校准）",
        loc="left", fontsize=11, color=INK, pad=6,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig_architecture.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    outputs_dir = resolve_path(cfg["outputs_dir"])
    out_dir = resolve_path("docs/paper/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_architecture(out_dir)
    fig_main_results(outputs_dir, out_dir)
    fig_ablation(outputs_dir, out_dir)
    fig_rates(outputs_dir, out_dir)
    fig_calls(outputs_dir, out_dir)
    fig_confidence(outputs_dir, out_dir)
    for p in sorted(out_dir.glob("*.png")):
        print("figure:", p.name)


if __name__ == "__main__":
    main()
