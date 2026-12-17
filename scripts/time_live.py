#!/usr/bin/env python
"""Measure un-cached (live API) latency for each method.

The main experiment runs reuse the on-disk LLM cache, so their `avg_latency_s`
is only meaningful for questions that were not cached. This script points the
client at a separate, freshly-cleared cache directory so every question in a
small sample (default 5 per hop, seed 42, same questions as the main runs)
actually hits the API, and records the wall-clock latency per question with
workers=1 (single-question latency, no concurrency inflation).

Usage:
    python scripts/time_live.py                 # 5 questions per hop, 4 methods
    python scripts/time_live.py --limit 3
"""
from __future__ import annotations

import argparse
import shutil
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import configure_stdio, load_config, resolve_path
from src.eval.runner import evaluate_answerer
from src.kg.metaqa import MetaQAGraph
from src.llm.deepseek_client import DeepSeekClient
from src.pipeline import (
    CalibratedContrastiveAnswerer,
    DirectLLMAnswerer,
    HybridAnswerer,
    SimpleKGRAGAnswerer,
)
from src.search.calibration import apply_calibration, load_calibration
from src.search.hybrid import HybridConfig, HybridSearch

HOPS = (1, 2, 3)


def main() -> None:
    configure_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=5, help="Questions per hop")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hops", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--methods", nargs="+",
                        default=["direct_llm", "kg_rag", "hybrid", "full"])
    parser.add_argument("--calibration", default="outputs/calibration.json")
    parser.add_argument("--output-dir", default="outputs/timing")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = resolve_path(cfg["data_dir"])
    outputs_dir = resolve_path(args.output_dir)
    live_cache = outputs_dir / "cache"
    if live_cache.exists():
        shutil.rmtree(live_cache)

    llm_cfg = dict(cfg.get("llm", {}))
    llm_cfg["cache_dir"] = str(live_cache)
    client = DeepSeekClient(llm_cfg)
    if not client.api_key:
        raise SystemExit("DEEPSEEK_API_KEY is not set. Copy .env.example to .env and fill in your key.")

    graph = MetaQAGraph(data_dir / "kb.txt")
    base_hcfg = HybridConfig.from_dict(cfg.get("search", {}))
    base_hcfg.seed = args.seed

    def make_answerer(name: str):
        if name == "direct_llm":
            return DirectLLMAnswerer(client)
        if name == "kg_rag":
            max_paths = int(cfg.get("baselines", {}).get("kg_rag_max_paths", 400))
            return SimpleKGRAGAnswerer(graph, client, max_paths=max_paths)
        if name == "hybrid":
            search = HybridSearch(graph, llm_client=client, config=base_hcfg)
            return HybridAnswerer(search, client)
        if name == "full":
            hcfg = HybridConfig.from_dict(cfg.get("search", {}))
            hcfg.seed = args.seed
            cal = load_calibration(resolve_path(args.calibration))
            apply_calibration(hcfg, cal)
            search = HybridSearch(graph, llm_client=client, config=hcfg)
            return CalibratedContrastiveAnswerer(
                search, client, abstain_threshold=hcfg.abstain_threshold, use_contrastive=True
            )
        raise ValueError(name)

    rows = []
    for method in args.methods:
        answerer = make_answerer(method)
        run_name = f"{method}-live{args.limit}"
        evaluate_answerer(
            answerer=answerer,
            data_dir=data_dir,
            run_name=run_name,
            hops=args.hops,
            split="test",
            limit=args.limit,
            seed=args.seed,
            outputs_dir=outputs_dir,
            workers=1,
            progress=False,
        )
        for hop in args.hops:
            recs = [
                __import__("json").loads(line)
                for line in (outputs_dir / "results" / run_name / f"{hop}-hop.jsonl")
                .read_text(encoding="utf-8").splitlines()
            ]
            lat = sorted(float(r.get("latency_s") or 0.0) for r in recs)
            calls = statistics.mean(float(r.get("n_llm_calls") or 0.0) for r in recs)
            rows.append(
                {
                    "method": method,
                    "hop": hop,
                    "n": len(recs),
                    "mean_s": statistics.mean(lat),
                    "median_s": statistics.median(lat),
                    "calls": calls,
                }
            )
            print(
                f"{method:11s} hop{hop} n={len(recs)} mean={statistics.mean(lat):6.2f}s "
                f"median={statistics.median(lat):6.2f}s calls={calls:.2f}",
                flush=True,
            )

    lines = [
        "# 实时（无缓存）抽样时延",
        "",
        f"每跳 {args.limit} 题、seed={args.seed}、workers=1、独立空缓存目录；token 调用统计："
        f"api={client.usage.api_calls} cache_hits={client.usage.cache_hits}",
        "",
        "| 方法 | hop | n | 平均时延 (s) | 中位时延 (s) | 平均 LLM 调用/题 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['method']} | {r['hop']} | {r['n']} | {r['mean_s']:.2f} | "
            f"{r['median_s']:.2f} | {r['calls']:.2f} |"
        )
    out_md = resolve_path("docs/paper/timing_live.md")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[written] {out_md}")


if __name__ == "__main__":
    main()
