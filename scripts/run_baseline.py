#!/usr/bin/env python
"""Run a baseline QA method on MetaQA and save evaluation results.

Examples:
    python scripts/run_baseline.py --method direct_llm --hops 1 2 3 --limit 50
    python scripts/run_baseline.py --method kg_rag --hops 1 2 --limit 20
    python scripts/run_baseline.py --method direct_llm --dry-run   # no API calls
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import configure_stdio, load_config, resolve_path
from src.eval.runner import evaluate_answerer
from src.kg.metaqa import MetaQAGraph, QAExample
from src.llm.deepseek_client import DeepSeekClient
from src.pipeline import DirectLLMAnswerer, Prediction, SimpleKGRAGAnswerer


class _DryRunAnswerer:
    """No-API stub: always abstains, used only to verify the plumbing."""

    name = "dry_run"

    def answer(self, example: QAExample, hop: int = 0) -> Prediction:
        return Prediction(abstain=True, raw="dry-run")


def build_answerer(args: argparse.Namespace, cfg: dict):
    if args.dry_run:
        return _DryRunAnswerer()

    client = DeepSeekClient(cfg["llm"])
    if not client.api_key:
        raise SystemExit(
            "DEEPSEEK_API_KEY is not set. Copy .env.example to .env and fill in your key."
        )

    if args.method == "direct_llm":
        return DirectLLMAnswerer(client)
    if args.method == "kg_rag":
        graph = MetaQAGraph(resolve_path(cfg["data_dir"]) / "kb.txt")
        max_paths = int(cfg.get("baselines", {}).get("kg_rag_max_paths", 200))
        return SimpleKGRAGAnswerer(graph, client, max_paths=max_paths)
    raise ValueError(f"Unknown method: {args.method}")


def main() -> None:
    configure_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["direct_llm", "kg_rag"], default="direct_llm")
    parser.add_argument("--hops", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--split", choices=["train", "dev", "test"], default="test")
    parser.add_argument("--limit", type=int, default=50, help="Max examples per hop (0 = all)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--dry-run", action="store_true", help="No API calls; checks plumbing only")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent questions (API calls)")
    parser.add_argument("--quiet", action="store_true", help="Do not print per-question progress")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    limit = args.limit if args.limit and args.limit > 0 else None
    run_name = args.run_name or f"{args.method}-{args.split}-{limit or 'all'}"
    if args.dry_run:
        run_name += "-dryrun"

    answerer = build_answerer(args, cfg)
    evaluate_answerer(
        answerer=answerer,
        data_dir=resolve_path(cfg["data_dir"]),
        run_name=run_name,
        hops=args.hops,
        split=args.split,
        limit=limit,
        seed=args.seed,
        outputs_dir=resolve_path(cfg["outputs_dir"]),
        workers=args.workers,
        progress=not args.quiet,
    )


if __name__ == "__main__":
    main()
