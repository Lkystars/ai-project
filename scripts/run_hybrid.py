#!/usr/bin/env python
"""Run the hybrid search QA method (A*/MCTS/GA + LLM semantic guidance) on MetaQA.

Examples:
    python scripts/run_hybrid.py --hops 1 2 3 --limit 50
    python scripts/run_hybrid.py --dry-run --hops 1 2 3 --limit 20   # no API calls
    python scripts/run_hybrid.py --no-ga --no-mcts --limit 50        # ablation
    python scripts/run_hybrid.py --search-only --limit 50            # LLM guidance, no answer LLM
    python scripts/run_hybrid.py --calibration outputs/calibration.json --contrastive \
        --limit 50 --run-name full-test-50                           # full method (P3)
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
from src.kg.metaqa import MetaQAGraph
from src.llm.deepseek_client import DeepSeekClient
from src.pipeline import (
    CalibratedContrastiveAnswerer,
    HybridAnswerer,
    SearchOnlyAnswerer,
)
from src.search.calibration import apply_calibration, load_calibration
from src.search.hybrid import HybridConfig, HybridSearch


def build_search_config(args: argparse.Namespace, cfg: dict) -> HybridConfig:
    hcfg = HybridConfig.from_dict(cfg.get("search", {}))
    if args.no_astar:
        hcfg.use_astar = False
    if args.no_mcts:
        hcfg.use_mcts = False
    if args.no_ga:
        hcfg.use_ga = False
    if args.no_llm_prior:
        hcfg.use_llm_prior = False
    if args.no_llm_rerank:
        hcfg.use_llm_rerank = False
    hcfg.seed = args.seed
    return hcfg


def main() -> None:
    configure_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hops", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--split", choices=["train", "dev", "test"], default="test")
    parser.add_argument("--limit", type=int, default=50, help="Max examples per hop (0 = all)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--dry-run", action="store_true",
                        help="No API calls: heuristic guide + top-path-end answers")
    parser.add_argument("--search-only", action="store_true",
                        help="Use LLM guidance but skip the answer-generation call")
    parser.add_argument("--no-astar", action="store_true")
    parser.add_argument("--no-mcts", action="store_true")
    parser.add_argument("--no-ga", action="store_true")
    parser.add_argument("--no-llm-prior", action="store_true")
    parser.add_argument("--no-llm-rerank", action="store_true")
    parser.add_argument("--calibration", default=None,
                        help="Calibration JSON from scripts/calibrate.py (weights + abstain threshold)")
    parser.add_argument("--contrastive", action="store_true",
                        help="Use contrastive evidence prompt (supports vs hard-negative paths)")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent questions (API calls)")
    parser.add_argument("--quiet", action="store_true", help="Do not print per-question progress")
    args = parser.parse_args()

    cfg = load_config(args.config)
    limit = args.limit if args.limit and args.limit > 0 else None
    hcfg = build_search_config(args, cfg)
    calibrated = False
    if args.calibration:
        cal = load_calibration(resolve_path(args.calibration))
        apply_calibration(hcfg, cal)
        calibrated = True
        print(
            f"[calibration] prior_weight={cal.prior_weight} step_weight={cal.step_weight} "
            f"llm_rerank_weight={cal.llm_rerank_weight} abstain_threshold={cal.abstain_threshold}",
            flush=True,
        )

    graph = MetaQAGraph(resolve_path(cfg["data_dir"]) / "kb.txt")

    if args.dry_run:
        client = None
    else:
        client = DeepSeekClient(cfg["llm"])
        if not client.api_key:
            raise SystemExit(
                "DEEPSEEK_API_KEY is not set. Copy .env.example to .env and fill in your key."
            )

    search = HybridSearch(graph, llm_client=client, config=hcfg)
    if args.dry_run or args.search_only:
        answerer = SearchOnlyAnswerer(search)
    elif args.contrastive or calibrated:
        answerer = CalibratedContrastiveAnswerer(
            search, client,
            abstain_threshold=hcfg.abstain_threshold,
            use_contrastive=args.contrastive,
        )
    else:
        answerer = HybridAnswerer(search, client)

    tags: list[str] = []
    if not hcfg.use_astar:
        tags.append("noAstar")
    if not hcfg.use_mcts:
        tags.append("noMcts")
    if not hcfg.use_ga:
        tags.append("noGA")
    if not hcfg.use_llm_prior:
        tags.append("noLLMPrior")
    if not hcfg.use_llm_rerank:
        tags.append("noRerank")
    if calibrated:
        tags.append("calibrated")
    if args.contrastive:
        tags.append("contrastive")
    if args.dry_run:
        tags.append("dryrun")
    if args.search_only:
        tags.append("searchonly")
    run_name = args.run_name or "-".join(["hybrid", args.split, str(limit or "all"), *tags])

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
