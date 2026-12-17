#!/usr/bin/env python
"""Small-sample calibration of hybrid-search weights and abstain threshold.

Examples:
    python scripts/calibrate.py                       # dev 50 questions, writes outputs/calibration.json
    python scripts/calibrate.py --size 30 --dry-run   # offline: heuristic guide only, no API calls
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import configure_stdio, load_config, resolve_path
from src.kg.metaqa import MetaQAGraph
from src.llm.deepseek_client import DeepSeekClient
from src.search.calibration import calibrate_search, save_calibration
from src.search.hybrid import HybridConfig, HybridSearch


def main() -> None:
    configure_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hops", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    parser.add_argument("--size", type=int, default=0, help="Total dev questions (0 = config value)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", default=None, help="Calibration JSON path")
    parser.add_argument("--dry-run", action="store_true", help="Heuristic guide only, no API calls")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cal_cfg = cfg.get("calibration", {})
    size = args.size if args.size > 0 else int(
        cal_cfg.get("size", cfg.get("search", {}).get("calibration_size", 50))
    )
    output = args.output or cal_cfg.get("output", "outputs/calibration.json")

    graph = MetaQAGraph(resolve_path(cfg["data_dir"]) / "kb.txt")
    if args.dry_run:
        client = None
    else:
        client = DeepSeekClient(cfg["llm"])
        if not client.api_key:
            raise SystemExit(
                "DEEPSEEK_API_KEY is not set. Copy .env.example to .env and fill in your key."
            )

    hcfg = HybridConfig.from_dict(cfg.get("search", {}))
    hcfg.seed = args.seed
    search = HybridSearch(graph, llm_client=client, config=hcfg)

    cal = calibrate_search(
        search,
        data_dir=resolve_path(cfg["data_dir"]),
        hops=args.hops,
        split=args.split,
        size=size,
        seed=args.seed,
        workers=args.workers,
        progress=True,
    )
    out_path = resolve_path(output)
    save_calibration(out_path, cal)
    print("\n=== Calibration result ===")
    print(f"examples: {cal.n_examples} ({cal.split}, {len(cal.hops)} hops)  -> {out_path}")
    print(
        f"prior_weight={cal.prior_weight}  step_weight={cal.step_weight}  "
        f"llm_rerank_weight={cal.llm_rerank_weight}  abstain_threshold={cal.abstain_threshold}"
    )
    print(
        f"dev (top-1 path end): Hits@1={cal.dev_metrics.get('hits@1')}  "
        f"abstain={cal.dev_metrics.get('abstain_rate')}  "
        f"wrong={cal.dev_metrics.get('wrong_answered_rate')}"
    )
    if client is not None:
        print(
            f"LLM calls this run: api={client.usage.api_calls} cache_hits={client.usage.cache_hits}"
        )


if __name__ == "__main__":
    main()
