"""Small-sample feature calibration on the MetaQA dev split.

The hybrid heuristic path score is a convex combination of three [0,1] features
(`mean_prior`, `mean_rellex`, `path_lex`, see `src/search/features.py`) plus the
LLM rerank score. Instead of hand-picking the weights, we run the hybrid search
once on a small dev sample (default 50 questions), keep every candidate's
features + LLM rerank score, and grid-search offline over

    (prior_weight, step_weight, llm_rerank_weight, abstain_threshold)

using the top-1 path end as the prediction (the same rule as `SearchOnlyAnswerer`).
The abstain threshold is chosen with an objective that penalizes wrong answers:

    objective = Hits@1 - 0.5 * wrong_answered_rate

The calibrated weights + threshold are saved as JSON and can be loaded by
`scripts/run_hybrid.py --calibration <file>`.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.eval.runner import _subsample
from src.kg.metaqa import load_qa_split
from src.search.features import blend_heuristic
from src.search.hybrid import HybridConfig, HybridSearch

DEFAULT_PRIOR_WEIGHTS = (0.35, 0.5, 0.65, 0.7, 0.85, 1.0)
DEFAULT_STEP_WEIGHTS = (0.3, 0.45, 0.55, 0.7, 0.85, 1.0)
DEFAULT_RERANK_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
DEFAULT_THRESHOLDS = tuple(round(0.05 * i, 2) for i in range(0, 15))  # 0.00 .. 0.70
WRONG_PENALTY = 0.5


@dataclass
class CalibrationResult:
    prior_weight: float
    step_weight: float
    llm_rerank_weight: float
    abstain_threshold: float
    dev_metrics: dict = field(default_factory=dict)
    n_examples: int = 0
    split: str = "dev"
    seed: int = 42
    hops: tuple = (1, 2, 3)
    grid: dict = field(default_factory=dict)

    def search_updates(self) -> dict:
        return {
            "prior_weight": self.prior_weight,
            "step_weight": self.step_weight,
            "llm_rerank_weight": self.llm_rerank_weight,
            "abstain_threshold": self.abstain_threshold,
        }


def apply_calibration(hcfg: HybridConfig, cal: CalibrationResult) -> HybridConfig:
    hcfg.prior_weight = cal.prior_weight
    hcfg.step_weight = cal.step_weight
    hcfg.llm_rerank_weight = cal.llm_rerank_weight
    hcfg.abstain_threshold = cal.abstain_threshold
    return hcfg


def save_calibration(path: str | Path, cal: CalibrationResult) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(asdict(cal), ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def load_calibration(path: str | Path) -> CalibrationResult:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    hops = tuple(data.get("hops") or (1, 2, 3))
    return CalibrationResult(
        prior_weight=float(data["prior_weight"]),
        step_weight=float(data["step_weight"]),
        llm_rerank_weight=float(data["llm_rerank_weight"]),
        abstain_threshold=float(data.get("abstain_threshold", 0.0)),
        dev_metrics=dict(data.get("dev_metrics") or {}),
        n_examples=int(data.get("n_examples", 0)),
        split=str(data.get("split", "dev")),
        seed=int(data.get("seed", 42)),
        hops=hops,
        grid=dict(data.get("grid") or {}),
    )


def _pool_record(result) -> dict:
    """Compact per-question record used by the offline grid search."""
    cands = []
    for c in result.all_candidates:
        comp = c.components or {}
        cands.append(
            {
                "end": c.path.end.casefold(),
                "mean_prior": float(comp.get("mean_prior", 0.0)),
                "mean_rellex": float(comp.get("mean_rellex", 0.0)),
                "path_lex": float(comp.get("path_lex", 0.0)),
                "llm_score": c.llm_score,
            }
        )
    return {"candidates": cands}


def _score_candidate(c: dict, prior_weight: float, step_weight: float, rerank_weight: float) -> float:
    h = blend_heuristic(
        {
            "mean_prior": c["mean_prior"],
            "mean_rellex": c["mean_rellex"],
            "path_lex": c["path_lex"],
        },
        prior_weight,
        step_weight,
    )
    ls = c.get("llm_score")
    if ls is None:
        return h
    return (1.0 - rerank_weight) * h + rerank_weight * ls


def grid_search(
    pools: list[dict],
    *,
    prior_weights=DEFAULT_PRIOR_WEIGHTS,
    step_weights=DEFAULT_STEP_WEIGHTS,
    rerank_weights=DEFAULT_RERANK_WEIGHTS,
    thresholds=DEFAULT_THRESHOLDS,
    wrong_penalty: float = WRONG_PENALTY,
) -> tuple[dict, dict]:
    """Offline grid search over weights and abstain threshold.

    Returns `(best, best_metrics)` where `best` holds the chosen parameters.
    """
    n = len(pools)
    best: dict | None = None
    best_metrics: dict = {}
    for pw in prior_weights:
        for sw in step_weights:
            for rw in rerank_weights:
                # per-question top score + whether top-1 end is correct
                tops: list[tuple[float, bool]] = []
                for pool in pools:
                    cands = pool["candidates"]
                    gold = pool["gold"]
                    if not cands:
                        tops.append((0.0, False))
                        continue
                    scored = [
                        (_score_candidate(c, pw, sw, rw), c["end"]) for c in cands
                    ]
                    scored.sort(key=lambda x: x[0], reverse=True)
                    tops.append((scored[0][0], scored[0][1] in gold))
                for th in thresholds:
                    hits = abstains = wrongs = 0
                    for score, correct in tops:
                        if score < th:
                            abstains += 1
                        elif correct:
                            hits += 1
                        else:
                            wrongs += 1
                    hits1 = hits / n if n else 0.0
                    wrong_rate = wrongs / n if n else 0.0
                    objective = hits1 - wrong_penalty * wrong_rate
                    key = (round(objective, 6), -th)
                    if best is None or key > best["_key"]:
                        best = {
                            "_key": key,
                            "prior_weight": float(pw),
                            "step_weight": float(sw),
                            "llm_rerank_weight": float(rw),
                            "abstain_threshold": float(th),
                            "objective": round(objective, 4),
                        }
                        best_metrics = {
                            "n": n,
                            "hits@1": round(hits1, 4),
                            "abstain_rate": round(abstains / n if n else 0.0, 4),
                            "wrong_answered_rate": round(wrong_rate, 4),
                        }
    assert best is not None
    best.pop("_key", None)
    return best, best_metrics


def calibrate_search(
    search: HybridSearch,
    data_dir: str | Path,
    *,
    hops: tuple[int, ...] | list[int] = (1, 2, 3),
    split: str = "dev",
    size: int = 50,
    seed: int = 42,
    workers: int = 1,
    progress: bool = True,
) -> CalibrationResult:
    """Run the hybrid search on a small dev sample and fit weights + threshold."""
    hops = tuple(int(h) for h in hops)
    per_hop = max(1, int(size) // max(len(hops), 1))
    jobs: list[tuple[int, object]] = []
    for hop in hops:
        for ex in _subsample(load_qa_split(data_dir, hop, split), per_hop, seed):
            jobs.append((hop, ex))

    def run(job: tuple[int, object]) -> dict:
        hop, ex = job
        try:
            result = search.search(ex.question, ex.topic_entities, hop)
        except Exception:  # noqa: BLE001 - a failed search just yields an empty pool
            return {"candidates": [], "gold": {g.strip().casefold() for g in ex.answers}}
        rec = _pool_record(result)
        rec["gold"] = {g.strip().casefold() for g in ex.answers}
        return rec  # gold kept separate from candidates

    if workers > 1:
        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            pools = list(pool.map(run, jobs))
    else:
        pools = [run(job) for job in jobs]

    if progress:
        print(
            f"[calibrate] collected {len(pools)} {split} questions "
            f"({per_hop}/hop, hops={list(hops)})",
            flush=True,
        )

    has_llm_scores = any(
        c.get("llm_score") is not None for p in pools for c in p["candidates"]
    )
    rerank_weights = DEFAULT_RERANK_WEIGHTS if has_llm_scores else (0.0,)
    best, metrics = grid_search(pools, rerank_weights=rerank_weights)
    return CalibrationResult(
        prior_weight=best["prior_weight"],
        step_weight=best["step_weight"],
        llm_rerank_weight=best["llm_rerank_weight"],
        abstain_threshold=best["abstain_threshold"],
        dev_metrics=metrics,
        n_examples=len(pools),
        split=split,
        seed=seed,
        hops=hops,
        grid={
            "prior_weights": list(DEFAULT_PRIOR_WEIGHTS),
            "step_weights": list(DEFAULT_STEP_WEIGHTS),
            "rerank_weights": list(rerank_weights),
            "thresholds": list(DEFAULT_THRESHOLDS),
            "wrong_penalty": WRONG_PENALTY,
        },
    )
