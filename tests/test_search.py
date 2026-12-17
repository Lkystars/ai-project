#!/usr/bin/env python
"""Offline tests for the hybrid search components (no API key needed).

Run:  python tests/test_search.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.kg.metaqa import MetaQAGraph, QAExample
from src.pipeline import SearchOnlyAnswerer
from src.search.astar import astar_search
from src.search.features import (
    expand_steps,
    is_simple,
    lexical_score,
    path_prior_score,
    step_key,
)
from src.search.guide import HeuristicGuide
from src.search.hybrid import HybridConfig, HybridSearch
from src.search.mcts import mcts_search

QUESTION = "who directed the movies starred by Alice"
TOPIC = ("Alice",)
ANSWERS = {"Bob", "Carol"}

KB_LINES = [
    "M1|starred_actors|Alice",
    "M1|directed_by|Bob",
    "M1|has_genre|Drama",
    "M2|starred_actors|Alice",
    "M2|directed_by|Carol",
    "M2|has_genre|Comedy",
    "M3|directed_by|Bob",
    "M3|has_genre|Comedy",
]


def _graph() -> tuple[MetaQAGraph, tempfile.TemporaryDirectory]:
    tmp = tempfile.TemporaryDirectory()
    kb = Path(tmp.name) / "kb.txt"
    kb.write_text("\n".join(KB_LINES) + "\n", encoding="utf-8")
    return MetaQAGraph(kb), tmp


def _priors(graph: MetaQAGraph) -> dict[str, float]:
    return HeuristicGuide().relation_priors(QUESTION, sorted(graph.relations))


def test_features() -> None:
    assert lexical_score("who directed it", "X -directed_by-> Bob") > 0.5
    assert lexical_score("", "anything") == 0.0
    assert step_key("directed_by", True) == "rev:directed_by"
    assert is_simple(())
    # reverse steps make paths starting from a person possible
    graph, tmp = _graph()
    try:
        steps = expand_steps(graph, "Alice")
        assert len(steps) == 2 and all(s.reverse for s in steps)
        assert {s.dst for s in steps} == {"M1", "M2"}
    finally:
        tmp.cleanup()


def test_astar() -> None:
    graph, tmp = _graph()
    try:
        res = astar_search(graph, QUESTION, TOPIC, 2, _priors(graph), k_paths=5)
        assert len(res.paths) == 4  # total number of 2-step simple paths from Alice
        assert all(p.hop == 2 and is_simple(p.steps) for p in res.paths)
        ends = {p.end for p in res.paths}
        assert ANSWERS <= ends
        assert "Alice <-starred_actors- M1 -directed_by-> Bob" in {p.as_text() for p in res.paths}
    finally:
        tmp.cleanup()


def test_mcts() -> None:
    graph, tmp = _graph()
    try:
        res = mcts_search(graph, QUESTION, TOPIC, 2, _priors(graph), n_simulations=60, k_paths=10)
        assert res.paths, "MCTS should find at least one terminal path"
        assert all(p.hop == 2 and is_simple(p.steps) for p in res.paths)
        ends = {p.end for p in res.paths}
        assert ANSWERS <= ends
    finally:
        tmp.cleanup()


def test_ga_and_hybrid() -> None:
    graph, tmp = _graph()
    try:
        prior = _priors(graph)
        seeds = astar_search(graph, QUESTION, TOPIC, 2, prior, k_paths=5).paths
        from src.search.ga import GAConfig, genetic_refine

        ga = genetic_refine(graph, QUESTION, TOPIC, 2, prior, seeds, GAConfig(population_size=20, generations=10))
        assert ga.paths
        assert all(p.hop == 2 and is_simple(p.steps) for p in ga.paths)
        assert ANSWERS <= {p.end for p in ga.paths}
        assert ga.stats["best_fitness"] > 0

        search = HybridSearch(graph, llm_client=None, config=HybridConfig(seed=42))
        result = search.search(QUESTION, TOPIC, 2)
        assert result.candidates
        assert result.candidates[0].path.end in ANSWERS
        assert result.candidates[0].path.as_text() in result.trace["top_paths"]
        assert result.trace["prior_guide"] == "HeuristicGuide"
        # ablation switch: disabling every component yields no candidates
        none_cfg = HybridConfig(use_astar=False, use_mcts=False, use_ga=False)
        assert HybridSearch(graph, llm_client=None, config=none_cfg).search(QUESTION, TOPIC, 2).candidates == []

        ex = QAExample(question=QUESTION, topic_entities=TOPIC, answers=tuple(sorted(ANSWERS)))
        pred = SearchOnlyAnswerer(search).answer(ex, hop=2)
        assert not pred.abstain and pred.answers[0] in ANSWERS
        assert pred.evidence
    finally:
        tmp.cleanup()


def main() -> None:
    tests = [test_features, test_astar, test_mcts, test_ga_and_hybrid]
    for fn in tests:
        fn()
        print(f"[ok] {fn.__name__}")
    print(f"\nAll {len(tests)} search tests passed.")


if __name__ == "__main__":
    main()
