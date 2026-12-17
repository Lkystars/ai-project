"""A*-style best-first path search with an LLM-semantic heuristic.

Heuristic for a partial path:  f = remaining_hops + heuristic_weight * (1 - score)
where `score` in [0, 1] is `path_prior_score` (LLM relation prior + lexical match)
and `remaining_hops = max_hops - len(path)`. Search pops the lowest f; complete
paths (length == max_hops) are collected in the order they are popped, up to
`k_paths` goals.
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field

from src.kg.metaqa import MetaQAGraph
from src.kg.paths import Path, Step
from src.search.features import candidate_steps, path_prior_score


@dataclass
class SearchResult:
    paths: list[Path]
    stats: dict = field(default_factory=dict)


def _priority(
    steps: tuple[Step, ...],
    max_hops: int,
    question: str,
    priors: dict[str, float],
    heuristic_weight: float,
) -> float:
    remaining = max_hops - len(steps)
    semantic = path_prior_score(question, steps, priors)
    return remaining + heuristic_weight * (1.0 - semantic)


def astar_search(
    graph: MetaQAGraph,
    question: str,
    topic_entities,
    max_hops: int,
    priors: dict[str, float],
    *,
    heuristic_weight: float = 1.0,
    k_paths: int = 10,
    max_expansions: int = 800,
    branch_limit: int = 15,
) -> SearchResult:
    if max_hops <= 0:
        return SearchResult([], {"expansions": 0, "generated": 0, "found": 0})

    counter = itertools.count()
    heap: list[tuple[float, int, tuple[Step, ...], str, frozenset[str]]] = []
    generated = 0

    # initial frontier: one step from each topic entity
    for start in dict.fromkeys(topic_entities):
        visited = frozenset({start})
        for step in candidate_steps(graph, start, visited, question, priors)[:branch_limit]:
            steps = (step,)
            p = _priority(steps, max_hops, question, priors, heuristic_weight)
            heapq.heappush(heap, (p, next(counter), steps, step.dst, visited | {step.dst}))
            generated += 1

    found: list[Path] = []
    expansions = 0
    while heap and len(found) < k_paths and expansions < max_expansions:
        _, _, steps, node, visited = heapq.heappop(heap)
        if len(steps) == max_hops:
            found.append(Path(steps))
            continue
        expansions += 1
        cands = candidate_steps(graph, node, visited, question, priors)[:branch_limit]
        for step in cands:
            new_steps = steps + (step,)
            p = _priority(new_steps, max_hops, question, priors, heuristic_weight)
            heapq.heappush(heap, (p, next(counter), new_steps, step.dst, visited | {step.dst}))
            generated += 1
        if len(heap) > 20000:  # memory guard for pathological branching
            heap = heapq.nsmallest(max_expansions * 2, heap)
            heapq.heapify(heap)

    return SearchResult(found, {"expansions": expansions, "generated": generated, "found": len(found)})
