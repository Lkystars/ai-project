"""Candidate path enumeration over a MetaQAGraph (symbolic side of the pipeline).

MetaQA's KB is directed with movies as heads and persons/genres as tails, so
most person entities have only *incoming* edges. Traversal therefore follows
both outgoing and incoming edges; reverse traversal steps are tagged and
rendered as `A <-relation- B` (meaning the KB triple is `B -relation-> A`).
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from src.kg.metaqa import MetaQAGraph


@dataclass(frozen=True)
class Step:
    src: str
    relation: str
    dst: str
    reverse: bool = False  # True: KB triple is (dst, relation, src)


@dataclass(frozen=True)
class Path:
    steps: tuple[Step, ...]

    @property
    def start(self) -> str:
        return self.steps[0].src

    @property
    def end(self) -> str:
        return self.steps[-1].dst

    @property
    def hop(self) -> int:
        return len(self.steps)

    def as_text(self) -> str:
        """Human/LLM readable chain, e.g. `A -directed_by-> B` or `A <-starred_actors- B`."""
        parts = [self.steps[0].src]
        for st in self.steps:
            parts.append(f"<-{st.relation}-" if st.reverse else f"-{st.relation}->")
            parts.append(st.dst)
        return " ".join(parts)


def _next_steps(graph: MetaQAGraph, node: str) -> list[Step]:
    steps: list[Step] = []
    for rel, tail in graph.out_edges(node):
        steps.append(Step(node, rel, tail, reverse=False))
    for rel, head in graph.in_edges(node):
        steps.append(Step(node, rel, head, reverse=True))
    return steps


def enumerate_paths(
    graph: MetaQAGraph,
    starts: Iterable[str],
    max_hops: int,
    max_paths: int = 200,
    include_shorter: bool = True,
) -> list[Path]:
    """Breadth-first enumeration of simple paths (following edges in both directions).

    Args:
        graph: MetaQA graph index.
        starts: topic entities extracted from the question.
        max_hops: maximum path length (number of steps).
        max_paths: hard cap on the number of returned paths (guards path explosion).
        include_shorter: when False, only paths of exactly `max_hops` steps are returned.

    Returns:
        Paths in BFS order (shorter paths first), capped at `max_paths`.
    """
    if max_hops <= 0:
        return []
    paths: list[Path] = []
    frontier: list[tuple[str, tuple[Step, ...], frozenset[str]]] = [
        (start, (), frozenset({start})) for start in dict.fromkeys(starts)
    ]
    for _depth in range(1, max_hops + 1):
        if not frontier or len(paths) >= max_paths:
            break
        next_frontier: list[tuple[str, tuple[Step, ...], frozenset[str]]] = []
        for node, steps, visited in frontier:
            for step in _next_steps(graph, node):
                if step.dst in visited:
                    continue  # keep paths simple (no repeated entity)
                new_steps = steps + (step,)
                if include_shorter or len(new_steps) == max_hops:
                    paths.append(Path(new_steps))
                    if len(paths) >= max_paths:
                        break
                next_frontier.append((step.dst, new_steps, visited | {step.dst}))
            if len(paths) >= max_paths:
                break
        frontier = next_frontier
    return paths
