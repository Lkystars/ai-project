"""Monte-Carlo tree search over prefix paths.

- Selection: PUCT-style UCB using the LLM-semantic prior of each child node.
- Expansion: try the highest-prior untried step.
- Simulation: greedy rollout to `max_hops` using the same priors (no extra LLM calls).
- Reward: `path_prior_score` of the completed path (0 if the rollout dead-ends).

The relation priors are computed once per question, so MCTS adds no API calls.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from src.kg.metaqa import MetaQAGraph
from src.kg.paths import Path, Step
from src.search.astar import SearchResult
from src.search.features import (
    candidate_steps,
    expand_steps,
    is_simple,
    path_prior_score,
    path_signature,
    step_semantic_score,
)


@dataclass
class _Node:
    steps: tuple[Step, ...]
    node: str
    visited: frozenset[str]
    untried: list[Step] = field(default_factory=list)
    children: dict[tuple, "_Node"] = field(default_factory=dict)
    parent: "_Node | None" = None
    prior: float = 0.0
    visits: int = 0
    value_sum: float = 0.0

    @property
    def q(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0


def _initial_candidates(
    graph: MetaQAGraph, topic_entities, question: str, priors: dict[str, float]
) -> list[Step]:
    steps: list[Step] = []
    seen: set[tuple] = set()
    for start in dict.fromkeys(topic_entities):
        for step in expand_steps(graph, start):
            if step.dst == start:
                continue
            sig = (step.src, step.relation, step.dst, step.reverse)
            if sig not in seen:
                seen.add(sig)
                steps.append(step)
    steps.sort(key=lambda s: step_semantic_score(question, s, priors), reverse=True)
    return steps


def _frontier(
    graph: MetaQAGraph,
    topic_entities,
    question: str,
    priors: dict[str, float],
    node_state: _Node,
) -> list[Step]:
    if not node_state.steps:  # root
        return _initial_candidates(graph, topic_entities, question, priors)
    return candidate_steps(graph, node_state.node, node_state.visited, question, priors)


def _rollout(
    graph: MetaQAGraph,
    steps: tuple[Step, ...],
    node: str,
    visited: frozenset[str],
    max_hops: int,
    question: str,
    priors: dict[str, float],
) -> float:
    cur_steps, cur_node, cur_visited = steps, node, visited
    while len(cur_steps) < max_hops:
        cands = candidate_steps(graph, cur_node, cur_visited, question, priors)
        if not cands:
            return 0.0
        step = cands[0]
        cur_steps = cur_steps + (step,)
        cur_node = step.dst
        cur_visited = cur_visited | {step.dst}
    return path_prior_score(question, cur_steps, priors)


def _backpropagate(node: _Node, reward: float) -> None:
    cur: _Node | None = node
    while cur is not None:
        cur.visits += 1
        cur.value_sum += reward
        cur = cur.parent


def mcts_search(
    graph: MetaQAGraph,
    question: str,
    topic_entities,
    max_hops: int,
    priors: dict[str, float],
    *,
    n_simulations: int = 40,
    c_puct: float = 1.5,
    k_paths: int = 10,
) -> SearchResult:
    if max_hops <= 0:
        return SearchResult([], {"simulations": 0, "tree_nodes": 0, "terminal_paths": 0})

    root = _Node(steps=(), node="", visited=frozenset())
    root.untried = _frontier(graph, topic_entities, question, priors, root)
    tree_nodes = 1
    completed_rewards: list[float] = []

    for _ in range(n_simulations):
        if not root.untried and not root.children:
            break

        # 1) selection
        node = root
        while len(node.steps) < max_hops and not node.untried and node.children:
            best_child, best_ucb = None, -float("inf")
            for child in node.children.values():
                ucb = child.q + c_puct * child.prior * math.sqrt(max(node.visits, 1)) / (1 + child.visits)
                if ucb > best_ucb:
                    best_child, best_ucb = child, ucb
            if best_child is None:
                break
            node = best_child

        # 2) expansion
        if len(node.steps) < max_hops and node.untried:
            step = node.untried.pop(0)
            if not node.steps:
                visited = frozenset({step.src, step.dst})
            else:
                visited = node.visited | {step.dst}
            child_steps = node.steps + (step,)
            child = _Node(
                steps=child_steps,
                node=step.dst,
                visited=visited,
                parent=node,
                prior=max(path_prior_score(question, child_steps, priors), 1e-3),
            )
            if len(child.steps) < max_hops:
                child.untried = _frontier(graph, topic_entities, question, priors, child)
            node.children[(step.src, step.relation, step.dst, step.reverse)] = child
            tree_nodes += 1
            node = child

        # 3) simulation + 4) backpropagation
        reward = _rollout(graph, node.steps, node.node, node.visited, max_hops, question, priors)
        _backpropagate(node, reward)
        if len(node.steps) == max_hops:
            completed_rewards.append(reward)

    # collect terminal paths in the tree, ranked by visits then mean value
    terminal: list[_Node] = []

    def _collect(cur: _Node) -> None:
        if len(cur.steps) == max_hops:
            terminal.append(cur)
            return
        for ch in cur.children.values():
            _collect(ch)

    _collect(root)
    terminal.sort(key=lambda n: (n.visits, n.q), reverse=True)

    paths: list[Path] = []
    seen: set[tuple] = set()
    for n in terminal:
        sig = path_signature(Path(n.steps))
        if sig in seen:
            continue
        seen.add(sig)
        paths.append(Path(n.steps))
        if len(paths) >= k_paths:
            break

    return SearchResult(
        paths,
        {
            "simulations": n_simulations,
            "tree_nodes": tree_nodes,
            "terminal_paths": len(terminal),
            "max_reward": max(completed_rewards, default=0.0),
        },
    )
