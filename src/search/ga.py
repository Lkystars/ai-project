"""Genetic-algorithm refinement over the candidate path pool.

Chromosome = a complete, simple path of exactly `max_hops` steps.
- Fitness: `path_prior_score` (LLM relation prior + lexical question/path overlap).
- Selection: tournament.
- Crossover: single-point splice at a shared entity at the same depth.
- Mutation: regenerate a suffix of the path with a prior-weighted random walk.
- Elitism: keep the best `elitism_ratio` fraction unchanged.

No LLM calls are made here; the relation priors are passed in.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from src.kg.metaqa import MetaQAGraph
from src.kg.paths import Path, Step
from src.search.astar import SearchResult
from src.search.features import (
    candidate_steps,
    is_simple,
    path_prior_score,
    path_signature,
    step_semantic_score,
)


@dataclass
class GAConfig:
    population_size: int = 30
    generations: int = 20
    tournament_size: int = 3
    crossover_rate: float = 0.8
    mutation_rate: float = 0.2
    elitism_ratio: float = 0.2
    random_seed: int = 42
    random_walk_top_k: int = 10
    random_walk_floor: float = 0.05


def _dedupe(paths: list[Path], max_hops: int) -> list[Path]:
    out: list[Path] = []
    seen: set[tuple] = set()
    for p in paths:
        if p.hop != max_hops or not is_simple(p.steps):
            continue
        sig = path_signature(p)
        if sig not in seen:
            seen.add(sig)
            out.append(p)
    return out


def _weighted_choice(steps: list[Step], question: str, priors: dict[str, float], rng: random.Random) -> Step:
    weights = [step_semantic_score(question, s, priors) + 1e-3 for s in steps]
    return rng.choices(steps, weights=weights, k=1)[0]


def _random_walk(
    graph: MetaQAGraph,
    question: str,
    topic_entities,
    max_hops: int,
    priors: dict[str, float],
    rng: random.Random,
    cfg: GAConfig,
    start_steps: tuple[Step, ...] = (),
    node: str = "",
    visited: frozenset[str] = frozenset(),
) -> Path | None:
    """Complete a partial path to `max_hops` steps using a prior-weighted random walk."""
    steps = start_steps
    if not steps:
        starts = list(dict.fromkeys(topic_entities))
        if not starts:
            return None
        start = rng.choice(starts)
        cands = candidate_steps(graph, start, {start}, question, priors)
        if not cands:
            return None
        cands = cands[: cfg.random_walk_top_k] or cands
        step = _weighted_choice(cands, question, priors, rng)
        steps = (step,)
        node = step.dst
        visited = frozenset({start, step.dst})
    while len(steps) < max_hops:
        cands = candidate_steps(graph, node, visited, question, priors)
        if not cands:
            return None
        step = _weighted_choice(cands[: cfg.random_walk_top_k], question, priors, rng)
        steps = steps + (step,)
        node = step.dst
        visited = visited | {step.dst}
    if len(steps) != max_hops or not is_simple(steps):
        return None
    return Path(steps)


def _tournament(scored: list[tuple[float, Path]], rng: random.Random, size: int) -> Path:
    contenders = rng.sample(scored, k=min(size, len(scored)))
    return max(contenders, key=lambda item: item[0])[1]


def _crossover(p1: Path, p2: Path, rng: random.Random) -> Path:
    n = len(p1.steps)
    if n < 2:
        return p1
    positions = list(range(1, n))
    rng.shuffle(positions)
    for i in positions:
        # node after `i` steps: p1 ends at p1.steps[i-1].dst; p2 continues from p2.steps[i].src
        if p1.steps[i - 1].dst == p2.steps[i].src:
            child_steps = p1.steps[:i] + p2.steps[i:]
            if is_simple(child_steps):
                return Path(child_steps)
    return p1


def _mutate(
    path: Path,
    graph: MetaQAGraph,
    question: str,
    topic_entities,
    max_hops: int,
    priors: dict[str, float],
    rng: random.Random,
    cfg: GAConfig,
) -> Path:
    n = len(path.steps)
    i = rng.randrange(n)  # keep the first i steps, regenerate the rest
    prefix = path.steps[:i]
    if i == 0:
        suffix_path = _random_walk(graph, question, topic_entities, max_hops, priors, rng, cfg)
        return suffix_path if suffix_path is not None else path
    node = prefix[-1].dst
    visited = frozenset({prefix[0].src} | {st.dst for st in prefix})
    new_path = _random_walk(
        graph, question, topic_entities, max_hops, priors, rng, cfg,
        start_steps=prefix, node=node, visited=visited,
    )
    return new_path if new_path is not None else path


def genetic_refine(
    graph: MetaQAGraph,
    question: str,
    topic_entities,
    max_hops: int,
    priors: dict[str, float],
    seed_paths: list[Path],
    cfg: GAConfig | None = None,
) -> SearchResult:
    cfg = cfg or GAConfig()
    rng = random.Random(cfg.random_seed)
    if max_hops <= 0:
        return SearchResult([], {"generations": 0, "population": 0})

    # ---------- initialization: valid seeds + prior-weighted random walks
    population = _dedupe(list(seed_paths), max_hops)
    attempts = 0
    while len(population) < cfg.population_size and attempts < cfg.population_size * 30:
        attempts += 1
        p = _random_walk(graph, question, topic_entities, max_hops, priors, rng, cfg)
        if p is not None and path_signature(p) not in {path_signature(x) for x in population}:
            population.append(p)
    if not population:
        return SearchResult([], {"generations": 0, "population": 0, "init_valid": 0})

    fitness_cache: dict[tuple, float] = {}

    def fitness(p: Path) -> float:
        sig = path_signature(p)
        if sig not in fitness_cache:
            fitness_cache[sig] = path_prior_score(question, p.steps, priors)
        return fitness_cache[sig]

    best_history: list[float] = []
    for _gen in range(cfg.generations):
        scored = sorted(((fitness(p), p) for p in population), key=lambda item: item[0], reverse=True)
        best_history.append(scored[0][0])
        elite_count = max(1, int(round(cfg.elitism_ratio * cfg.population_size)))
        new_pop: list[Path] = [p for _, p in scored[:elite_count]]

        while len(new_pop) < cfg.population_size:
            parent1 = _tournament(scored, rng, cfg.tournament_size)
            parent2 = _tournament(scored, rng, cfg.tournament_size)
            child = _crossover(parent1, parent2, rng) if rng.random() < cfg.crossover_rate else parent1
            if rng.random() < cfg.mutation_rate:
                child = _mutate(child, graph, question, topic_entities, max_hops, priors, rng, cfg)
            new_pop.append(child)

        population = _dedupe(new_pop, max_hops)

    final_scored = sorted(((fitness(p), p) for p in population), key=lambda item: item[0], reverse=True)
    k_paths = cfg.population_size
    stats = {
        "generations": cfg.generations,
        "population": len(population),
        "init_valid": len(_dedupe(list(seed_paths), max_hops)),
        "best_fitness": round(best_history[-1], 4) if best_history else 0.0,
        "initial_best_fitness": round(best_history[0], 4) if best_history else 0.0,
    }
    return SearchResult([p for _, p in final_scored[:k_paths]], stats)
