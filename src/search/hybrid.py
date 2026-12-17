"""Hybrid search orchestration: A* + MCTS + GA driven by one LLM semantic guide.

Flow per question:
1. relation priors (1 LLM call, batched over all directed relations);
2. A* collects top-k semantic paths; MCTS collects top-k visited paths (reusing priors);
3. GA refines the union of the two candidate pools;
4. candidate paths are re-ranked (LLM path scorer + heuristic score) and the top
   `final_k` paths are returned as evidence for the answer generator.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.kg.metaqa import MetaQAGraph
from src.kg.paths import Path
from src.search.astar import astar_search
from src.search.features import (
    PRIOR_WEIGHT,
    STEP_WEIGHT,
    blend_heuristic,
    path_score_components,
    path_signature,
)
from src.search.ga import GAConfig, genetic_refine
from src.search.guide import HeuristicGuide, LLMGuide
from src.search.mcts import mcts_search


@dataclass
class HybridConfig:
    use_astar: bool = True
    use_mcts: bool = True
    use_ga: bool = True
    use_llm_prior: bool = True
    use_llm_rerank: bool = True
    astar_k: int = 10
    astar_heuristic_weight: float = 1.0
    astar_max_expansions: int = 800
    astar_branch_limit: int = 15
    mcts_k: int = 10
    mcts_simulations: int = 40
    mcts_c: float = 1.5
    ga_population: int = 30
    ga_generations: int = 20
    ga_tournament_size: int = 3
    ga_crossover_rate: float = 0.8
    ga_mutation_rate: float = 0.2
    ga_elitism_ratio: float = 0.2
    final_k: int = 8
    rerank_candidates: int = 15
    llm_rerank_weight: float = 0.5
    prior_weight: float = PRIOR_WEIGHT
    step_weight: float = STEP_WEIGHT
    abstain_threshold: float = 0.0
    seed: int = 42

    @classmethod
    def from_dict(cls, data: dict) -> "HybridConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in (data or {}).items() if k in known})


@dataclass
class Candidate:
    path: Path
    score: float
    source: str
    llm_score: float | None = None
    components: dict = field(default_factory=dict)


@dataclass
class HybridResult:
    candidates: list[Candidate] = field(default_factory=list)
    trace: dict = field(default_factory=dict)
    # all re-ranked candidates (before truncation to `final_k`), used for evidence packing
    # and offline weight calibration
    all_candidates: list[Candidate] = field(default_factory=list)


class HybridSearch:
    def __init__(
        self,
        graph: MetaQAGraph,
        llm_client=None,
        config: HybridConfig | None = None,
    ):
        self.graph = graph
        self.cfg = config or HybridConfig()
        self.relations = sorted(graph.relations)
        if llm_client is not None and self.cfg.use_llm_prior:
            self.prior_guide = LLMGuide(llm_client)
        else:
            self.prior_guide = HeuristicGuide()
        if llm_client is not None and self.cfg.use_llm_rerank:
            self.rerank_guide = LLMGuide(llm_client)
        else:
            self.rerank_guide = HeuristicGuide()

    def search(self, question: str, topic_entities, hop: int) -> HybridResult:
        max_hops = max(int(hop), 1)
        priors = self.prior_guide.relation_priors(question, self.relations)
        trace: dict = {"prior_guide": type(self.prior_guide).__name__}

        # ---------------- stage 1: candidate generation (A* / MCTS)
        pool: dict[tuple, tuple[Path, str]] = {}

        def add_paths(paths: list[Path], source: str) -> None:
            for p in paths:
                sig = path_signature(p)
                if sig not in pool:
                    pool[sig] = (p, source)

        if self.cfg.use_astar:
            res = astar_search(
                self.graph, question, topic_entities, max_hops, priors,
                heuristic_weight=self.cfg.astar_heuristic_weight,
                k_paths=self.cfg.astar_k,
                max_expansions=self.cfg.astar_max_expansions,
                branch_limit=self.cfg.astar_branch_limit,
            )
            add_paths(res.paths, "astar")
            trace["astar"] = res.stats
        if self.cfg.use_mcts:
            res = mcts_search(
                self.graph, question, topic_entities, max_hops, priors,
                n_simulations=self.cfg.mcts_simulations,
                c_puct=self.cfg.mcts_c,
                k_paths=self.cfg.mcts_k,
            )
            add_paths(res.paths, "mcts")
            trace["mcts"] = res.stats

        # ---------------- stage 2: genetic refinement
        if self.cfg.use_ga:
            seeds = [p for p, _ in pool.values()]
            ga_cfg = GAConfig(
                population_size=self.cfg.ga_population,
                generations=self.cfg.ga_generations,
                tournament_size=self.cfg.ga_tournament_size,
                crossover_rate=self.cfg.ga_crossover_rate,
                mutation_rate=self.cfg.ga_mutation_rate,
                elitism_ratio=self.cfg.ga_elitism_ratio,
                random_seed=self.cfg.seed,
            )
            res = genetic_refine(self.graph, question, topic_entities, max_hops, priors, seeds, ga_cfg)
            for p in res.paths:
                sig = path_signature(p)
                if sig not in pool:
                    pool[sig] = (p, "ga")
                elif pool[sig][1] != "ga":
                    pool[sig] = (pool[sig][0], f"{pool[sig][1]}+ga")
            trace["ga"] = res.stats

        if not pool:
            trace["n_candidates"] = 0
            return HybridResult([], trace)

        # ---------------- stage 3: heuristic + LLM re-ranking
        components = {
            sig: path_score_components(question, p.steps, priors) for sig, (p, _) in pool.items()
        }
        heuristic = {
            sig: blend_heuristic(comp, self.cfg.prior_weight, self.cfg.step_weight)
            for sig, comp in components.items()
        }
        ordered = sorted(pool.items(), key=lambda kv: heuristic[kv[0]], reverse=True)
        top_for_rerank = ordered[: self.cfg.rerank_candidates]

        if self.rerank_guide.has_llm and top_for_rerank:
            texts = [p.as_text() for _, (p, _) in top_for_rerank]
            llm_scores = self.rerank_guide.score_paths(question, texts)
        else:
            llm_scores = None

        w = self.cfg.llm_rerank_weight
        rerank_list = []
        for idx, (sig, (p, source)) in enumerate(top_for_rerank):
            h = heuristic[sig]
            if llm_scores is not None:
                ls = llm_scores[idx]
                score = (1.0 - w) * h + w * ls
            else:
                ls = None
                score = h
            rerank_list.append(
                Candidate(
                    p, round(score, 4), source,
                    None if ls is None else round(ls, 4),
                    components=dict(components[sig]),
                )
            )
        rerank_list.sort(key=lambda c: c.score, reverse=True)

        trace["n_candidates"] = len(pool)
        trace["rerank_guide"] = type(self.rerank_guide).__name__
        trace["weights"] = {
            "prior_weight": self.cfg.prior_weight,
            "step_weight": self.cfg.step_weight,
            "llm_rerank_weight": self.cfg.llm_rerank_weight,
        }
        trace["top_scores"] = [c.score for c in rerank_list[: self.cfg.final_k]]
        trace["top_paths"] = [c.path.as_text() for c in rerank_list[: self.cfg.final_k]]
        trace["top_sources"] = [c.source for c in rerank_list[: self.cfg.final_k]]

        return HybridResult(rerank_list[: self.cfg.final_k], trace, rerank_list)
