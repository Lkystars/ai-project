"""Lexical / heuristic features shared by the search components.

All scores live in [0, 1]. `step_semantic_score` blends the LLM relation prior
with a lexical match between question and relation name; `path_prior_score`
blends the mean step score with the lexical overlap between question and the
full path text.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from src.kg.paths import Path, Step

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    {
        "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
        "is", "are", "was", "were", "be", "been", "being", "am",
        "do", "does", "did", "has", "have", "had", "can", "could", "would", "will",
        "the", "a", "an", "of", "in", "on", "at", "to", "for", "from", "by", "with",
        "and", "or", "not", "that", "this", "these", "those", "it", "its", "their",
        "he", "she", "they", "them", "his", "her", "there", "as", "into", "than",
        "movie", "movies", "film", "films",
    }
)

# default weights
PRIOR_WEIGHT = 0.7      # inside a single step: LLM prior vs lexical relation match
STEP_WEIGHT = 0.55      # inside a full path: mean step score vs path-level lexical score


def _clip(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens; underscores split tokens (starred_actors -> starred actors)."""
    return _TOKEN_RE.findall(str(text).casefold().replace("_", " "))


def content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS}


def lexical_score(question: str, text: str) -> float:
    """Fraction of the question's content tokens that also appear in `text`."""
    q = content_tokens(question)
    if not q:
        return 0.0
    p = set(tokenize(text))
    return len(q & p) / len(q)


def step_key(relation: str, reverse: bool) -> str:
    return f"rev:{relation}" if reverse else relation


def step_lexical_score(question: str, relation: str, reverse: bool = False) -> float:
    """Fraction of the relation's name tokens that appear in the question."""
    q = content_tokens(question)
    r = set(tokenize(relation))
    if not q or not r:
        return 0.0
    return len(q & r) / len(r)


def step_semantic_score(
    question: str,
    step: Step,
    priors: dict[str, float] | None,
    prior_weight: float = PRIOR_WEIGHT,
) -> float:
    prior = (priors or {}).get(step_key(step.relation, step.reverse), 0.0)
    lex = step_lexical_score(question, step.relation, step.reverse)
    return _clip(prior_weight * prior + (1.0 - prior_weight) * lex)


def path_score_components(
    question: str,
    steps: Sequence[Step],
    priors: dict[str, float] | None,
) -> dict[str, float]:
    """Decompose the heuristic path score into its three linear features.

    All features live in [0, 1]:
    - `mean_prior`: average LLM relation prior along the path,
    - `mean_rellex`: average lexical overlap between relation names and the question,
    - `path_lex`: lexical overlap between the question and the full path text.

    The heuristic score is the convex combination
    `step_weight * (prior_weight * mean_prior + (1 - prior_weight) * mean_rellex)
     + (1 - step_weight) * path_lex`,
    which makes the weights directly calibratable (see `src/search/calibration.py`).
    """
    if not steps:
        return {"mean_prior": 0.0, "mean_rellex": 0.0, "path_lex": 0.0}
    n = len(steps)
    mean_prior = sum((priors or {}).get(step_key(s.relation, s.reverse), 0.0) for s in steps) / n
    mean_rellex = sum(step_lexical_score(question, s.relation, s.reverse) for s in steps) / n
    path_lex = lexical_score(question, Path(tuple(steps)).as_text())
    return {
        "mean_prior": _clip(mean_prior),
        "mean_rellex": _clip(mean_rellex),
        "path_lex": _clip(path_lex),
    }


def blend_heuristic(
    components: dict[str, float],
    prior_weight: float = PRIOR_WEIGHT,
    step_weight: float = STEP_WEIGHT,
) -> float:
    """Combine path features into the heuristic score in [0, 1]."""
    mean_step = prior_weight * components.get("mean_prior", 0.0) + (
        1.0 - prior_weight
    ) * components.get("mean_rellex", 0.0)
    return _clip(step_weight * mean_step + (1.0 - step_weight) * components.get("path_lex", 0.0))


def path_prior_score(
    question: str,
    steps: Sequence[Step],
    priors: dict[str, float] | None,
    prior_weight: float = PRIOR_WEIGHT,
    step_weight: float = STEP_WEIGHT,
) -> float:
    """Heuristic semantic score of a (partial or complete) path in [0, 1]."""
    if not steps:
        return 0.0
    return blend_heuristic(path_score_components(question, steps, priors), prior_weight, step_weight)


def expand_steps(graph, node: str) -> list[Step]:
    """All one-step continuations from `node` (both forward and reverse KB edges)."""
    steps = [Step(node, rel, tail, False) for rel, tail in graph.out_edges(node)]
    steps += [Step(node, rel, head, True) for rel, head in graph.in_edges(node)]
    return steps


def path_signature(path: Path) -> tuple:
    return tuple((s.src, s.relation, s.dst, s.reverse) for s in path.steps)


def is_simple(steps: Sequence[Step]) -> bool:
    """True when no entity is visited twice along the path."""
    if not steps:
        return True
    seen = {steps[0].src}
    for st in steps:
        if st.dst in seen:
            return False
        seen.add(st.dst)
    return True


def candidate_steps(
    graph,
    node: str,
    visited: Iterable[str],
    question: str,
    priors: dict[str, float] | None,
) -> list[Step]:
    """Legal next steps from `node`, sorted by descending step semantic score."""
    visited_set = set(visited)
    steps = [s for s in expand_steps(graph, node) if s.dst not in visited_set]
    steps.sort(key=lambda s: step_semantic_score(question, s, priors), reverse=True)
    return steps
