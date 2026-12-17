"""Semantic guidance for the search: LLM-backed guide + lexical fallback.

Two operations (both cached and batched):
- `relation_priors(question, relations)`: score each directed relation
  (`rel` forward, `rev:rel` reverse) as a plausible next step from the topic entity.
- `score_paths(question, path_texts)`: score candidate paths for answer support.
"""
from __future__ import annotations

from src.llm.deepseek_client import DeepSeekClient, LLMError
from src.search.features import lexical_score, step_key, step_lexical_score


class HeuristicGuide:
    """No-LLM fallback: lexical overlap only."""

    has_llm = False

    def relation_priors(self, question: str, relations: list[str]) -> dict[str, float]:
        priors: dict[str, float] = {}
        for rel in relations:
            lex = step_lexical_score(question, rel)
            priors[step_key(rel, False)] = lex
            priors[step_key(rel, True)] = lex
        return priors

    def score_paths(self, question: str, path_texts: list[str]) -> list[float]:
        return [lexical_score(question, text) for text in path_texts]


RELATION_PRIOR_SYSTEM = (
    "You help a symbolic search engine over the MetaQA movie knowledge base. "
    "Knowledge-base triples are mostly movie-oriented, e.g. "
    "`Kismet -directed_by-> William Dieterle`, `Kismet -starred_actors-> Actor`, "
    "`Kismet -has_genre-> Drama`, `Kismet -in_language-> English`. "
    "An option `R (F: X -R-> Y)` means a forward step from the topic entity X; "
    "`rev:R (R: X <-R- Y)` means a reverse step (the KB triple is Y -R-> X), used "
    "when the question starts from a person or another non-movie entity.\n"
    "Given a question, rate from 0.0 to 1.0 how likely EACH listed directed relation "
    "is the next step from the topic entity on a reasoning path to the answer. "
    "Rate every option.\n"
    'Respond ONLY with a JSON object: {"scores": {"directed_by": 0.1, "rev:directed_by": 0.9, ...}}'
)

PATH_RERANK_SYSTEM = (
    "You are a judge for a knowledge-graph question answering system over the MetaQA "
    "movie knowledge base. The notation `A -rel-> B` is a KB triple; "
    "`A <-rel- B` is the same triple read in reverse (B -rel-> A).\n"
    "Given a question and a numbered list of candidate reasoning paths, rate from 0.0 "
    "to 1.0 how well each path provides evidence for answering the question "
    "(0 = irrelevant or does not fit the question constraints; 1 = directly supports "
    "the correct answer at the path end).\n"
    'Respond ONLY with a JSON object: {"scores": [{"id": 1, "score": 0.9}, ...]}'
)


def _clamp_score(value) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


class LLMGuide(HeuristicGuide):
    """DeepSeek-backed semantic guide. Falls back to lexical heuristics on API errors."""

    has_llm = True

    def __init__(self, client: DeepSeekClient, max_batch: int = 20):
        self.client = client
        self.max_batch = max_batch
        self._relation_cache: dict[tuple[str, tuple[str, ...]], dict[str, float]] = {}
        self._path_cache: dict[tuple[str, str], float] = {}

    def relation_priors(self, question: str, relations: list[str]) -> dict[str, float]:
        cache_key = (question, tuple(sorted(relations)))
        if cache_key in self._relation_cache:
            return dict(self._relation_cache[cache_key])

        options = []
        for rel in sorted(relations):
            options.append(f"{rel} (F: X -{rel}-> Y)")
            options.append(f"rev:{rel} (R: X <-{rel}- Y)")
        messages = [
            {"role": "system", "content": RELATION_PRIOR_SYSTEM},
            {
                "role": "user",
                "content": f"Question: {question}\n\nOptions:\n" + "\n".join(f"- {o}" for o in options),
            },
        ]
        try:
            payload = self.client.chat_json(messages, purpose="relation_prior")
            raw = payload.get("scores")
        except LLMError:
            return super().relation_priors(question, relations)

        if not isinstance(raw, dict):
            return super().relation_priors(question, relations)

        priors: dict[str, float] = {}
        for rel in relations:
            for rev in (False, True):
                key = step_key(rel, rev)
                value = raw.get(key)
                if value is None:  # tolerate models that omit the rev: prefix for forward keys
                    value = raw.get(rel) if not rev else None
                priors[key] = _clamp_score(value)
        self._relation_cache[cache_key] = dict(priors)
        return priors

    def score_paths(self, question: str, path_texts: list[str]) -> list[float]:
        results: list[float] = [0.0] * len(path_texts)
        pending: list[tuple[int, str]] = []
        for i, text in enumerate(path_texts):
            cached = self._path_cache.get((question, text))
            if cached is not None:
                results[i] = cached
            else:
                pending.append((i, text))

        for start in range(0, len(pending), self.max_batch):
            batch = pending[start:start + self.max_batch]
            lines = "\n".join(f"[{j}] {text}" for j, (_, text) in enumerate(batch, 1))
            messages = [
                {"role": "system", "content": PATH_RERANK_SYSTEM},
                {"role": "user", "content": f"Question: {question}\n\nCandidate paths:\n{lines}"},
            ]
            try:
                payload = self.client.chat_json(messages, purpose="path_rerank")
            except LLMError:
                for i, text in batch:
                    results[i] = lexical_score(question, text)
                continue
            scores = payload.get("scores")
            scored: dict[int, float] = {}
            if isinstance(scores, list):
                for item in scores:
                    if isinstance(item, dict):
                        try:
                            scored[int(item.get("id"))] = _clamp_score(item.get("score"))
                        except (TypeError, ValueError):
                            continue
            elif isinstance(scores, dict):
                for k, v in scores.items():
                    try:
                        scored[int(k)] = _clamp_score(v)
                    except (TypeError, ValueError):
                        continue
            for j, (i, text) in enumerate(batch, 1):
                value = scored.get(j, lexical_score(question, text))
                self._path_cache[(question, text)] = value
                results[i] = value
        return results
