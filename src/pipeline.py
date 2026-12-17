"""QA answerers used by experiments (answerers share one small interface).

`Prediction` is the unit the evaluator consumes; every answerer returns one
prediction per question, never raising on model failures (it abstains instead).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from src.kg.metaqa import MetaQAGraph, QAExample
from src.kg.paths import enumerate_paths
from src.llm.deepseek_client import DeepSeekClient, LLMError
from src.llm.prompts import contrastive_kg_messages, direct_answer_messages, kg_rag_messages
from src.search.hybrid import HybridConfig, HybridResult, HybridSearch


@dataclass
class Prediction:
    answers: list[str] = field(default_factory=list)
    abstain: bool = False
    evidence: list[str] = field(default_factory=list)
    raw: str = ""
    n_llm_calls: int = 0
    latency_s: float = 0.0
    trace: dict = field(default_factory=dict)


def _as_str_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        if isinstance(item, (str, int, float)):
            text = str(item).strip()
            if text:
                out.append(text)
    return out


def _parse_answer_payload(payload: dict) -> Prediction:
    answers = _as_str_list(payload.get("answer", payload.get("answers")))
    abstain = bool(payload.get("abstain", False))
    if not answers:
        abstain = True
    return Prediction(answers=answers, abstain=abstain)


class DirectLLMAnswerer:
    """Baseline 1: ask the LLM directly, without any knowledge-graph context."""

    name = "direct_llm"

    def __init__(self, client: DeepSeekClient):
        self.client = client

    def answer(self, example: QAExample, hop: int = 0) -> Prediction:
        calls_before = self.client.thread_calls()
        t0 = time.perf_counter()
        try:
            payload = self.client.chat_json(
                direct_answer_messages(example.question), purpose="direct_llm"
            )
            pred = _parse_answer_payload(payload)
            pred.raw = str(payload)
        except LLMError as exc:
            pred = Prediction(abstain=True, raw=f"LLM_ERROR: {exc}")
        pred.n_llm_calls = self.client.thread_calls() - calls_before
        pred.latency_s = time.perf_counter() - t0
        return pred


class SimpleKGRAGAnswerer:
    """Baseline 2: enumerate KG paths up to `hop` and let the LLM answer from them."""

    name = "kg_rag"

    def __init__(self, graph: MetaQAGraph, client: DeepSeekClient, max_paths: int = 200):
        self.graph = graph
        self.client = client
        self.max_paths = max_paths

    def answer(self, example: QAExample, hop: int = 1) -> Prediction:
        calls_before = self.client.thread_calls()
        t0 = time.perf_counter()
        hop = max(int(hop), 1)
        paths = enumerate_paths(
            self.graph,
            example.topic_entities,
            max_hops=hop,
            max_paths=self.max_paths,
            include_shorter=(hop == 1),
        )
        if not paths:
            pred = Prediction(abstain=True, raw="NO_PATHS")
            pred.n_llm_calls = self.client.thread_calls() - calls_before
            pred.latency_s = time.perf_counter() - t0
            return pred

        path_texts = [p.as_text() for p in paths]
        try:
            payload = self.client.chat_json(
                kg_rag_messages(example.question, path_texts), purpose="kg_rag"
            )
            pred = _parse_answer_payload(payload)
            evidence_idx = payload.get("evidence", [])
            if isinstance(evidence_idx, int):
                evidence_idx = [evidence_idx]
            if isinstance(evidence_idx, list):
                pred.evidence = [
                    path_texts[i - 1]
                    for i in evidence_idx
                    if isinstance(i, int) and 1 <= i <= len(path_texts)
                ]
            pred.raw = str(payload)
        except LLMError as exc:
            pred = Prediction(abstain=True, raw=f"LLM_ERROR: {exc}")
        pred.n_llm_calls = self.client.thread_calls() - calls_before
        pred.latency_s = time.perf_counter() - t0
        return pred


def _answer_from_paths(
    client: DeepSeekClient,
    question: str,
    path_texts: list[str],
    *,
    purpose: str,
    calls_before: int,
    t0: float,
    trace: dict | None = None,
) -> Prediction:
    """Shared evidence-constrained answer step for search-based answerers."""
    if not path_texts:
        pred = Prediction(abstain=True, raw="NO_PATHS", trace=dict(trace or {}))
        pred.n_llm_calls = client.thread_calls() - calls_before
        pred.latency_s = time.perf_counter() - t0
        return pred
    try:
        payload = client.chat_json(kg_rag_messages(question, path_texts), purpose=purpose)
        pred = _parse_answer_payload(payload)
        evidence_idx = payload.get("evidence", [])
        if isinstance(evidence_idx, int):
            evidence_idx = [evidence_idx]
        if isinstance(evidence_idx, list):
            pred.evidence = [
                path_texts[i - 1]
                for i in evidence_idx
                if isinstance(i, int) and 1 <= i <= len(path_texts)
            ]
        pred.raw = str(payload)
    except LLMError as exc:
        pred = Prediction(abstain=True, raw=f"LLM_ERROR: {exc}")
    pred.trace = dict(trace or {})
    pred.n_llm_calls = client.thread_calls() - calls_before
    pred.latency_s = time.perf_counter() - t0
    return pred


class HybridAnswerer:
    """Full method: hybrid path search (A*/MCTS/GA + LLM guidance) + evidence answer."""

    name = "hybrid"

    def __init__(self, search: HybridSearch, client: DeepSeekClient):
        self.search = search
        self.client = client

    def answer(self, example: QAExample, hop: int = 1) -> Prediction:
        calls_before = self.client.thread_calls()
        t0 = time.perf_counter()
        hop = max(int(hop), 1)
        try:
            result: HybridResult = self.search.search(example.question, example.topic_entities, hop)
            trace = dict(result.trace)
            path_texts = [c.path.as_text() for c in result.candidates]
        except Exception as exc:  # noqa: BLE001 - never crash an evaluation run
            pred = Prediction(abstain=True, raw=f"SEARCH_ERROR: {exc}")
            pred.n_llm_calls = self.client.thread_calls() - calls_before
            pred.latency_s = time.perf_counter() - t0
            return pred
        return _answer_from_paths(
            self.client, example.question, path_texts,
            purpose="hybrid_answer", calls_before=calls_before, t0=t0, trace=trace,
        )


class SearchOnlyAnswerer:
    """Offline ablation/debug answerer: no answer-generation LLM, answer = top path end."""

    name = "search_only"

    def __init__(self, search: HybridSearch):
        self.search = search

    def answer(self, example: QAExample, hop: int = 1) -> Prediction:
        t0 = time.perf_counter()
        hop = max(int(hop), 1)
        result = self.search.search(example.question, example.topic_entities, hop)
        trace = dict(result.trace)
        if not result.candidates:
            trace["confidence"] = 0.0
            return Prediction(abstain=True, raw="NO_CANDIDATES", trace=trace,
                              latency_s=time.perf_counter() - t0)
        top = result.candidates[0]
        trace["confidence"] = float(top.score)
        return Prediction(
            answers=[top.path.end], abstain=False,
            evidence=[c.path.as_text() for c in result.candidates[:3]],
            raw="search_only", trace=trace,
            latency_s=time.perf_counter() - t0,
        )


class CalibratedContrastiveAnswerer:
    """Full method: calibrated hybrid search + confidence abstention + contrastive RAG.

    - abstains before calling the LLM when the calibrated top-path confidence is below
      `abstain_threshold`;
    - otherwise shows the LLM the top `final_k` supporting paths together with a few
      lower-ranked hard-negative paths marked as contrastive distractors, and only
      accepts answers justified by supporting-path evidence.
    """

    name = "hybrid_full"

    def __init__(
        self,
        search: HybridSearch,
        client: DeepSeekClient,
        *,
        abstain_threshold: float | None = None,
        use_contrastive: bool = True,
        n_negatives: int = 3,
    ):
        self.search = search
        self.client = client
        if abstain_threshold is None:
            abstain_threshold = getattr(search.cfg, "abstain_threshold", 0.0)
        self.abstain_threshold = float(abstain_threshold)
        self.use_contrastive = bool(use_contrastive)
        self.n_negatives = int(n_negatives)

    def _finish(self, pred: Prediction, calls_before: int, t0: float) -> Prediction:
        pred.n_llm_calls = self.client.thread_calls() - calls_before
        pred.latency_s = time.perf_counter() - t0
        return pred

    def answer(self, example: QAExample, hop: int = 1) -> Prediction:
        calls_before = self.client.thread_calls()
        t0 = time.perf_counter()
        hop = max(int(hop), 1)
        try:
            result: HybridResult = self.search.search(
                example.question, example.topic_entities, hop
            )
            trace = dict(result.trace)
            candidates = result.candidates
        except Exception as exc:  # noqa: BLE001 - never crash an evaluation run
            return self._finish(
                Prediction(abstain=True, raw=f"SEARCH_ERROR: {exc}"), calls_before, t0
            )

        if not candidates:
            trace["confidence"] = 0.0
            trace["abstain_threshold"] = self.abstain_threshold
            return self._finish(
                Prediction(abstain=True, raw="NO_PATHS", trace=trace), calls_before, t0
            )

        confidence = float(candidates[0].score)
        trace["confidence"] = confidence
        trace["abstain_threshold"] = self.abstain_threshold

        if self.abstain_threshold > 0 and confidence < self.abstain_threshold:
            return self._finish(
                Prediction(abstain=True, raw="ABSTAIN_LOW_CONFIDENCE", trace=trace),
                calls_before,
                t0,
            )

        positives = [c.path.as_text() for c in candidates]
        negatives: list[str] = []
        if self.use_contrastive and self.n_negatives > 0:
            rest = result.all_candidates[len(candidates):]
            top_end = candidates[0].path.end
            # prefer distractors that end somewhere else, then any remaining lower-ranked paths
            preferred = [c for c in rest if c.path.end != top_end]
            others = [c for c in rest if c.path.end == top_end]
            for c in (preferred + others)[: self.n_negatives]:
                negatives.append(c.path.as_text())
        trace["n_contrastive_paths"] = len(negatives)

        if negatives:
            messages = contrastive_kg_messages(example.question, positives, negatives)
            purpose = "contrastive_answer"
        else:
            messages = kg_rag_messages(example.question, positives)
            purpose = "hybrid_answer"

        try:
            payload = self.client.chat_json(messages, purpose=purpose)
            pred = _parse_answer_payload(payload)
            evidence_idx = payload.get("evidence", [])
            if isinstance(evidence_idx, int):
                evidence_idx = [evidence_idx]
            if isinstance(evidence_idx, list):
                pred.evidence = [
                    positives[i - 1]
                    for i in evidence_idx
                    if isinstance(i, int) and 1 <= i <= len(positives)
                ]
            pred.raw = str(payload)
        except LLMError as exc:
            pred = Prediction(abstain=True, raw=f"LLM_ERROR: {exc}")
        pred.trace = trace
        return self._finish(pred, calls_before, t0)
