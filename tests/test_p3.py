#!/usr/bin/env python
"""Offline tests for P3: feature calibration + contrastive RAG / abstention.

Run:  python tests/test_p3.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.kg.metaqa import MetaQAGraph, QAExample
from src.kg.paths import Step
from src.pipeline import CalibratedContrastiveAnswerer
from src.search.calibration import (
    CalibrationResult,
    apply_calibration,
    grid_search,
    load_calibration,
    save_calibration,
)
from src.search.features import (
    blend_heuristic,
    path_prior_score,
    path_score_components,
)
from src.search.guide import HeuristicGuide
from src.search.hybrid import HybridConfig, HybridSearch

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


class _FakeClient:
    """Minimal DeepSeekClient stand-in for offline pipeline tests."""

    def __init__(self, answer: str = "Bob"):
        self.answer = answer
        self.n = 0
        self.last_messages: list[dict] = []

    def thread_calls(self) -> int:
        return self.n

    def chat_json(self, messages, **kwargs) -> dict:
        self.n += 1
        self.last_messages = messages
        return {"answer": [self.answer], "evidence": [1], "abstain": False}


def test_components_equal_heuristic() -> None:
    steps = (Step("Alice", "starred_actors", "M1", True), Step("M1", "directed_by", "Bob", False))
    priors = {"rev:starred_actors": 0.8, "directed_by": 0.7}
    comp = path_score_components(QUESTION, steps, priors)
    assert set(comp) == {"mean_prior", "mean_rellex", "path_lex"}
    assert all(0.0 <= v <= 1.0 for v in comp.values())
    a = path_prior_score(QUESTION, steps, priors)
    b = blend_heuristic(comp, 0.7, 0.55)
    assert abs(a - b) < 1e-12


def test_grid_search_recovers_signal_and_threshold() -> None:
    # Two questions: the "prior" feature identifies the right path, "path_lex" the wrong one.
    pools = [
        {
            "gold": {"right"},
            "candidates": [
                {"end": "wrong", "mean_prior": 0.1, "mean_rellex": 0.0, "path_lex": 1.0, "llm_score": None},
                {"end": "right", "mean_prior": 1.0, "mean_rellex": 0.0, "path_lex": 0.0, "llm_score": None},
            ],
        },
        {
            "gold": {"other"},
            "candidates": [
                {"end": "nope", "mean_prior": 0.05, "mean_rellex": 0.0, "path_lex": 0.9, "llm_score": None},
                {"end": "other", "mean_prior": 0.9, "mean_rellex": 0.0, "path_lex": 0.1, "llm_score": None},
            ],
        },
    ]
    best, metrics = grid_search(
        pools,
        prior_weights=(0.0, 0.5, 1.0),
        step_weights=(0.5, 1.0),
        rerank_weights=(0.0,),
        thresholds=(0.0, 0.3, 0.5, 0.8),
    )
    assert best["prior_weight"] >= 0.5  # must lean on the identifying feature
    assert best["step_weight"] == 1.0  # path_lex (the misleading feature) must be ignored
    assert best["llm_rerank_weight"] == 0.0
    assert metrics["hits@1"] == 1.0
    assert metrics["wrong_answered_rate"] == 0.0
    assert best["abstain_threshold"] in (0.0, 0.3, 0.5, 0.8)

    # Empty pool -> everything abstains, no wrong answers.
    empty = [{"gold": {"x"}, "candidates": []}]
    best2, m2 = grid_search(empty, thresholds=(0.0, 0.5))
    assert m2["hits@1"] == 0.0 and m2["wrong_answered_rate"] == 0.0


def test_calibration_roundtrip_and_apply() -> None:
    cal = CalibrationResult(
        prior_weight=0.85, step_weight=0.7, llm_rerank_weight=0.25,
        abstain_threshold=0.4, n_examples=12,
    )
    tmp = tempfile.TemporaryDirectory()
    try:
        path = Path(tmp.name) / "cal.json"
        save_calibration(path, cal)
        loaded = load_calibration(path)
        assert loaded.prior_weight == 0.85 and loaded.abstain_threshold == 0.4
        hcfg = HybridConfig()
        apply_calibration(hcfg, loaded)
        assert hcfg.prior_weight == 0.85 and hcfg.step_weight == 0.7
        assert hcfg.llm_rerank_weight == 0.25 and hcfg.abstain_threshold == 0.4
    finally:
        tmp.cleanup()


def test_contrastive_answerer() -> None:
    graph, tmp = _graph()
    try:
        # final_k=1 makes the remaining re-ranked paths act as contrastive distractors
        cfg = HybridConfig(seed=42, final_k=1, rerank_candidates=10)
        search = HybridSearch(graph, llm_client=None, config=cfg)
        client = _FakeClient(answer="Bob")
        answerer = CalibratedContrastiveAnswerer(search, client, abstain_threshold=0.0, use_contrastive=True)
        ex = QAExample(question=QUESTION, topic_entities=TOPIC, answers=tuple(sorted(ANSWERS)))
        pred = answerer.answer(ex, hop=2)
        assert not pred.abstain and pred.answers == ["Bob"]
        assert pred.evidence and pred.evidence[0].endswith("Bob")
        assert pred.n_llm_calls == 1
        user_msg = client.last_messages[-1]["content"]
        assert "Supporting paths" in user_msg and "Contrastive" in user_msg
        assert pred.trace["n_contrastive_paths"] >= 1
        assert "confidence" in pred.trace

        # high abstain threshold -> abstains before any LLM call
        client2 = _FakeClient()
        strict = CalibratedContrastiveAnswerer(search, client2, abstain_threshold=1.01)
        pred2 = strict.answer(ex, hop=2)
        assert pred2.abstain and pred2.raw == "ABSTAIN_LOW_CONFIDENCE"
        assert client2.n == 0 and pred2.n_llm_calls == 0

        # without contrastive flag the standard KG-RAG prompt is used
        client3 = _FakeClient()
        plain = CalibratedContrastiveAnswerer(search, client3, abstain_threshold=0.0, use_contrastive=False)
        pred3 = plain.answer(ex, hop=2)
        assert not pred3.abstain
        assert "Contrastive" not in client3.last_messages[-1]["content"]
    finally:
        tmp.cleanup()


def main() -> None:
    tests = [
        test_components_equal_heuristic,
        test_grid_search_recovers_signal_and_threshold,
        test_calibration_roundtrip_and_apply,
        test_contrastive_answerer,
    ]
    for fn in tests:
        fn()
        print(f"[ok] {fn.__name__}")
    print(f"\nAll {len(tests)} P3 tests passed.")


if __name__ == "__main__":
    main()
