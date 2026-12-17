"""Evaluation metrics for MetaQA-style entity-answer QA.

Conventions (documented in the paper):
- Entity matching is whitespace-normalized and case-insensitive.
- Hits@1: the first predicted answer is among the gold answers.
- Set-F1: precision/recall over the predicted vs gold answer sets (for a single
  predicted answer this reduces to binary exact match).
"""
from __future__ import annotations

from collections.abc import Iterable


def _norm(text: str) -> str:
    return " ".join(str(text).strip().casefold().split())


def normalize_set(values: Iterable[str]) -> set[str]:
    return {_norm(v) for v in (values or []) if str(v).strip()}


def hits_at_1(pred_answers: Iterable[str] | None, gold_answers: Iterable[str]) -> float:
    pred = [a for a in (pred_answers or []) if str(a).strip()]
    if not pred:
        return 0.0
    return 1.0 if _norm(pred[0]) in normalize_set(gold_answers) else 0.0


def set_f1(pred_answers: Iterable[str] | None, gold_answers: Iterable[str]) -> float:
    pred_set = normalize_set(pred_answers or [])
    gold_set = normalize_set(gold_answers)
    if not pred_set or not gold_set:
        return 0.0
    inter = len(pred_set & gold_set)
    if inter == 0:
        return 0.0
    precision = inter / len(pred_set)
    recall = inter / len(gold_set)
    return 2 * precision * recall / (precision + recall)
