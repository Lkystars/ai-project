"""Experiment runner: evaluate an answerer on MetaQA splits and save results.

Outputs per run (under outputs/results/<run_name>/):
- <hop>-hop.jsonl : one record per evaluated question
- summary.json / summary.csv : aggregate metrics per hop
"""
from __future__ import annotations

import csv
import json
import random
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from src.eval.metrics import hits_at_1, set_f1
from src.kg.metaqa import load_qa_split
from src.pipeline import Prediction

SUMMARY_FIELDS = [
    "hop",
    "n",
    "hits@1",
    "f1",
    "abstain_rate",
    "wrong_answered_rate",
    "unsupported_rate",
    "avg_llm_calls",
    "avg_latency_s",
]


def _norm_text(text) -> str:
    return " ".join(str(text).strip().casefold().split())


def _evidence_supports(evidence, answer: str) -> bool:
    """True when some evidence path ends at the predicted answer entity."""
    a = _norm_text(answer)
    if not a:
        return False
    for ev in evidence or []:
        if _norm_text(ev).endswith(" " + a):
            return True
    return False


def _subsample(examples: list, limit: int | None, seed: int) -> list:
    if limit is None or limit <= 0 or limit >= len(examples):
        return list(examples)
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(examples)), limit))
    return [examples[i] for i in idx]


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _evaluate_example(answerer, hop: int, ex) -> dict:
    pred: Prediction = answerer.answer(ex, hop)
    h1 = hits_at_1(pred.answers, ex.answers)
    f1 = set_f1(pred.answers, ex.answers)
    answered = (not pred.abstain) and bool(pred.answers)
    return {
        "hop": hop,
        "question": ex.question,
        "topic_entities": list(ex.topic_entities),
        "gold": list(ex.answers),
        "pred": list(pred.answers),
        "abstain": bool(pred.abstain),
        "hits@1": h1,
        "f1": f1,
        # proxies for hallucination:
        # wrong_answered = answered but the answer is not in gold,
        # unsupported = answered without any returned evidence path ending at the answer
        "wrong_answered": bool(answered and h1 == 0.0),
        "unsupported": bool(answered and not _evidence_supports(pred.evidence, pred.answers[0])),
        "evidence": pred.evidence,
        "n_llm_calls": pred.n_llm_calls,
        "latency_s": round(pred.latency_s, 4),
        "trace": getattr(pred, "trace", {}) or {},
        "raw": pred.raw,
    }


def _error_record(hop: int, ex, exc: BaseException) -> dict:
    return {
        "hop": hop,
        "question": ex.question,
        "topic_entities": list(ex.topic_entities),
        "gold": list(ex.answers),
        "pred": [],
        "abstain": True,
        "hits@1": 0.0,
        "f1": 0.0,
        "wrong_answered": False,
        "unsupported": False,
        "evidence": [],
        "n_llm_calls": 0,
        "latency_s": 0.0,
        "trace": {},
        "raw": f"ERROR: {type(exc).__name__}: {exc}",
    }


def _run_sequential(answerer, examples, hop: int, on_record) -> list[dict]:
    records: list[dict] = []
    for ex in examples:
        try:
            rec = _evaluate_example(answerer, hop, ex)
        except Exception as exc:  # noqa: BLE001 - keep the run going, record the error
            rec = _error_record(hop, ex, exc)
        on_record(rec)
        records.append(rec)
    return records


def _run_concurrent(answerer, examples, hop: int, workers: int, on_record) -> list[dict]:
    records_by_idx: dict[int, dict] = {}
    n = len(examples)
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(_evaluate_example, answerer, hop, ex): i for i, ex in enumerate(examples)}
        while pending:
            finished, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
            for fut in finished:
                i = pending.pop(fut)
                ex = examples[i]
                try:
                    rec = fut.result()
                except Exception as exc:  # noqa: BLE001
                    rec = _error_record(hop, ex, exc)
                records_by_idx[i] = rec
                done += 1
                on_record(rec, done)
    return [records_by_idx[i] for i in range(n)]


def evaluate_answerer(
    answerer,
    data_dir: str | Path,
    run_name: str,
    hops: tuple[int, ...] | list[int] = (1, 2, 3),
    split: str = "test",
    limit: int | None = 50,
    seed: int = 42,
    outputs_dir: str | Path = "outputs",
    workers: int = 1,
    progress: bool = True,
) -> list[dict]:
    out_dir = Path(outputs_dir) / "results" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict] = []
    workers = max(int(workers), 1)

    def log(msg: str) -> None:
        if not progress:
            return
        try:
            print(msg, flush=True)
        except UnicodeEncodeError:
            # Windows consoles may use a legacy code page (e.g. GBK) that cannot
            # encode some accented entity names; never let a progress line kill a run.
            enc = sys.stdout.encoding or "utf-8"
            safe = msg.encode(enc, errors="replace").decode(enc, errors="replace")
            print(safe, flush=True)

    for hop in hops:
        examples = _subsample(load_qa_split(data_dir, hop, split), limit, seed)
        n_total = len(examples)
        records_path = out_dir / f"{hop}-hop.jsonl"
        # Write records incrementally so an interrupted run still leaves partial results.
        with records_path.open("w", encoding="utf-8") as f:
            t_hop = time.perf_counter()

            def on_record(rec: dict, done: int = 0) -> None:
                nonlocal done_count
                done_count += 1
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if done_count == 1 or done_count % 5 == 0 or done_count == n_total:
                    elapsed = time.perf_counter() - t_hop
                    log(
                        f"[hop {hop}] {done_count}/{n_total} done, "
                        f"elapsed {elapsed:.1f}s, last: {rec['question'][:60]!r} "
                        f"hits@1={rec['hits@1']} calls={rec['n_llm_calls']}"
                    )

            done_count = 0
            if workers == 1:
                records = _run_sequential(answerer, examples, hop, on_record)
            else:
                records = _run_concurrent(answerer, examples, hop, workers, on_record)

        n = len(records)
        summary_rows.append(
            {
                "hop": hop,
                "n": n,
                "hits@1": round(_mean([r["hits@1"] for r in records]), 4),
                "f1": round(_mean([r["f1"] for r in records]), 4),
                "abstain_rate": round(_mean([float(r["abstain"]) for r in records]), 4),
                "wrong_answered_rate": round(
                    _mean([float(r["wrong_answered"]) for r in records]), 4
                ),
                "unsupported_rate": round(
                    _mean([float(r.get("unsupported", False)) for r in records]), 4
                ),
                "avg_llm_calls": round(_mean([float(r["n_llm_calls"]) for r in records]), 4),
                "avg_latency_s": round(_mean([r["latency_s"] for r in records]), 4),
            }
        )

    (out_dir / "summary.json").write_text(
        json.dumps(summary_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary_rows)

    _print_summary(run_name, summary_rows)
    return summary_rows


def _print_summary(run_name: str, rows: list[dict]) -> None:
    print(f"\n=== Run: {run_name} ===")
    header = (
        f"{'hop':>3} {'n':>5} {'Hits@1':>8} {'F1':>8} {'abstain':>8} {'wrong':>8} "
        f"{'unsup':>8} {'calls':>7} {'lat(s)':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['hop']:>3} {row['n']:>5} {row['hits@1']:>8.4f} {row['f1']:>8.4f} "
            f"{row['abstain_rate']:>8.4f} {row['wrong_answered_rate']:>8.4f} "
            f"{row.get('unsupported_rate', 0.0):>8.4f} "
            f"{row['avg_llm_calls']:>7.2f} {row['avg_latency_s']:>8.3f}"
        )
