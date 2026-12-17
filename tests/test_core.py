#!/usr/bin/env python
"""Smoke tests for the core modules (offline, no API key needed).

Run:  python tests/test_core.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.metrics import hits_at_1, set_f1
from src.kg.metaqa import MetaQAGraph, parse_qa_line
from src.kg.paths import enumerate_paths
from src.llm.deepseek_client import DeepSeekClient, parse_json_object


def test_parse_qa_line() -> None:
    ex = parse_qa_line("[Joe Thomas] appears in which movies\tMovie A|Movie B\n")
    assert ex is not None
    assert ex.question == "Joe Thomas appears in which movies"
    assert ex.topic_entities == ("Joe Thomas",)
    assert ex.answers == ("Movie A", "Movie B")
    assert parse_qa_line("\n") is None


def test_metrics() -> None:
    assert hits_at_1(["Movie B"], ["Movie B", "Movie C"]) == 1.0
    assert hits_at_1(["Other"], ["Movie B", "Movie C"]) == 0.0
    assert hits_at_1([], ["Movie B"]) == 0.0
    assert abs(set_f1(["movie b"], ["Movie B", "Movie C"]) - 2 / 3) < 1e-9
    assert set_f1(["A", "B"], ["A", "B"]) == 1.0
    assert set_f1(["X"], ["A"]) == 0.0


def _temp_graph() -> tuple[MetaQAGraph, tempfile.TemporaryDirectory]:
    tmp = tempfile.TemporaryDirectory()
    kb = Path(tmp.name) / "kb.txt"
    kb.write_text(
        "A|r1|B\nB|r2|C\nB|r3|D\nA|r4|B\n", encoding="utf-8"
    )
    return MetaQAGraph(kb), tmp


def test_graph_and_paths() -> None:
    graph, tmp = _temp_graph()
    try:
        assert graph.n_triples == 4
        assert graph.n_entities == 4
        assert graph.relations == {"r1", "r2", "r3", "r4"}
        assert set(graph.out_edges("B")) == {("r2", "C"), ("r3", "D")}
        assert set(graph.out_edges("A")) == {("r1", "B"), ("r4", "B")}
        assert graph.in_edges("B") == [("r1", "A"), ("r4", "A")]
        assert graph.is_entity("C") and not graph.is_entity("Z")

        paths1 = enumerate_paths(graph, ["A"], max_hops=1)
        assert len(paths1) == 2
        assert all(p.hop == 1 and p.end == "B" for p in paths1)

        paths2 = enumerate_paths(graph, ["A"], max_hops=2)
        assert len(paths2) == 6  # 2 one-hop + 2*2 two-hop
        assert all(p.hop == 2 for p in enumerate_paths(graph, ["A"], max_hops=2, include_shorter=False))
        assert len(enumerate_paths(graph, ["A"], max_hops=2, max_paths=3)) == 3
        assert "A -r1-> B -r2-> C" in {p.as_text() for p in paths2}
        assert enumerate_paths(graph, [], max_hops=2) == []

        # reverse (incoming-edge) traversal: C has only incoming edges
        rev1 = enumerate_paths(graph, ["C"], max_hops=1)
        assert [p.as_text() for p in rev1] == ["C <-r2- B"]
        rev2 = enumerate_paths(graph, ["C"], max_hops=2)
        assert "C <-r2- B -r3-> D" in {p.as_text() for p in rev2}
        assert "C <-r2- B <-r1- A" in {p.as_text() for p in rev2}
        assert all(p.hop == 2 for p in enumerate_paths(graph, ["C"], max_hops=2, include_shorter=False))
    finally:
        tmp.cleanup()


def test_parse_json_object() -> None:
    assert parse_json_object('{"a": 1}') == {"a": 1}
    assert parse_json_object('```json\n{"answer": ["x"]}\n```') == {"answer": ["x"]}
    assert parse_json_object('Here you go: {"abstain": true}') == {"abstain": True}


def test_llm_cache_offline() -> None:
    saved_key = os.environ.pop("DEEPSEEK_API_KEY", None)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {
                "base_url": "https://api.deepseek.com",
                "model": "deepseek-chat",
                "temperature": 0.0,
                "max_tokens": 16,
                "cache_dir": str(Path(tmp) / "cache"),
                "usage_log": str(Path(tmp) / "usage.jsonl"),
            }
            client = DeepSeekClient(cfg, api_key="")
            messages = [{"role": "user", "content": "hi"}]
            payload = client._build_payload(messages, None, None, None)
            key = client._cache_key(payload)
            cache_file = client.cache_dir / f"{key}.json"
            cache_file.write_text(json.dumps({"text": "cached reply"}), encoding="utf-8")

            assert client.chat(messages) == "cached reply"
            assert client.usage.cache_hits == 1 and client.usage.api_calls == 0

            # without a key and without cache, a clear error is raised
            client2 = DeepSeekClient(cfg, api_key="")
            assert not client2.api_key, "test must run with an empty environment key"
            try:
                client2.chat([{"role": "user", "content": "different"}])
            except Exception as exc:  # LLMError
                assert "DEEPSEEK_API_KEY" in str(exc)
            else:
                raise AssertionError("expected LLMError when API key is missing")
    finally:
        if saved_key is not None:
            os.environ["DEEPSEEK_API_KEY"] = saved_key


def main() -> None:
    tests = [
        test_parse_qa_line,
        test_metrics,
        test_graph_and_paths,
        test_parse_json_object,
        test_llm_cache_offline,
    ]
    for fn in tests:
        fn()
        print(f"[ok] {fn.__name__}")
    print(f"\nAll {len(tests)} tests passed.")


if __name__ == "__main__":
    main()
