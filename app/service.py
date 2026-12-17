"""Service layer shared by the FastAPI backend (also usable from scripts/tests).

Wraps the hybrid path-search QA pipeline:
- loads the MetaQA KB once and detects topic entities mentioned in a question,
- optionally loads the calibrated weights + abstain threshold (outputs/calibration.json),
- exposes `answer()` and `subgraph()` as plain JSON-serializable dicts,
- degrades gracefully to offline heuristic search (top-path-end answer) when no API key
  is configured, so the demo system still runs without network access.
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict

from src.config import load_config, resolve_path
from src.kg.metaqa import MetaQAGraph, QAExample, load_qa_split
from src.llm.deepseek_client import DeepSeekClient
from src.pipeline import CalibratedContrastiveAnswerer, SearchOnlyAnswerer
from src.search.calibration import apply_calibration, load_calibration
from src.search.hybrid import HybridConfig, HybridSearch

_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")
_BRACKET_RE = re.compile(r"\[([^\]]+)\]")


class QAServiceError(ValueError):
    """User-facing input error (unknown entity, no entity detected, ...)."""


class QAService:
    def __init__(
        self,
        config_path: str | None = None,
        *,
        use_llm: bool = True,
        calibration_path: str | None = None,
        contrastive: bool = True,
    ):
        self.cfg = load_config(config_path)
        self.data_dir = resolve_path(self.cfg["data_dir"])
        self.graph = MetaQAGraph(self.data_dir / "kb.txt")
        # case-insensitive entity lookup for topic detection
        self._entity_lower: dict[str, str] = {}
        for ent in self.graph.entities:
            self._entity_lower.setdefault(ent.casefold(), ent)

        hcfg = HybridConfig.from_dict(self.cfg.get("search", {}))

        self.client: DeepSeekClient | None = None
        if use_llm:
            client = DeepSeekClient(self.cfg["llm"])
            if client.api_key:
                self.client = client
        self.use_llm = self.client is not None

        self.calibration = None
        cal_cfg = self.cfg.get("calibration", {})
        cal_path = calibration_path or cal_cfg.get("output", "outputs/calibration.json")
        if cal_path:
            resolved = resolve_path(cal_path)
            if resolved.exists():
                self.calibration = load_calibration(resolved)
                apply_calibration(hcfg, self.calibration)

        self.search = HybridSearch(
            self.graph,
            llm_client=self.client if self.use_llm else None,
            config=hcfg,
        )
        if self.use_llm:
            self.answerer = CalibratedContrastiveAnswerer(
                self.search,
                self.client,
                abstain_threshold=hcfg.abstain_threshold,
                use_contrastive=contrastive,
            )
        else:
            self.answerer = SearchOnlyAnswerer(self.search)
        self.mode = "llm" if self.use_llm else "offline"

    # ------------------------------------------------------------------ metadata
    def status(self) -> dict:
        return {
            "mode": self.mode,
            "model": self.client.model if self.client is not None else None,
            "answerer": type(self.answerer).__name__,
            "n_entities": self.graph.n_entities,
            "n_triples": self.graph.n_triples,
            "n_relations": len(self.graph.relations),
            "relations": sorted(self.graph.relations),
            "calibration": asdict(self.calibration) if self.calibration is not None else None,
        }

    def examples(self, hop: int = 1, limit: int = 8) -> list[dict]:
        hop = max(1, min(3, int(hop)))
        limit = max(1, min(30, int(limit)))
        out: list[dict] = []
        for ex in load_qa_split(self.data_dir, hop, "test")[:limit]:
            out.append(
                {
                    "question": ex.question,
                    "topic_entities": list(ex.topic_entities),
                    "answers": list(ex.answers),
                }
            )
        return out

    # ------------------------------------------------------------- entity linking
    def detect_topic_entities(self, question: str) -> list[str]:
        """Extract topic entities: `[Entity]` brackets first, else longest-match lookup."""
        text = (question or "").strip()
        topics: list[str] = []
        for raw in _BRACKET_RE.findall(text):
            name = raw.strip()
            if not name:
                continue
            if self.graph.is_entity(name):
                topics.append(name)
            else:
                resolved = self._entity_lower.get(name.casefold())
                if resolved:
                    topics.append(resolved)
        if topics:
            return list(dict.fromkeys(topics))

        tokens = [t.casefold() for t in _TOKEN_RE.findall(text)]
        used: set[int] = set()
        found: list[tuple[int, str]] = []
        for n in range(min(8, len(tokens)), 0, -1):
            for i in range(0, len(tokens) - n + 1):
                if any(j in used for j in range(i, i + n)):
                    continue
                cand = " ".join(tokens[i : i + n])
                ent = self._entity_lower.get(cand)
                if ent is not None:
                    found.append((i, ent))
                    used.update(range(i, i + n))
        found.sort()
        return list(dict.fromkeys(ent for _, ent in found))

    # --------------------------------------------------------------------- QA
    def answer(self, question: str, hop: int = 2) -> dict:
        text = (question or "").strip()
        if not text:
            raise QAServiceError("问题不能为空。")
        topics = self.detect_topic_entities(text)
        if not topics:
            raise QAServiceError(
                "未能从问题中识别出知识图谱实体。请使用 MetaQA 中的实体名（可用 [实体名] 标注）。"
            )
        hop = max(1, min(3, int(hop)))
        t0 = time.perf_counter()
        example = QAExample(question=text, topic_entities=tuple(topics), answers=())
        pred = self.answerer.answer(example, hop)
        latency = time.perf_counter() - t0
        trace = dict(getattr(pred, "trace", {}) or {})

        paths = []
        for i, (p, s, src) in enumerate(
            zip(
                trace.get("top_paths", []),
                trace.get("top_scores", []),
                trace.get("top_sources", []),
            )
        ):
            paths.append({"rank": i + 1, "path": p, "score": s, "source": src})

        return {
            "question": text,
            "topic_entities": topics,
            "hop": hop,
            "mode": self.mode,
            "answerer": type(self.answerer).__name__,
            "answers": list(pred.answers),
            "abstain": bool(pred.abstain),
            "confidence": trace.get("confidence"),
            "evidence": list(pred.evidence),
            "paths": paths,
            "trace": trace,
            "raw": pred.raw,
            "n_llm_calls": int(pred.n_llm_calls),
            "latency_s": round(latency, 3),
        }

    # ----------------------------------------------------------------- subgraph
    def subgraph(self, entity: str, hops: int = 1, max_nodes: int = 40, max_edges: int = 100) -> dict:
        name = (entity or "").strip()
        if not name:
            raise QAServiceError("实体不能为空。")
        if not self.graph.is_entity(name):
            resolved = self._entity_lower.get(name.casefold())
            if resolved is None:
                raise QAServiceError(f"知识图谱中不存在实体：{name}")
            name = resolved
        hops = max(1, min(3, int(hops)))
        max_nodes = max(2, min(200, int(max_nodes)))
        max_edges = max(2, min(500, int(max_edges)))

        nodes: list[str] = [name]
        seen = {name}
        edges: list[dict] = []
        edge_seen: set[tuple] = set()
        frontier = [name]
        for _ in range(hops):
            next_frontier: list[str] = []
            for node in frontier:
                candidates: list[tuple[str, str, bool]] = []
                for rel, tail in self.graph.out_edges(node):
                    candidates.append((rel, tail, False))
                for rel, head in self.graph.in_edges(node):
                    candidates.append((rel, head, True))
                for rel, other, reverse in candidates:
                    triple = (other, rel, node) if reverse else (node, rel, other)
                    if triple in edge_seen:
                        continue
                    edge_seen.add(triple)
                    op = f"<-{rel}-" if reverse else f"-{rel}->"
                    edges.append(
                        {
                            "source": node,
                            "target": other,
                            "relation": rel,
                            "reverse": reverse,
                            "text": f"{node} {op} {other}",
                        }
                    )
                    if other not in seen and len(nodes) < max_nodes:
                        seen.add(other)
                        nodes.append(other)
                        next_frontier.append(other)
                    if len(edges) >= max_edges:
                        break
                if len(edges) >= max_edges:
                    break
            frontier = next_frontier
            if not frontier or len(edges) >= max_edges:
                break

        return {
            "entity": name,
            "hops": hops,
            "nodes": [{"id": n, "label": n} for n in nodes],
            "edges": edges,
        }
