"""MetaQA dataset: knowledge-base index and QA file loading.

File layout (after `scripts/download_metaqa.py`):

    data/metaqa/kb.txt                       # subject|relation|object per line
    data/metaqa/{1,2,3}-hop/vanilla/qa_{train,dev,test}.txt
                                             # question\tanswer1|answer2 per line

Topic entities in questions are marked with square brackets: `[Joe Thomas] appears ...`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_BRACKET_RE = re.compile(r"\[([^\]]+)\]")

HOP_FOLDERS = {1: "1-hop", 2: "2-hop", 3: "3-hop"}
SPLITS = ("train", "dev", "test")


@dataclass(frozen=True)
class QAExample:
    question: str
    topic_entities: tuple[str, ...]
    answers: tuple[str, ...]


def parse_qa_line(line: str) -> QAExample | None:
    """Parse one MetaQA QA line into a `QAExample` (None for blank lines)."""
    text = line.rstrip("\r\n")
    if not text.strip():
        return None
    if "\t" not in text:
        raise ValueError(f"Malformed QA line (missing tab): {text[:80]!r}")
    q_raw, a_raw = text.split("\t", 1)
    topics = tuple(m.strip() for m in _BRACKET_RE.findall(q_raw) if m.strip())
    question = _BRACKET_RE.sub(r"\1", q_raw).strip()
    answers = tuple(a.strip() for a in a_raw.split("|") if a.strip())
    return QAExample(question=question, topic_entities=topics, answers=answers)


def qa_file_path(data_dir: str | Path, hop: int, split: str) -> Path:
    folder = HOP_FOLDERS.get(hop, f"{hop}-hop")
    return Path(data_dir) / folder / "vanilla" / f"qa_{split}.txt"


def load_qa_split(data_dir: str | Path, hop: int, split: str) -> list[QAExample]:
    path = qa_file_path(data_dir, hop, split)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing MetaQA QA file: {path}. Run `python scripts/download_metaqa.py` first."
        )
    examples: list[QAExample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            ex = parse_qa_line(line)
            if ex is not None:
                examples.append(ex)
    return examples


class MetaQAGraph:
    """In-memory adjacency indexes over MetaQA's `kb.txt` triples."""

    def __init__(self, kb_path: str | Path):
        self.kb_path = Path(kb_path)
        if not self.kb_path.exists():
            raise FileNotFoundError(
                f"Missing MetaQA KB: {self.kb_path}. "
                "Run `python scripts/download_metaqa.py` first."
            )
        self.out_index: dict[str, list[tuple[str, str]]] = {}
        self.in_index: dict[str, list[tuple[str, str]]] = {}
        self.entities: set[str] = set()
        self.relations: set[str] = set()
        self.n_triples = 0
        self._load()

    def _load(self) -> None:
        with self.kb_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("|")
                if len(parts) != 3:
                    continue
                head, rel, tail = (p.strip() for p in parts)
                if not head or not rel or not tail:
                    continue
                self.entities.add(head)
                self.entities.add(tail)
                self.relations.add(rel)
                self.out_index.setdefault(head, []).append((rel, tail))
                self.in_index.setdefault(tail, []).append((rel, head))
                self.n_triples += 1

    def is_entity(self, name: str) -> bool:
        return name in self.entities

    def out_edges(self, entity: str) -> list[tuple[str, str]]:
        """List of `(relation, tail)` triples starting at `entity`."""
        return self.out_index.get(entity, [])

    def in_edges(self, entity: str) -> list[tuple[str, str]]:
        """List of `(relation, head)` triples ending at `entity`."""
        return self.in_index.get(entity, [])

    @property
    def n_entities(self) -> int:
        return len(self.entities)
