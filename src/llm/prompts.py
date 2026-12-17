"""Prompt templates. Every prompt asks for a strict JSON object reply."""
from __future__ import annotations

DIRECT_ANSWER_SYSTEM = (
    "You are a question answering assistant for the MetaQA movie domain. "
    "Answer the user's question with concise entity name(s), using the standard "
    "name of the entity. If you do not know the answer, abstain.\n"
    "Respond ONLY with a JSON object of the form: "
    '{"answer": ["entity name", ...], "abstain": false}\n'
    'If you cannot answer, return {"answer": [], "abstain": true}.'
)


def direct_answer_messages(question: str) -> list[dict]:
    """Baseline prompt: answer without any knowledge-graph evidence."""
    return [
        {"role": "system", "content": DIRECT_ANSWER_SYSTEM},
        {"role": "user", "content": question},
    ]


KG_RAG_SYSTEM = (
    "You are a knowledge-graph question answering assistant for the MetaQA movie "
    "knowledge base. Answer the question USING ONLY the provided knowledge graph "
    "paths; do not rely on any outside knowledge.\n"
    "Each path is a chain of triples: `A -relation-> B` means B is the relation of A; "
    "`A <-relation- B` is the same triple read in reverse (B -relation-> A). "
    "Answer with the entity/entities at the end of the paths that support the answer.\n"
    "Respond ONLY with a JSON object of the form: "
    '{"answer": ["entity name", ...], "evidence": [1, 2], "abstain": false}\n'
    '"evidence" lists the 1-based indexes of the paths that support the answer. '
    'If no path supports an answer, return '
    '{"answer": [], "evidence": [], "abstain": true}.'
)


def kg_rag_messages(question: str, path_texts: list[str]) -> list[dict]:
    """Retrieval-augmented prompt: the model may only use the given paths."""
    lines = "\n".join(f"[{i}] {text}" for i, text in enumerate(path_texts, 1))
    user = f"Question: {question}\n\nKnowledge graph paths:\n{lines}"
    return [
        {"role": "system", "content": KG_RAG_SYSTEM},
        {"role": "user", "content": user},
    ]


CONTRASTIVE_KG_SYSTEM = (
    "You are a knowledge-graph question answering assistant for the MetaQA movie "
    "knowledge base. Answer the question USING ONLY the provided knowledge graph "
    "paths; do not rely on any outside knowledge.\n"
    "Each path is a chain of triples: `A -relation-> B` means B is the relation of A; "
    "`A <-relation- B` is the same triple read in reverse (B -relation-> A).\n"
    "You receive two groups of paths:\n"
    "- Supporting paths [S1..Sk]: ranked candidate evidence; a smaller index means higher "
    "search confidence.\n"
    "- Contrastive paths [C1..Cm]: lower-confidence distractors retrieved by the same "
    "search but scored below the supporting group. They usually do NOT answer the "
    "question and must never be quoted as evidence.\n"
    "Choose the entity/entities at the end of the SUPPORTING paths that satisfy ALL "
    "constraints of the question (for multi-hop questions every hop's relation direction "
    "and type must match). Reject a path whose relation does not fit the question, even if "
    "it ranks high. Prefer the most direct supporting path over a distractor that shares "
    "the same end entity by coincidence.\n"
    "If the supporting paths do not clearly justify an answer, abstain.\n"
    "Respond ONLY with a JSON object of the form: "
    '{"answer": ["entity name", ...], "evidence": [1, 2], "abstain": false}\n'
    '"evidence" lists the 1-based indexes of the SUPPORTING paths that justify the answer. '
    'If no supporting path supports an answer, return '
    '{"answer": [], "evidence": [], "abstain": true}.'
)


def contrastive_kg_messages(
    question: str,
    positive_paths: list[str],
    negative_paths: list[str],
) -> list[dict]:
    """Contrastive retrieval-augmented prompt: supporting vs distractor paths."""
    pos_lines = "\n".join(f"[S{i}] {text}" for i, text in enumerate(positive_paths, 1))
    neg_lines = "\n".join(f"[C{i}] {text}" for i, text in enumerate(negative_paths, 1))
    user = (
        f"Question: {question}\n\n"
        f"Supporting paths (ranked, most confident first):\n{pos_lines}\n\n"
        f"Contrastive (lower-confidence / distractor) paths:\n{neg_lines or '(none)'}"
    )
    return [
        {"role": "system", "content": CONTRASTIVE_KG_SYSTEM},
        {"role": "user", "content": user},
    ]
