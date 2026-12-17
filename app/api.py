"""FastAPI backend for the hybrid KG multi-hop QA system.

Run (from the repository root):
    python -m uvicorn app.api:app --host 127.0.0.1 --port 8000

Environment variables:
    QA_USE_LLM=0        force offline mode (heuristic search, no DeepSeek calls)
    QA_CALIBRATION=...  path to a calibration JSON (default: config.json calibration.output)
"""
from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.service import QAService, QAServiceError


@lru_cache(maxsize=1)
def get_service() -> QAService:
    use_llm = os.environ.get("QA_USE_LLM", "1").strip().lower() not in ("0", "false", "no", "off")
    cal = os.environ.get("QA_CALIBRATION", "").strip() or None
    return QAService(use_llm=use_llm, calibration_path=cal)


class QARequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, description="自然语言问题")
    hop: int = Field(2, ge=1, le=3, description="推理跳数（1/2/3）")


app = FastAPI(
    title="基于混合路径搜索的知识图谱多跳问答 API",
    version="0.3.0",
    description="A*/MCTS/GA 混合路径搜索 + DeepSeek 语义引导 + 小样本校准 + 对比式检索增强",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    svc = get_service()
    return {"status": "ok", **svc.status()}


@app.get("/api/examples")
def examples(
    hop: int = Query(1, ge=1, le=3),
    limit: int = Query(8, ge=1, le=30),
) -> dict:
    svc = get_service()
    return {"hop": hop, "examples": svc.examples(hop=hop, limit=limit)}


@app.post("/api/qa")
def qa(req: QARequest) -> dict:
    svc = get_service()
    try:
        return svc.answer(req.question, hop=req.hop)
    except QAServiceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/kg/subgraph")
def kg_subgraph(
    entity: str = Query(..., min_length=1, description="实体名"),
    hops: int = Query(1, ge=1, le=3),
    max_nodes: int = Query(40, ge=2, le=200),
    max_edges: int = Query(100, ge=2, le=500),
) -> dict:
    svc = get_service()
    try:
        return svc.subgraph(entity, hops=hops, max_nodes=max_nodes, max_edges=max_edges)
    except QAServiceError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
