"""FastAPI service exposing the LangGraph SQL + Python analyst agent."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from data.build_db import DB_PATH, build_database
from src.agent.database import get_schema_context
from src.agent.graph import run_agent
from src.agent.llm import build_llm_client

app = FastAPI(title="Evaluated SQL + Python Analyst Agent", version="1.0.0")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    provider: str = Field(default="groq")
    model: str | None = Field(default=None)


class AskResponse(BaseModel):
    answer: str
    key_metrics: dict[str, Any]
    sql_query: str
    python_code: str
    trace: list[dict[str, Any]]
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    total_latency_ms: float


def _ensure_db() -> Path:
    if not DB_PATH.exists():
        build_database(DB_PATH)
    return DB_PATH


@app.get("/health")
def health() -> dict[str, Any]:
    db = _ensure_db()
    return {"status": "ok", "db_exists": db.exists()}


@app.get("/schema")
def schema() -> dict[str, str]:
    db = _ensure_db()
    return {"schema": get_schema_context(db)}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    db = _ensure_db()
    try:
        llm = build_llm_client(provider=req.provider, model=req.model)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    out = run_agent(
        question=req.question,
        llm=llm,
        db_path=db,
        artifact_dir=Path(os.getenv("ANALYST_ARTIFACTS", "figures/api")),
    )
    return AskResponse(
        answer=out.get("answer", ""),
        key_metrics=out.get("key_metrics", {}),
        sql_query=out.get("sql_query", ""),
        python_code=out.get("python_code", ""),
        trace=out.get("trace", []),
        prompt_tokens=out.get("prompt_tokens", 0),
        completion_tokens=out.get("completion_tokens", 0),
        cost_usd=out.get("cost_usd", 0.0),
        total_latency_ms=out.get("total_latency_ms", 0.0),
    )
