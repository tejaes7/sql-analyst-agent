"""Single-shot naive text-to-SQL baseline for honest A/B benchmark comparisons.

What differs from the LangGraph agent?
- Gets ONLY raw table DDL (no categorical enum hints, no business-rule reminders).
- Makes 1 SQL attempt (no bounded repair loop on errors).
- Has NO Python post-processing sandbox.
- Still executes SQL through read-only SQLite so evaluations remain safe on disk.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from src.agent.llm import LLMClient, extract_json_object
from src.agent.sql_guard import ALLOWED_TABLES, execute_readonly_sql

BASELINE_SQL_SYSTEM = """Write a single SQLite SELECT query to answer the user's question.
Return ONLY JSON: {"sql": "..."}"""

BASELINE_ANS_SYSTEM = """Answer the user question concisely from the SQL query output.
Return ONLY JSON: {"answer": "...", "key_metrics": {...}}"""


def raw_ddl_context(db_path: Path) -> str:
    uri = f"file:{Path(db_path).resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=3.0)
    try:
        cur = conn.cursor()
        lines = []
        for table in sorted(ALLOWED_TABLES):
            cols = cur.execute(f"PRAGMA table_info({table})").fetchall()
            col_list = ", ".join(f"{c[1]} {c[2]}" for c in cols)
            lines.append(f"CREATE TABLE {table} ({col_list});")
        return "\n".join(lines)
    finally:
        conn.close()


def run_baseline(question: str, llm: LLMClient, db_path: Path) -> dict[str, Any]:
    """Run single-shot SQL generation + execution without enum hints, retries, or Python."""
    t0 = time.perf_counter()
    ddl = raw_ddl_context(db_path)

    r1 = llm.complete(BASELINE_SQL_SYSTEM, f"Question: {question}\n\nSchema:\n{ddl}", json_mode=True)
    pt, ct = r1.prompt_tokens, r1.completion_tokens
    cost = r1.cost_usd
    llm_ms = r1.latency_ms

    try:
        sql = extract_json_object(r1.text).get("sql", "")
    except Exception as exc:
        return {
            "question": question,
            "sql_query": "",
            "sql_rows": [],
            "sql_error": f"Baseline JSON parse error: {exc}",
            "answer": f"Failed to parse SQL: {exc}",
            "key_metrics": {"refused": True},
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "cost_usd": cost,
            "llm_latency_ms": llm_ms,
            "total_latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    res = execute_readonly_sql(sql, db_path=db_path)
    if not res.ok:
        return {
            "question": question,
            "sql_query": sql,
            "sql_rows": [],
            "sql_error": res.error,
            "answer": f"SQL failed: {res.error}",
            "key_metrics": {"refused": True, "reason": res.error},
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "cost_usd": cost,
            "llm_latency_ms": llm_ms,
            "total_latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    r2 = llm.complete(
        BASELINE_ANS_SYSTEM,
        f"Question: {question}\nSQL: {res.sql}\nRows: {json.dumps(res.rows, default=str)}",
        json_mode=True,
    )
    pt += r2.prompt_tokens
    ct += r2.completion_tokens
    cost = round(cost + r2.cost_usd, 6)
    llm_ms = round(llm_ms + r2.latency_ms, 2)

    try:
        parsed = extract_json_object(r2.text)
        ans = parsed.get("answer", r2.text)
        km = parsed.get("key_metrics", {})
    except Exception:
        ans = r2.text
        km = {}

    return {
        "question": question,
        "sql_query": res.sql,
        "sql_rows": res.rows,
        "sql_error": None,
        "answer": ans,
        "key_metrics": km,
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "cost_usd": cost,
        "llm_latency_ms": llm_ms,
        "total_latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
