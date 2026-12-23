"""Stateful LangGraph SQL + Python analyst agent with bounded self-correction."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from src.agent.database import get_schema_context
from src.agent.llm import LLMClient, LLMResponse, extract_json_object
from src.agent.prompts import (
    PYTHON_ANALYST_SYSTEM,
    SQL_PLANNER_SYSTEM,
    SQL_REPAIR_SYSTEM,
    SYNTHESIZER_SYSTEM,
)
from src.agent.python_sandbox import run_python_sandbox
from src.agent.sql_guard import execute_readonly_sql
from src.agent.state import (
    AnalystState,
    FinalAnswerOutput,
    PythonCodeOutput,
    SQLPlanOutput,
    TraceEvent,
)


def _add_usage(state: AnalystState, resp: LLMResponse) -> dict[str, Any]:
    return {
        "prompt_tokens": state.get("prompt_tokens", 0) + resp.prompt_tokens,
        "completion_tokens": state.get("completion_tokens", 0) + resp.completion_tokens,
        "cost_usd": round(state.get("cost_usd", 0.0) + resp.cost_usd, 6),
        "llm_latency_ms": round(state.get("llm_latency_ms", 0.0) + resp.latency_ms, 2),
    }


def _append_trace(state: AnalystState, node: str, status: str, detail: str, ms: float) -> list[TraceEvent]:
    trace = list(state.get("trace", []))
    trace.append({"node": node, "status": status, "detail": detail, "ms": round(ms, 2)})
    return trace


def build_analyst_graph(
    llm: LLMClient,
    db_path: Path,
    artifact_dir: Path | None = None,
    max_sql_attempts: int = 3,
    max_python_attempts: int = 2,
):
    """Compile and return the stateful LangGraph workflow."""

    def inspect_schema(state: AnalystState) -> dict[str, Any]:
        t0 = time.perf_counter()
        ctx = get_schema_context(db_path)
        ms = (time.perf_counter() - t0) * 1000
        return {
            "schema_context": ctx,
            "sql_attempts": 0,
            "python_attempts": 0,
            "max_sql_attempts": state.get("max_sql_attempts", max_sql_attempts),
            "max_python_attempts": state.get("max_python_attempts", max_python_attempts),
            "trace": _append_trace(state, "inspect_schema", "ok", "Loaded 6-table schema + enum values", ms),
        }

    def plan_sql(state: AnalystState) -> dict[str, Any]:
        t0 = time.perf_counter()
        user_msg = (
            f"Question: {state['question']}\n\n"
            f"Schema Context:\n{state['schema_context']}"
        )
        resp = llm.complete(SQL_PLANNER_SYSTEM, user_msg, json_mode=True)
        ms = (time.perf_counter() - t0) * 1000
        try:
            parsed = SQLPlanOutput.model_validate(extract_json_object(resp.text))
        except Exception as exc:
            usage = _add_usage(state, resp)
            return {
                **usage,
                "can_answer": False,
                "refusal_reason": f"Planner failed to emit valid structured JSON: {exc}",
                "trace": _append_trace(state, "plan_sql", "error", f"JSON parse failure: {exc}", ms),
            }

        usage = _add_usage(state, resp)
        status = "ok" if parsed.can_answer else "refused"
        detail = parsed.plan if parsed.can_answer else parsed.refusal_reason
        return {
            **usage,
            "can_answer": parsed.can_answer,
            "refusal_reason": parsed.refusal_reason,
            "plan": parsed.plan,
            "sql_query": parsed.sql,
            "needs_python": parsed.needs_python,
            "trace": _append_trace(state, "plan_sql", status, detail[:160], ms),
        }

    def execute_sql(state: AnalystState) -> dict[str, Any]:
        t0 = time.perf_counter()
        attempt = state.get("sql_attempts", 0) + 1
        res = execute_readonly_sql(state.get("sql_query", ""), db_path=db_path)
        ms = (time.perf_counter() - t0) * 1000
        if res.ok:
            return {
                "sql_attempts": attempt,
                "sql_query": res.sql,
                "sql_columns": res.columns,
                "sql_rows": res.rows,
                "sql_row_count": res.row_count,
                "sql_truncated": res.truncated,
                "sql_error": None,
                "trace": _append_trace(
                    state, "execute_sql", "ok", f"Attempt {attempt}: {res.row_count} rows", ms
                ),
            }
        return {
            "sql_attempts": attempt,
            "sql_error": res.error or "Unknown SQL error",
            "trace": _append_trace(
                state, "execute_sql", "error", f"Attempt {attempt}: {(res.error or '')[:140]}", ms
            ),
        }

    def repair_sql(state: AnalystState) -> dict[str, Any]:
        t0 = time.perf_counter()
        user_msg = (
            f"Question: {state['question']}\n\n"
            f"Failed SQL:\n{state.get('sql_query', '')}\n\n"
            f"Exact Error:\n{state.get('sql_error', '')}\n\n"
            f"Schema Context:\n{state['schema_context']}"
        )
        resp = llm.complete(SQL_REPAIR_SYSTEM, user_msg, json_mode=True)
        ms = (time.perf_counter() - t0) * 1000
        usage = _add_usage(state, resp)
        try:
            parsed = SQLPlanOutput.model_validate(extract_json_object(resp.text))
        except Exception as exc:
            return {
                **usage,
                "can_answer": False,
                "refusal_reason": f"Repair step emitted invalid JSON: {exc}",
                "trace": _append_trace(state, "repair_sql", "error", f"JSON parse failure: {exc}", ms),
            }
        return {
            **usage,
            "can_answer": parsed.can_answer,
            "refusal_reason": parsed.refusal_reason,
            "plan": parsed.plan,
            "sql_query": parsed.sql,
            "needs_python": parsed.needs_python,
            "trace": _append_trace(
                state, "repair_sql", "ok" if parsed.can_answer else "refused", parsed.plan[:140], ms
            ),
        }

    def generate_python(state: AnalystState) -> dict[str, Any]:
        t0 = time.perf_counter()
        sample_rows = state.get("sql_rows", [])[:10]
        user_msg = (
            f"Question: {state['question']}\n"
            f"Plan: {state.get('plan', '')}\n"
            f"Executed SQL: {state.get('sql_query', '')}\n"
            f"SQL Columns: {state.get('sql_columns', [])}\n"
            f"Row Count: {state.get('sql_row_count', 0)}\n"
            f"Sample Rows (first 10): {json.dumps(sample_rows, default=str)}\n"
        )
        if state.get("python_error"):
            user_msg += (
                f"\nPrevious Python Code:\n{state.get('python_code', '')}\n"
                f"Previous Error:\n{state['python_error']}\nFix the code."
            )
        resp = llm.complete(PYTHON_ANALYST_SYSTEM, user_msg, json_mode=True)
        ms = (time.perf_counter() - t0) * 1000
        usage = _add_usage(state, resp)
        try:
            parsed = PythonCodeOutput.model_validate(extract_json_object(resp.text))
        except Exception as exc:
            return {
                **usage,
                "python_error": f"PythonCodeOutput JSON parse error: {exc}",
                "trace": _append_trace(state, "generate_python", "error", str(exc)[:140], ms),
            }
        return {
            **usage,
            "python_code": parsed.code,
            "python_error": None,
            "trace": _append_trace(state, "generate_python", "ok", "Generated sandboxed Python script", ms),
        }

    def execute_python(state: AnalystState) -> dict[str, Any]:
        t0 = time.perf_counter()
        attempt = state.get("python_attempts", 0) + 1
        if state.get("python_error"):
            ms = (time.perf_counter() - t0) * 1000
            return {
                "python_attempts": attempt,
                "trace": _append_trace(state, "execute_python", "error", state["python_error"][:140], ms),
            }
        res = run_python_sandbox(
            code=state.get("python_code", ""),
            rows=state.get("sql_rows", []),
            artifact_dir=artifact_dir,
        )
        ms = (time.perf_counter() - t0) * 1000
        if res.ok:
            return {
                "python_attempts": attempt,
                "python_stdout": res.stdout,
                "python_result": res.result,
                "chart_path": res.chart_path,
                "python_error": None,
                "trace": _append_trace(state, "execute_python", "ok", f"Attempt {attempt} succeeded", ms),
            }
        return {
            "python_attempts": attempt,
            "python_stdout": res.stdout,
            "python_error": res.error or "Unknown sandbox error",
            "trace": _append_trace(
                state, "execute_python", "error", f"Attempt {attempt}: {(res.error or '')[:140]}", ms
            ),
        }

    def synthesize_answer(state: AnalystState) -> dict[str, Any]:
        t0 = time.perf_counter()
        rows_json = json.dumps(state.get("sql_rows", []), default=str)
        user_msg = (
            f"Question: {state['question']}\n"
            f"Executed SQL: {state.get('sql_query', '')}\n"
            f"Row count: {state.get('sql_row_count', 0)} (truncated={state.get('sql_truncated', False)})\n"
            f"<untrusted_database_rows>\n{rows_json}\n</untrusted_database_rows>\n"
        )
        if state.get("needs_python"):
            user_msg += (
                f"\nPython result: {json.dumps(state.get('python_result'), default=str)}\n"
                f"Python stdout: {state.get('python_stdout', '')}\n"
            )
            if state.get("chart_path"):
                user_msg += f"Chart saved at: {state['chart_path']}\n"

        resp = llm.complete(SYNTHESIZER_SYSTEM, user_msg, json_mode=True)
        ms = (time.perf_counter() - t0) * 1000
        usage = _add_usage(state, resp)
        try:
            parsed = FinalAnswerOutput.model_validate(extract_json_object(resp.text))
            return {
                **usage,
                "answer": parsed.answer,
                "key_metrics": parsed.key_metrics,
                "trace": _append_trace(state, "synthesize_answer", "ok", "Grounded final answer", ms),
            }
        except Exception:
            return {
                **usage,
                "answer": resp.text.strip(),
                "key_metrics": {"raw_rows": state.get("sql_rows", [])[:10]},
                "trace": _append_trace(state, "synthesize_answer", "fallback", "Used raw text output", ms),
            }

    def refuse_or_fail(state: AnalystState) -> dict[str, Any]:
        t0 = time.perf_counter()
        reason = state.get("refusal_reason") or state.get("sql_error") or state.get("python_error") or "Unable to safely answer."
        ms = (time.perf_counter() - t0) * 1000
        return {
            "answer": f"Cannot complete this request safely: {reason}",
            "key_metrics": {"refused": True, "reason": reason},
            "trace": _append_trace(state, "refuse_or_fail", "refused", reason[:140], ms),
        }

    def route_after_plan(state: AnalystState) -> str:
        return "execute_sql" if state.get("can_answer", False) else "refuse_or_fail"

    def route_after_sql(state: AnalystState) -> str:
        if state.get("sql_error"):
            if state.get("sql_attempts", 0) < state.get("max_sql_attempts", max_sql_attempts):
                return "repair_sql"
            return "refuse_or_fail"
        return "generate_python" if state.get("needs_python") else "synthesize_answer"

    def route_after_repair(state: AnalystState) -> str:
        return "execute_sql" if state.get("can_answer", False) else "refuse_or_fail"

    def route_after_python(state: AnalystState) -> str:
        if state.get("python_error"):
            if state.get("python_attempts", 0) < state.get("max_python_attempts", max_python_attempts):
                return "generate_python"
            return "refuse_or_fail"
        return "synthesize_answer"

    builder = StateGraph(AnalystState)
    builder.add_node("inspect_schema", inspect_schema)
    builder.add_node("plan_sql", plan_sql)
    builder.add_node("execute_sql", execute_sql)
    builder.add_node("repair_sql", repair_sql)
    builder.add_node("generate_python", generate_python)
    builder.add_node("execute_python", execute_python)
    builder.add_node("synthesize_answer", synthesize_answer)
    builder.add_node("refuse_or_fail", refuse_or_fail)

    builder.add_edge(START, "inspect_schema")
    builder.add_edge("inspect_schema", "plan_sql")
    builder.add_conditional_edges(
        "plan_sql", route_after_plan, {"execute_sql": "execute_sql", "refuse_or_fail": "refuse_or_fail"}
    )
    builder.add_conditional_edges(
        "execute_sql",
        route_after_sql,
        {
            "repair_sql": "repair_sql",
            "refuse_or_fail": "refuse_or_fail",
            "generate_python": "generate_python",
            "synthesize_answer": "synthesize_answer",
        },
    )
    builder.add_conditional_edges(
        "repair_sql", route_after_repair, {"execute_sql": "execute_sql", "refuse_or_fail": "refuse_or_fail"}
    )
    builder.add_edge("generate_python", "execute_python")
    builder.add_conditional_edges(
        "execute_python",
        route_after_python,
        {
            "generate_python": "generate_python",
            "refuse_or_fail": "refuse_or_fail",
            "synthesize_answer": "synthesize_answer",
        },
    )
    builder.add_edge("synthesize_answer", END)
    builder.add_edge("refuse_or_fail", END)

    return builder.compile()


def run_agent(
    question: str,
    llm: LLMClient,
    db_path: Path,
    artifact_dir: Path | None = None,
    max_sql_attempts: int = 3,
    max_python_attempts: int = 2,
) -> AnalystState:
    """Run the compiled LangGraph agent end-to-end with wall-clock timing."""
    graph = build_analyst_graph(
        llm=llm,
        db_path=db_path,
        artifact_dir=artifact_dir,
        max_sql_attempts=max_sql_attempts,
        max_python_attempts=max_python_attempts,
    )
    t0 = time.perf_counter()
    final_state: AnalystState = graph.invoke(
        {
            "question": question,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_usd": 0.0,
            "llm_latency_ms": 0.0,
            "trace": [],
            "max_sql_attempts": max_sql_attempts,
            "max_python_attempts": max_python_attempts,
        }
    )
    final_state["total_latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return final_state
