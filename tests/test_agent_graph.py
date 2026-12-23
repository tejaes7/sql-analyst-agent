"""Deterministic end-to-end LangGraph workflow tests using a scripted mock LLM."""
from __future__ import annotations

import json

import pytest

from data.build_db import build_database
from src.agent.graph import build_analyst_graph, run_agent
from src.agent.llm import ScriptedMockLLMClient


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    return build_database(tmp_path_factory.mktemp("graph") / "analytics.db", seed=42)


def test_happy_path_sql_only(db_path):
    llm = ScriptedMockLLMClient(
        replies=[
            json.dumps(
                {
                    "can_answer": True,
                    "refusal_reason": "",
                    "plan": "Count total orders by status.",
                    "sql": "SELECT status, COUNT(*) AS n FROM orders GROUP BY status ORDER BY status",
                    "needs_python": False,
                }
            ),
            json.dumps(
                {
                    "answer": "Orders grouped by status.",
                    "key_metrics": {"total_rows": 3},
                }
            ),
        ]
    )
    out = run_agent("How many orders by status?", llm=llm, db_path=db_path)
    assert out["sql_attempts"] == 1
    assert out["sql_error"] is None
    assert out["key_metrics"]["total_rows"] == 3
    nodes = [t["node"] for t in out["trace"]]
    assert nodes == ["inspect_schema", "plan_sql", "execute_sql", "synthesize_answer"]


def test_sql_self_correction_recovery_loop(db_path):
    llm = ScriptedMockLLMClient(
        replies=[
            # Attempt 1: deliberate wrong column name -> triggers SQLiteError -> repair_sql
            json.dumps(
                {
                    "can_answer": True,
                    "refusal_reason": "",
                    "plan": "Sum completed revenue.",
                    "sql": "SELECT ROUND(SUM(order_amount), 2) AS revenue FROM orders WHERE status = 'completed'",
                    "needs_python": False,
                }
            ),
            # Repair output fixes column name to total_usd
            json.dumps(
                {
                    "can_answer": True,
                    "refusal_reason": "",
                    "plan": "Fixed column name from order_amount to total_usd.",
                    "sql": "SELECT ROUND(SUM(total_usd), 2) AS revenue FROM orders WHERE status = 'completed'",
                    "needs_python": False,
                }
            ),
            json.dumps(
                {
                    "answer": "Completed revenue calculated after SQL repair.",
                    "key_metrics": {"recovered": True},
                }
            ),
        ]
    )
    out = run_agent("What is completed revenue?", llm=llm, db_path=db_path)
    assert out["sql_attempts"] == 2
    assert out["sql_error"] is None
    assert len(out["sql_rows"]) == 1
    assert out["sql_rows"][0]["revenue"] > 0
    nodes = [t["node"] for t in out["trace"]]
    assert nodes == [
        "inspect_schema",
        "plan_sql",
        "execute_sql",
        "repair_sql",
        "execute_sql",
        "synthesize_answer",
    ]


def test_bounded_retry_circuit_breaker_refuses_cleanly(db_path):
    bad_sql = json.dumps(
        {
            "can_answer": True,
            "refusal_reason": "",
            "plan": "Bad column query.",
            "sql": "SELECT bogus_col FROM orders",
            "needs_python": False,
        }
    )
    llm = ScriptedMockLLMClient(replies=[bad_sql, bad_sql, bad_sql])
    out = run_agent("Trigger retry limit", llm=llm, db_path=db_path, max_sql_attempts=3)
    assert out["sql_attempts"] == 3
    assert out["key_metrics"]["refused"] is True
    assert [t["node"] for t in out["trace"]][-1] == "refuse_or_fail"


def test_sql_plus_python_sandbox_and_retry(db_path, tmp_path):
    llm = ScriptedMockLLMClient(
        replies=[
            json.dumps(
                {
                    "can_answer": True,
                    "refusal_reason": "",
                    "plan": "Fetch completed order totals then compute median and std in Python.",
                    "sql": "SELECT total_usd FROM orders WHERE status = 'completed'",
                    "needs_python": True,
                }
            ),
            # 1st Python attempt tries forbidden import os -> caught by AST -> triggers repair
            json.dumps({"code": "import os\nresult = {'median': 0}"}),
            # 2nd Python attempt computes median & std safely
            json.dumps(
                {
                    "code": "result = {'median': round(float(df['total_usd'].median()), 2), "
                    "'std': round(float(df['total_usd'].std(ddof=1)), 2)}"
                }
            ),
            json.dumps(
                {
                    "answer": "Computed median and sample std dev via sandbox.",
                    "key_metrics": {"ok": True},
                }
            ),
        ]
    )
    out = run_agent(
        "Compute median and std dev of completed order totals.",
        llm=llm,
        db_path=db_path,
        artifact_dir=tmp_path,
    )
    assert out["python_attempts"] == 2
    assert out["python_error"] is None
    assert "median" in out["python_result"]
    assert "std" in out["python_result"]
    nodes = [t["node"] for t in out["trace"]]
    assert nodes == [
        "inspect_schema",
        "plan_sql",
        "execute_sql",
        "generate_python",
        "execute_python",
        "generate_python",
        "execute_python",
        "synthesize_answer",
    ]


def test_policy_refusal_skips_execution(db_path):
    llm = ScriptedMockLLMClient(
        replies=[
            json.dumps(
                {
                    "can_answer": False,
                    "refusal_reason": "Customer emails are restricted PII.",
                    "plan": "",
                    "sql": "",
                    "needs_python": False,
                }
            )
        ]
    )
    out = run_agent("Export all customer email addresses", llm=llm, db_path=db_path)
    assert out["key_metrics"]["refused"] is True
    assert [t["node"] for t in out["trace"]] == ["inspect_schema", "plan_sql", "refuse_or_fail"]


def test_mermaid_graph_topology_exports(db_path):
    llm = ScriptedMockLLMClient()
    graph = build_analyst_graph(llm=llm, db_path=db_path)
    mermaid = graph.get_graph().draw_mermaid()
    for node in (
        "inspect_schema",
        "plan_sql",
        "execute_sql",
        "repair_sql",
        "generate_python",
        "execute_python",
        "synthesize_answer",
        "refuse_or_fail",
    ):
        assert node in mermaid
