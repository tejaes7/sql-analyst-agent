"""FastAPI endpoint tests using TestClient and offline scripted LLM."""
from __future__ import annotations

import json

from fastapi.testclient import TestClient

from data.build_db import DB_PATH, build_database
from src import api
from src.agent.llm import ScriptedMockLLMClient


def test_health_schema_and_ask_endpoints(monkeypatch):
    build_database(DB_PATH, seed=42)
    mock = ScriptedMockLLMClient(
        replies=[
            json.dumps(
                {
                    "can_answer": True,
                    "refusal_reason": "",
                    "plan": "Count customers.",
                    "sql": "SELECT COUNT(*) AS n FROM customers",
                    "needs_python": False,
                }
            ),
            json.dumps({"answer": "There are 80 customers.", "key_metrics": {"customers": 80}}),
        ]
    )
    monkeypatch.setattr(api, "build_llm_client", lambda provider="groq", model=None: mock)

    client = TestClient(api.app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["db_exists"] is True

    r_schema = client.get("/schema")
    assert r_schema.status_code == 200
    assert "orders" in r_schema.json()["schema"]

    r_ask = client.post("/ask", json={"question": "How many customers exist?"})
    assert r_ask.status_code == 200
    body = r_ask.json()
    assert body["key_metrics"]["customers"] == 80
    assert "80" in body["answer"]
