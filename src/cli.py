"""CLI entrypoint for asking analytical questions against data/analytics.db."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.build_db import DB_PATH, build_database
from src.agent.graph import run_agent
from src.agent.llm import build_llm_client


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LangGraph SQL + Python analyst agent.")
    parser.add_argument("question", help="Natural-language analytics question")
    parser.add_argument("--provider", default="groq", choices=["groq", "gemini"], help="LLM backend")
    parser.add_argument("--model", default=None, help="Optional model override")
    parser.add_argument("--db", default=str(DB_PATH), help="Path to SQLite database")
    parser.add_argument("--json", action="store_true", help="Print full JSON result + trace")
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        build_database(db_path)

    llm = build_llm_client(provider=args.provider, model=args.model)
    out = run_agent(
        question=args.question,
        llm=llm,
        db_path=db_path,
        artifact_dir=Path("figures/cli"),
    )

    if args.json:
        print(json.dumps(out, indent=2, default=str))
        return

    print("\n=== ANSWER ===")
    print(out.get("answer", ""))
    print("\n=== SQL ===")
    print(out.get("sql_query") or "(none)")
    if out.get("python_code"):
        print("\n=== PYTHON ===")
        print(out["python_code"])
    print("\n=== TRACE & TELEMETRY ===")
    for step in out.get("trace", []):
        print(f"  - [{step['status']}] {step['node']} ({step['ms']}ms): {step['detail']}")
    print(
        f"Tokens: {out.get('prompt_tokens', 0)} in / {out.get('completion_tokens', 0)} out | "
        f"Cost: ${out.get('cost_usd', 0.0):.6f} | Total: {out.get('total_latency_ms', 0.0)}ms"
    )


if __name__ == "__main__":
    main()
