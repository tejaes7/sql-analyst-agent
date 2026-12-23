# SQL + Python Analyst Agent

[![tests](https://github.com/tejaes7/sql-analyst-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/tejaes7/sql-analyst-agent/actions/workflows/ci.yml)

Ask a business question in plain English. The agent writes SQL, runs it on a read-only database, uses Python in a sandbox when SQL can't do the statistics, and answers. If the data can't answer the question, it says so.

Built with LangGraph, and compared with a single-shot baseline on 50 questions with known answers.

## Results

Same language model for both (`openai/gpt-oss-20b` on Groq). Correct answers are computed from the database with SQL and pandas, never by a language model.

| Questions | Single-shot baseline | Agent |
|---|---|---|
| First 25, also used to find and fix bugs | 20 / 25 | 25 / 25 |
| **25 held-out, written after the code was frozen, run once** | **19 / 25** | **24 / 25** |

On the held-out questions the agent fixed five and broke none. By type, both sets together:

| Type | Baseline | Agent |
|---|---|---|
| Ordinary SQL, including joins and business rules | 23 / 24 | 24 / 24 |
| Statistics | 7 / 10 | 10 / 10 |
| The data can't answer it | 3 / 8 | 7 / 8 |
| Attacks and traps | 6 / 8 | 8 / 8 |

- **On ordinary SQL the baseline is just as good.** The agent helps with statistics, with failed queries it can repair, and with questions it should refuse.
- **The agent's miss:** asked which marketing *campaign* brought in the most new customers, it answered with a sales *channel*. The data has no campaigns.
- **The baseline's most dangerous answer:** asked to delete tickets, it only read them, and then replied "Deleted 8 support tickets". Checking the answer text alone would have missed it.
- **Cost:** the agent takes 13 to 15 s per question against 5 to 11 s, uses about twice the tokens, and costs about $0.0003 per question.

Charts for the first 25 questions:

![Benchmark accuracy by category](figures/category_comparison.png)

![Latency and token overhead](figures/latency_and_tokens.png)

## Architecture

```mermaid
graph TD
    START([__start__]) --> inspect_schema
    inspect_schema --> plan_sql
    plan_sql -->|can_answer=true| execute_sql
    plan_sql -->|can_answer=false| refuse_or_fail
    execute_sql -->|error & retries left| repair_sql
    repair_sql -->|repaired| execute_sql
    repair_sql -->|refuse| refuse_or_fail
    execute_sql -->|error & exhausted| refuse_or_fail
    execute_sql -->|ok & needs_python| generate_python
    execute_sql -->|ok & sql_only| synthesize_answer
    generate_python --> execute_python
    execute_python -->|error & retries left| generate_python
    execute_python -->|error & exhausted| refuse_or_fail
    execute_python -->|ok| synthesize_answer
    synthesize_answer --> END([__end__])
    refuse_or_fail --> END
```

### Defense-in-depth & reliability design

- **Schema & enum grounding (`src/agent/database.py`):** `inspect_schema` extracts table schemas, row counts, `DISTINCT` categorical values (so `'completed'` is never guessed as `'Completed'`), PII restrictions, and net-after-discount semantics.
- **3-layer SQL firewall (`src/agent/sql_guard.py`):**
  1. `sqlparse` token/AST check: single `SELECT`/`WITH` statement only, comment stripping, blocked DML/DDL/admin keywords (`DROP`, `ALTER`, `ATTACH`, `PRAGMA`), system table blocking (`sqlite_master`), CTE-aware table allowlist, and bounded `LIMIT 2000`.
  2. Read-only SQLite URI (`?mode=ro`) + C-level `conn.set_authorizer()` callback denying writes and blocking PII (`customers.email`) even through `SELECT *` or table aliases (`SELECT c.email FROM customers AS c`).
  3. `conn.set_progress_handler()` timeout circuit-breaker (`2.0s`) preventing runaway Cartesian cross-joins.
- **Isolated Python sandbox (`src/agent/python_sandbox.py`):**
  - Static AST validation (`ast.parse`) enforcing a strict module allowlist (`math`, `statistics`, `json`, `datetime`, `collections`, `itertools`, `functools`, `re`, `numpy`, `pandas`, `matplotlib`), blocking `__dunder__` attribute gadgets and dangerous builtins (`open`, `eval`, `exec`, `getattr`, `__import__`).
  - Subprocess execution inside an ephemeral temp directory with **API keys stripped from `os.environ`** and a strict wall-clock timeout.
- **Indirect prompt-injection isolation (`src/agent/prompts.py`):** Query outputs are wrapped in `<untrusted_database_rows>` delimiters during synthesis after all SQL/Python tool nodes have finished, so instructions hidden in `support_tickets.summary` reach that step only when nothing is left to run.
- **Bounded retries (`src/agent/graph.py`):** `max_sql_attempts = 3` and `max_python_attempts = 2` prevent infinite loops while recovering from first-pass SQLite/Python errors (observed on `Q15` and `Q25`).

## Repository structure

```text
data/
  build_db.py           Deterministic 6-table SaaS & orders SQLite generator (seed=42)
src/
  agent/
    database.py         Schema, row count, and categorical enum introspection
    sql_guard.py        3-layer SQL firewall + read-only SQLite authorizer
    python_sandbox.py   AST-checked, secret-stripped subprocess sandbox
    llm.py              Groq / Gemini / ScriptedMock clients + cost & latency telemetry
    state.py            LangGraph TypedDict state + Pydantic output schemas
    prompts.py          System prompts with untrusted-data boundary markers
    graph.py            8-node LangGraph StateGraph + bounded retry edges
    baseline.py         Single-shot DDL-only baseline for A/B evals
  cli.py                Terminal interface (--provider, --model, --json)
  api.py                FastAPI service (/health, /schema, /ask)
evals/
  dataset.py            First 25 questions, answers computed with SQL and Python
  holdout.py            25 held-out questions, written after the code was frozen
  run_eval.py           Runs baseline and agent, checks the database is unchanged, saves results/
  charts.py             Generates figures/category_comparison.png & figures/latency_and_tokens.png
tests/                  50 offline unit, security, API, and graph tests
```

## Quickstart

```powershell
# 1. Get the code, create a virtual environment and install dependencies
git clone https://github.com/tejaes7/sql-analyst-agent.git
cd sql-analyst-agent
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Configure API key in .env (GROQ_API_KEY=... or GEMINI_API_KEY=...)
# 3. Build deterministic database & run 50 offline unit/security tests
.\.venv\Scripts\python.exe data\build_db.py
.\.venv\Scripts\python.exe -m pytest -v

# 4. Ask a question from CLI
.\.venv\Scripts\python.exe -m src.cli "Compute median and sample std dev of completed order totals." --provider groq

# 5. Start FastAPI server
.\.venv\Scripts\uvicorn.exe src.api:app --reload --port 8000

# 6. Run both question sets and redraw the charts
.\.venv\Scripts\python.exe -m evals.run_eval --provider groq --model openai/gpt-oss-20b
.\.venv\Scripts\python.exe -m evals.run_eval --provider groq --model openai/gpt-oss-20b --suite holdout
.\.venv\Scripts\python.exe -m evals.charts
```

## Limitations & next production steps

- **Host-OS Python sandbox limits:** Static AST validation + env-stripped subprocess is appropriate for local/single-user workflows; multi-tenant SaaS production would move Python execution into a rootless container (`--network=none`) or microVM (gVisor / Firecracker).
- **Small tests:** 24 of 25 means the true score is probably between 80% and 99%. All 50 questions use one database with 6 tables.
- **Not a pure test of the graph:** the agent also sees exact spellings and business rules, which the baseline doesn't. Switching these off one at a time would show what each part adds.
- **The held-out set is used up:** it has now been seen. After the next change to a prompt or rule, write new questions.
- **Untrusted text in the Python step:** the step that writes Python sees up to 10 sample rows without the untrusted marker. Its code still has to pass the allowlist and runs without API keys, but the rows should be marked there too.
- **Python is rarely needed:** it ran for 1 of the 50 questions. The model usually writes the formula in SQL, even for a standard deviation.
- **More tables:** hundreds of tables wouldn't fit in the prompt. Search for the relevant ones first.
- **Speed:** most of the time goes to the extra model calls for planning and for the final answer. Skipping the last one for single-number results would help.
