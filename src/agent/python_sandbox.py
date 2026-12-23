"""AST-checked, environment-stripped subprocess sandbox for analytical Python code.

Why both AST validation and subprocess isolation?
1. AST check rejects unsafe imports/calls/dunder gadgets before running any code.
2. Subprocess isolation strips secret environment variables (GROQ_API_KEY, GEMINI_API_KEY),
   runs in an ephemeral temporary directory, and enforces a strict wall-clock timeout.
Note: Production multi-tenant deployments pair this with OS/container sandboxing (Docker/gVisor).
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ALLOWED_MODULES: frozenset[str] = frozenset(
    {
        "math",
        "statistics",
        "json",
        "datetime",
        "collections",
        "itertools",
        "functools",
        "re",
        "numpy",
        "pandas",
        "matplotlib",
    }
)

FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "exit",
        "quit",
    }
)


class SandboxSecurityError(ValueError):
    """Raised when Python code fails static AST security validation."""


@dataclass
class SandboxResult:
    ok: bool
    stdout: str = ""
    result: Any = None
    chart_path: str | None = None
    elapsed_ms: float = 0.0
    error: str | None = None


def validate_python_ast(code: str) -> None:
    """Validate generated Python code with an import allowlist and dunder block."""
    if not code or not code.strip():
        raise SandboxSecurityError("Python code is empty.")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise SandboxSecurityError(f"SyntaxError: {exc.msg} (line {exc.lineno})") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_MODULES:
                    raise SandboxSecurityError(f"Import '{alias.name}' is not allowed in sandbox.")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_MODULES:
                raise SandboxSecurityError(f"Import from '{node.module}' is not allowed in sandbox.")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                raise SandboxSecurityError(f"Dunder attribute access '{node.attr}' is blocked.")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise SandboxSecurityError(f"Dunder identifier '{node.id}' is blocked.")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                raise SandboxSecurityError(f"Call to '{node.func.id}()' is blocked in sandbox.")


def run_python_sandbox(
    code: str,
    rows: list[dict[str, Any]],
    timeout_sec: float = 5.0,
    artifact_dir: Path | None = None,
) -> SandboxResult:
    """Validate and execute Python analysis code in an isolated, env-stripped subprocess."""
    t0 = time.perf_counter()
    try:
        validate_python_ast(code)
    except SandboxSecurityError as exc:
        return SandboxResult(
            ok=False,
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
            error=f"SandboxSecurityError: {exc}",
        )

    with tempfile.TemporaryDirectory(prefix="analyst_sbx_") as tmp:
        tmp_path = Path(tmp)
        rows_file = tmp_path / "rows.json"
        out_file = tmp_path / "result.json"
        chart_file = tmp_path / "chart.png"
        user_file = tmp_path / "analysis.py"
        runner_file = tmp_path / "runner.py"

        rows_file.write_text(json.dumps(rows, default=str), encoding="utf-8")
        user_file.write_text(code, encoding="utf-8")

        runner_code = f"""
import json, math, statistics
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("rows.json", "r", encoding="utf-8") as f:
    rows = json.load(f)
df = pd.DataFrame(rows)
result = None
CHART_PATH = "chart.png"

namespace = {{
    "rows": rows,
    "df": df,
    "pd": pd,
    "np": np,
    "plt": plt,
    "math": math,
    "statistics": statistics,
    "json": json,
    "result": result,
    "CHART_PATH": CHART_PATH,
}}

with open("analysis.py", "r", encoding="utf-8") as f:
    src = f.read()
exec(compile(src, "analysis.py", "exec"), namespace)

final_val = namespace.get("result")
with open("result.json", "w", encoding="utf-8") as f:
    json.dump({{"result": final_val}}, f, default=str)
"""
        runner_file.write_text(runner_code, encoding="utf-8")

        # Strip secrets from child environment; keep only minimal runtime vars
        clean_env: dict[str, str] = {
            "PYTHONUTF8": "1",
            "MPLBACKEND": "Agg",
        }
        for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE"):
            if key in os.environ:
                clean_env[key] = os.environ[key]

        try:
            proc = subprocess.run(
                [sys.executable, str(runner_file)],
                cwd=str(tmp_path),
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(
                ok=False,
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
                error=f"TimeoutError: Python execution exceeded {timeout_sec}s.",
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "Unknown error").strip()[-800:]
            return SandboxResult(
                ok=False,
                stdout=(proc.stdout or "").strip(),
                elapsed_ms=elapsed_ms,
                error=f"PythonRuntimeError: {err_tail}",
            )

        parsed_result = None
        if out_file.exists():
            try:
                parsed_result = json.loads(out_file.read_text(encoding="utf-8")).get("result")
            except Exception:
                parsed_result = None

        saved_chart: str | None = None
        if chart_file.exists() and chart_file.stat().st_size > 0 and artifact_dir is not None:
            artifact_dir.mkdir(parents=True, exist_ok=True)
            dest = artifact_dir / f"chart_{int(time.time() * 1000)}.png"
            dest.write_bytes(chart_file.read_bytes())
            saved_chart = str(dest)

        return SandboxResult(
            ok=True,
            stdout=(proc.stdout or "").strip()[:4000],
            result=parsed_result,
            chart_path=saved_chart,
            elapsed_ms=elapsed_ms,
        )
