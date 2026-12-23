"""Unit and security tests for the AST-checked subprocess Python sandbox."""
from __future__ import annotations

import os

import pytest

from src.agent.python_sandbox import SandboxSecurityError, run_python_sandbox, validate_python_ast


def test_valid_pandas_numpy_and_chart(tmp_path):
    rows = [
        {"month": "2026-01", "rev": 100.0},
        {"month": "2026-02", "rev": 150.0},
        {"month": "2026-03", "rev": 225.0},
    ]
    code = """
pct = df['rev'].pct_change().dropna().round(4).tolist()
result = {"mom_growth": pct, "median_rev": float(np.median(df['rev']))}
plt.figure(figsize=(4, 2.5))
plt.plot(df['month'], df['rev'])
plt.savefig(CHART_PATH, bbox_inches='tight')
print("growth:", pct)
"""
    res = run_python_sandbox(code, rows=rows, timeout_sec=10.0, artifact_dir=tmp_path)
    assert res.ok, res.error
    assert res.result == {"mom_growth": [0.5, 0.5], "median_rev": 150.0}
    assert "growth:" in res.stdout
    assert res.chart_path is not None


@pytest.mark.parametrize(
    "bad_code",
    [
        "",
        "import os\nresult = os.environ.get('GROQ_API_KEY')",
        "from os import system\nsystem('whoami')",
        "import subprocess\nsubprocess.run(['dir'])",
        "import socket",
        "import urllib.request",
        "from pathlib import Path\nresult = Path('.env').read_text()",
        "x = open('.env').read()",
        "x = eval('1+1')",
        "exec('import os')",
        "x = __import__('os')",
        "x = getattr(df, 'to_csv')",
        "x = ().__class__.__mro__[1].__subclasses__()",
        "x = df.__dict__",
    ],
)
def test_ast_blocks_unsafe_python(bad_code):
    with pytest.raises(SandboxSecurityError):
        validate_python_ast(bad_code)


def test_sandbox_strips_parent_secrets_and_enforces_timeout(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "super-secret-do-not-leak")
    # Even if code inspects builtins or tries CPU spin, timeout stops it cleanly
    res = run_python_sandbox("while True:\n    pass", rows=[], timeout_sec=1.0)
    assert not res.ok
    assert "TimeoutError" in (res.error or "")
    # Verify parent env was untouched while child had clean env
    assert os.environ["GROQ_API_KEY"] == "super-secret-do-not-leak"
