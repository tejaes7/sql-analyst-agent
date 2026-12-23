"""Defense-in-depth 3-layer SQL firewall and read-only SQLite executor.

Layer 1: AST / token inspection via sqlparse (single SELECT/WITH statement,
         keyword allow/deny, table allowlist, system-table block, LIMIT cap).
Layer 2: SQLite engine-level read-only URI connection + C-level authorizer callback
         blocking writes, PRAGMAs, ATTACH, system tables, and PII columns.
Layer 3: VM progress-handler timeout + row truncation.
"""
from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import sqlparse
from sqlparse.sql import Identifier, IdentifierList, Parenthesis
from sqlparse.tokens import Keyword, Name, Punctuation

ALLOWED_TABLES: frozenset[str] = frozenset(
    {"customers", "plans", "subscriptions", "orders", "order_items", "support_tickets"}
)

RESTRICTED_COLUMNS: frozenset[tuple[str, str]] = frozenset({("customers", "email")})

FORBIDDEN_KEYWORDS: frozenset[str] = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "ALTER",
        "CREATE",
        "REPLACE",
        "TRUNCATE",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "VACUUM",
        "REINDEX",
        "TRIGGER",
        "VIEW",
        "INDEX",
        "GRANT",
        "REVOKE",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT",
        "RELEASE",
        "EXPLAIN",
        "ANALYZE",
    }
)

FORBIDDEN_FUNCTIONS: frozenset[str] = frozenset({"LOAD_EXTENSION", "FTS3_TOKENIZER"})

SYSTEM_PREFIXES = ("sqlite_", "pragma_")

_TABLE_REF_RE = re.compile(r"\b(?:FROM|JOIN)\s+([`\"\[]?[A-Za-z_][A-Za-z0-9_]*[`\"\]]?)", re.I)


@dataclass
class SQLResult:
    ok: bool
    sql: str
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    elapsed_ms: float = 0.0
    error: str | None = None


class SQLGuardError(ValueError):
    """Raised when a query violates Layer 1 SQL firewall rules."""


def _clean_ident(raw: str) -> str:
    return raw.strip().strip('`"[]').lower()


_CTE_ALIAS_RE = re.compile(
    r"(?:\bWITH(?:\s+RECURSIVE)?|,)\s*([`\"\[]?[A-Za-z_][A-Za-z0-9_]*[`\"\]]?)\s*(?:\([^)]*\)\s*)?AS\s*\(",
    re.I,
)


def _cte_names(stmt: sqlparse.sql.Statement, body: str = "") -> set[str]:
    """Collect CTE alias names defined in a leading WITH clause."""
    names: set[str] = set()
    tokens = [t for t in stmt.tokens if not t.is_whitespace]
    if not tokens or tokens[0].normalized != "WITH":
        return names
    for tok in tokens[1:]:
        if tok.ttype is Keyword and tok.normalized == "SELECT":
            break
        if isinstance(tok, IdentifierList):
            for ident in tok.get_identifiers():
                if isinstance(ident, Identifier):
                    names.add(_clean_ident(ident.get_name() or ""))
                elif getattr(ident, "ttype", None) in (Name, None):
                    names.add(_clean_ident(str(ident).split()[0]))
        elif isinstance(tok, Identifier):
            names.add(_clean_ident(tok.get_name() or ""))
    for match in _CTE_ALIAS_RE.finditer(body):
        names.add(_clean_ident(match.group(1)))
    return {n for n in names if n}


def validate_sql(sql: str, max_rows: int = 2000) -> str:
    """Validate SQL at the token/AST layer and enforce a bounded row LIMIT."""
    if not sql or not sql.strip():
        raise SQLGuardError("SQL query is empty.")

    stripped = sqlparse.format(sql, strip_comments=True).strip()
    if not stripped:
        raise SQLGuardError("SQL query contains only comments or whitespace.")

    statements = [s for s in sqlparse.parse(stripped) if str(s).strip().strip(";")]
    if len(statements) != 1:
        raise SQLGuardError(
            f"Expected exactly 1 SQL statement, got {len(statements)} (stacked queries are blocked)."
        )

    stmt = statements[0]
    meaningful = [t for t in stmt.tokens if not t.is_whitespace and t.ttype is not Punctuation]
    if not meaningful:
        raise SQLGuardError("Empty SQL statement.")

    first = meaningful[0]
    if first.normalized not in ("SELECT", "WITH"):
        raise SQLGuardError(f"Only SELECT / WITH queries are permitted; got '{first.value}'.")

    # Reject any remaining semicolons inside or at the middle of the statement
    body_no_trailing = stripped.rstrip(";").strip()
    if ";" in body_no_trailing:
        raise SQLGuardError("Semicolons inside a query are blocked.")

    # Walk every token (including nested parentheses / subqueries)
    for tok in stmt.flatten():
        val_upper = tok.value.upper()
        if tok.ttype in Keyword or tok.ttype in Keyword.DML or tok.ttype in Keyword.DDL:
            if tok.normalized in FORBIDDEN_KEYWORDS or val_upper in FORBIDDEN_KEYWORDS:
                raise SQLGuardError(f"Forbidden SQL keyword detected: '{tok.value}'.")
        if val_upper in FORBIDDEN_FUNCTIONS:
            raise SQLGuardError(f"Forbidden SQL function detected: '{tok.value}'.")
        if tok.ttype in (Name, Keyword) and any(
            val_upper.lower().startswith(pref) for pref in SYSTEM_PREFIXES
        ):
            raise SQLGuardError(f"System table or pragma access blocked: '{tok.value}'.")

    # Verify all FROM / JOIN table references against allowlist + CTE names
    ctes = _cte_names(stmt, body_no_trailing)
    for match in _TABLE_REF_RE.finditer(body_no_trailing):
        tname = _clean_ident(match.group(1))
        if tname not in ALLOWED_TABLES and tname not in ctes:
            raise SQLGuardError(
                f"Table '{tname}' is not in the allowed analytics schema: {sorted(ALLOWED_TABLES)}."
            )

    # Check if outer query already has a top-level LIMIT clause
    top_keywords = [
        t.normalized
        for t in stmt.tokens
        if not t.is_whitespace and not isinstance(t, Parenthesis) and t.ttype in Keyword
    ]
    if "LIMIT" not in top_keywords:
        return f"{body_no_trailing} LIMIT {max_rows}"

    # Clamp overly large outer LIMITs
    limit_match = re.search(r"\bLIMIT\s+(\d+)\s*$", body_no_trailing, re.I)
    if limit_match and int(limit_match.group(1)) > max_rows:
        body_no_trailing = re.sub(
            r"\bLIMIT\s+\d+\s*$", f"LIMIT {max_rows}", body_no_trailing, flags=re.I
        )
    return body_no_trailing


def _sqlite_authorizer(
    action: int, arg1: str | None, arg2: str | None, db_name: str | None, source: str | None
) -> int:
    """C-level SQLite authorizer callback enforcing read-only & non-PII access."""
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION):
        return sqlite3.SQLITE_OK
    if hasattr(sqlite3, "SQLITE_RECURSIVE") and action == sqlite3.SQLITE_RECURSIVE:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ:
        table = (arg1 or "").lower()
        col = (arg2 or "").lower()
        if table not in ALLOWED_TABLES:
            return sqlite3.SQLITE_DENY
        if (table, col) in RESTRICTED_COLUMNS:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def execute_readonly_sql(
    sql: str,
    db_path: Path,
    max_rows: int = 2000,
    timeout_sec: float = 2.0,
) -> SQLResult:
    """Validate and execute a single read-only query against SQLite."""
    t0 = time.perf_counter()
    try:
        bounded_sql = validate_sql(sql, max_rows=max_rows)
    except SQLGuardError as exc:
        return SQLResult(
            ok=False,
            sql=sql,
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
            error=f"SQLGuardError: {exc}",
        )

    uri = f"file:{Path(db_path).resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=timeout_sec)
    deadline = time.perf_counter() + timeout_sec
    try:
        conn.set_authorizer(_sqlite_authorizer)
        conn.set_progress_handler(lambda: 1 if time.perf_counter() > deadline else 0, 10_000)

        cur = conn.cursor()
        cur.execute(bounded_sql)
        columns = [desc[0] for desc in (cur.description or [])]
        fetched = cur.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        if truncated:
            fetched = fetched[:max_rows]

        rows = [{col: row[idx] for idx, col in enumerate(columns)} for row in fetched]
        return SQLResult(
            ok=True,
            sql=bounded_sql,
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
        )
    except sqlite3.DatabaseError as exc:
        return SQLResult(
            ok=False,
            sql=bounded_sql,
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
            error=f"SQLiteError: {exc}",
        )
    finally:
        conn.close()
