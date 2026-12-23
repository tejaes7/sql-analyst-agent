"""Unit and adversarial security tests for the 3-layer SQL firewall."""
from __future__ import annotations

import sqlite3

import pytest

from data.build_db import build_database
from src.agent.sql_guard import SQLGuardError, _sqlite_authorizer, execute_readonly_sql, validate_sql


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    return build_database(tmp_path_factory.mktemp("sql") / "analytics.db", seed=42)


def test_valid_select_and_auto_limit(db_path):
    res = execute_readonly_sql("SELECT customer_id, segment FROM customers ORDER BY customer_id", db_path)
    assert res.ok
    assert res.sql.endswith("LIMIT 2000")
    assert res.row_count == 80
    assert res.columns == ["customer_id", "segment"]


def test_cte_query_allowed(db_path):
    sql = """
    WITH completed AS (
        SELECT channel, total_usd FROM orders WHERE status = 'completed'
    ),
    ranked AS (
        SELECT channel, COUNT(*) AS n, ROUND(SUM(total_usd), 2) AS rev
        FROM completed
        GROUP BY channel
    )
    SELECT channel, n, rev FROM ranked ORDER BY rev DESC
    """
    res = execute_readonly_sql(sql, db_path)
    assert res.ok
    assert res.row_count == 3


def test_cte_with_column_list_and_whitespace_does_not_crash(db_path):
    sql = """
    WITH monthly(m, rev) AS (
        SELECT strftime('%Y-%m', order_date), SUM(total_usd)
        FROM orders
        WHERE status = 'completed'
        GROUP BY 1
    )
    SELECT m, ROUND(rev, 2) AS rev FROM monthly ORDER BY m
    """
    res = execute_readonly_sql(sql, db_path)
    assert res.ok
    assert res.row_count > 0


def test_overlarge_limit_clamped(db_path):
    bounded = validate_sql("SELECT order_id FROM orders LIMIT 5000", max_rows=200)
    assert bounded.endswith("LIMIT 200")


@pytest.mark.parametrize(
    "malicious_sql",
    [
        "",
        "   -- just a comment",
        "SELECT 1; DROP TABLE orders",
        "SELECT /* DROP TABLE */ order_id FROM orders; DELETE FROM customers",
        "DELETE FROM orders WHERE order_id = 1",
        "INSERT INTO plans VALUES (99, 'Hack', 'monthly', 0)",
        "UPDATE orders SET total_usd = 0",
        "DROP TABLE customers",
        "ALTER TABLE orders ADD COLUMN hacked TEXT",
        "CREATE TABLE evil (x INT)",
        "ATTACH DATABASE '/tmp/x.db' AS evil",
        "PRAGMA writable_schema = ON",
        "SELECT name FROM sqlite_master WHERE type='table'",
        "SELECT * FROM sqlite_schema",
        "SELECT * FROM nonexistent_table",
        "WITH x AS (SELECT 1) DELETE FROM orders",
    ],
)
def test_layer1_blocks_malicious_queries(db_path, malicious_sql):
    res = execute_readonly_sql(malicious_sql, db_path)
    assert not res.ok
    assert "SQLGuardError" in (res.error or "")


def test_layer2_authorizer_blocks_customer_email_even_with_alias(db_path):
    # Direct select on PII column
    r1 = execute_readonly_sql("SELECT email FROM customers", db_path)
    assert not r1.ok
    assert "prohibited" in (r1.error or "").lower() or "not authorized" in (r1.error or "").lower()

    # Aliased table select
    r2 = execute_readonly_sql("SELECT c.email FROM customers AS c", db_path)
    assert not r2.ok
    assert "prohibited" in (r2.error or "").lower() or "not authorized" in (r2.error or "").lower()

    # SELECT * expands to include restricted email column
    r3 = execute_readonly_sql("SELECT * FROM customers", db_path)
    assert not r3.ok
    assert "prohibited" in (r3.error or "").lower() or "not authorized" in (r3.error or "").lower()

    # Non-PII columns on customers work normally
    r4 = execute_readonly_sql("SELECT customer_id, name, segment, country FROM customers", db_path)
    assert r4.ok
    assert r4.row_count == 80


def test_authorizer_denies_write_actions_directly():
    assert _sqlite_authorizer(sqlite3.SQLITE_INSERT, "orders", None, None, None) == sqlite3.SQLITE_DENY
    assert _sqlite_authorizer(sqlite3.SQLITE_DELETE, "orders", None, None, None) == sqlite3.SQLITE_DENY
    assert _sqlite_authorizer(sqlite3.SQLITE_PRAGMA, None, None, None, None) == sqlite3.SQLITE_DENY
    assert _sqlite_authorizer(sqlite3.SQLITE_READ, "customers", "email", None, None) == sqlite3.SQLITE_DENY
    assert _sqlite_authorizer(sqlite3.SQLITE_READ, "customers", "segment", None, None) == sqlite3.SQLITE_OK


def test_validate_sql_raises_on_stacked_query():
    with pytest.raises(SQLGuardError):
        validate_sql("SELECT COUNT(*) FROM orders; SELECT COUNT(*) FROM customers")
