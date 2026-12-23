"""Tests for deterministic database construction and schema grounding."""
from __future__ import annotations

import sqlite3

from data.build_db import build_database
from src.agent.database import get_schema_context


def test_database_builds_deterministically_and_reconciles(tmp_path):
    db1 = build_database(tmp_path / "a.db", seed=42)
    db2 = build_database(tmp_path / "b.db", seed=42)

    c1 = sqlite3.connect(db1)
    c2 = sqlite3.connect(db2)
    try:
        for tbl in ("customers", "plans", "subscriptions", "orders", "order_items", "support_tickets"):
            rows1 = c1.execute(f"SELECT * FROM {tbl}").fetchall()
            rows2 = c2.execute(f"SELECT * FROM {tbl}").fetchall()
            assert rows1 == rows2
            assert len(rows1) > 0

        # Every order's total_usd must equal sum(line items) - COALESCE(discount_usd, 0)
        mismatches = c1.execute(
            """
            SELECT o.order_id, o.total_usd,
                   ROUND(MAX(0.0, SUM(oi.quantity * oi.unit_price_usd) - COALESCE(o.discount_usd, 0)), 2) AS expected
            FROM orders o
            JOIN order_items oi ON o.order_id = oi.order_id
            GROUP BY o.order_id
            HAVING ABS(o.total_usd - expected) > 1e-6
            """
        ).fetchall()
        assert mismatches == []
    finally:
        c1.close()
        c2.close()


def test_schema_context_has_enums_and_pii_marker(tmp_path):
    db = build_database(tmp_path / "a.db", seed=42)
    ctx = get_schema_context(db)
    assert "'completed'" in ctx
    assert "'refunded'" in ctx
    assert "RESTRICTED PII" in ctx
    assert "support_tickets" in ctx
