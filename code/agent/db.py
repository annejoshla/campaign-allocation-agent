"""Read-only, parameterized access to the challenge SQLite databases."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Sequence


DATASET_DIR = Path(__file__).resolve().parents[2] / "dataset"
DATABASES = {
    "ab_tests": "ab_tests.sqlite",
    "ad_limits": "ad_limits.sqlite",
    "ads": "ads.sqlite",
    "case_scopes": "case_scopes.sqlite",
    "delivery_report": "delivery_report.sqlite",
    "outcome_reports": "outcome_reports.sqlite",
    "secondary_reports": "secondary_reports.sqlite",
    "video_segment_metrics": "video_segment_metrics.sqlite",
}


def fetch_all(database: str, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
    """Execute a parameterized SELECT using a read-only SQLite connection."""
    if database not in DATABASES:
        raise ValueError(f"Unknown database: {database}")
    if not sql.lstrip().upper().startswith("SELECT"):
        raise ValueError("Only SELECT statements are allowed")
    path = DATASET_DIR / DATABASES[database]
    uri = f"file:{path.as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute(sql, tuple(params)).fetchall()]


def fetch_one(database: str, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None:
    """Execute a parameterized SELECT and return its first row, if present."""
    rows = fetch_all(database, sql, params)
    return rows[0] if rows else None
