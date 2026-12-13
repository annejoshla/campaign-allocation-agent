"""Shared request loading and indexed read-only data for evaluator checks."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.db import fetch_all


ROOT = Path(__file__).resolve().parents[2]


@dataclass
class DBIndex:
    scopes: dict[str, dict[str, Any]]
    deliveries: dict[str, dict[str, Any]]
    ads: dict[str, dict[str, Any]]
    outcomes: dict[str, list[dict[str, Any]]]
    outcome_by_id: dict[str, dict[str, Any]]
    secondary: dict[str, list[dict[str, Any]]]
    secondary_by_id: dict[str, dict[str, Any]]
    ad_limits: dict[tuple[str, str], list[dict[str, Any]]]
    ad_limit_by_id: dict[str, dict[str, Any]]
    ab_tests: dict[str, list[dict[str, Any]]]
    video_segments: dict[str, dict[str, Any]]


def load_index() -> DBIndex:
    scopes = {row["scope_id"]: row for row in fetch_all("case_scopes", "SELECT * FROM case_scopes")}
    deliveries = {
        row["delivery_id"]: row for row in fetch_all("delivery_report", "SELECT * FROM delivery_report")
    }
    ads = {row["ad_id"]: row for row in fetch_all("ads", "SELECT * FROM ads")}
    outcome_rows = fetch_all("outcome_reports", "SELECT * FROM outcome_reports")
    outcomes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in outcome_rows:
        outcomes[row["delivery_id"]].append(row)
    secondary_rows = fetch_all("secondary_reports", "SELECT * FROM secondary_reports")
    secondary: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in secondary_rows:
        secondary[row["delivery_id"]].append(row)
    limit_rows = fetch_all("ad_limits", "SELECT * FROM ad_limits")
    ad_limits: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in limit_rows:
        ad_limits[(row["scope_id"], row["ad_id"])].append(row)
    ab_tests: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in fetch_all("ab_tests", "SELECT * FROM ab_tests"):
        ab_tests[row["comparison_id"]].append(row)
    segments = {
        row["segment_report_id"]: row
        for row in fetch_all("video_segment_metrics", "SELECT * FROM video_segment_metrics")
    }
    return DBIndex(
        scopes,
        deliveries,
        ads,
        outcomes,
        {row["report_id"]: row for row in outcome_rows},
        secondary,
        {row["report_id"]: row for row in secondary_rows},
        ad_limits,
        {row["limit_id"]: row for row in limit_rows},
        ab_tests,
        segments,
    )


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def parse_array(row: dict[str, str], column: str) -> list[dict[str, Any]]:
    value = json.loads(row[column])
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise ValueError(f"{column} is not a JSON array of objects")
    return value


def load_tool_calls(path: Path, run_id: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    calls = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            if item.get("run_id") == run_id:
                calls.append(item)
    return calls


def latest_by_date(rows: list[dict[str, Any]], cutoff: str) -> dict[tuple[str, str], dict[str, Any]]:
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for row in sorted(rows, key=lambda item: item["reported_on"], reverse=True):
        if row["reported_on"] <= cutoff:
            latest.setdefault((row.get("event", ""), row.get("stage", "")), row)
    return latest
