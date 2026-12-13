"""Compact evidence retrieval tools; every returned record carries its source ID."""

from __future__ import annotations

import json
from datetime import date
from functools import wraps
from pathlib import Path
import threading
from typing import Any, Callable, TypeVar, cast

from .db import DATASET_DIR, fetch_all, fetch_one

_TOOL_LOG = Path(__file__).resolve().parents[1] / "logs" / "tool_calls.jsonl"
_TOOL_LOG_LOCK = threading.Lock()
_RUN_ID = "unassigned"
F = TypeVar("F", bound=Callable[..., str])


def set_run_id(run_id: str) -> None:
    global _RUN_ID
    _RUN_ID = run_id


def _json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)


def _logged_tool(function: F) -> F:
    @wraps(function)
    def wrapped(*args: Any, **kwargs: Any) -> str:
        result = function(*args, **kwargs)
        payload = json.loads(result)
        source_ids = payload.get("source_ids", [])
        if payload.get("source_id"):
            source_ids = [*source_ids, payload["source_id"]]
        _TOOL_LOG.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "tool_name": function.__name__,
            "run_id": _RUN_ID,
            "arguments": {"args": args, **kwargs},
            "source_ids": list(dict.fromkeys(source_ids)),
        }
        with _TOOL_LOG_LOCK, _TOOL_LOG.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry, separators=(",", ":"), ensure_ascii=False, default=str) + "\n")
        return result

    return cast(F, wrapped)


@_logged_tool
def get_brief(campaign_id: str) -> str:
    matches = []
    for path in sorted((DATASET_DIR / "campaign_briefs").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if f"`{campaign_id}`" in text:
            matches.append({"source_id": f"brief:{campaign_id}", "path": path.name, "text": text})
    if len(matches) != 1:
        raise LookupError(f"Expected one brief for {campaign_id}; found {len(matches)}")
    return _json(matches[0])


@_logged_tool
def get_case_scopes(case_id: str) -> str:
    rows = fetch_all(
        "case_scopes",
        "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
        (case_id,),
    )
    return _json({"case_id": case_id, "scopes": rows, "source_ids": [r["scope_id"] for r in rows]})


@_logged_tool
def get_ad_limits(scope_id: str, ad_id: str | None = None, as_of: str | None = None) -> str:
    clauses = ["scope_id = ?"]
    params: list[Any] = [scope_id]
    if ad_id is not None:
        clauses.append("ad_id = ?")
        params.append(ad_id)
    if as_of is not None:
        date.fromisoformat(as_of)
        clauses.extend(("effective_on <= ?", "reported_on <= ?"))
        params.extend((as_of, as_of))
    rows = fetch_all(
        "ad_limits",
        f"SELECT * FROM ad_limits WHERE {' AND '.join(clauses)} ORDER BY ad_id, effective_on DESC, reported_on DESC",
        params,
    )
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        latest.setdefault((row["scope_id"], row["ad_id"]), row)
    result = list(latest.values())
    return _json({"limits": result, "source_ids": [r["limit_id"] for r in result]})


@_logged_tool
def query_delivery(scope_id: str, filters: dict[str, str] | None = None, as_of: str | None = None) -> str:
    filters = filters or {}
    clauses = ["scope_id = ?"]
    params: list[Any] = [scope_id]
    if as_of is not None:
        date.fromisoformat(as_of)
        clauses.append("delivery_date <= ?")
        params.append(as_of)
    if filters.get("delivery_date_from"):
        clauses.append("delivery_date >= ?")
        params.append(filters["delivery_date_from"])
    if filters.get("delivery_date_to"):
        clauses.append("delivery_date <= ?")
        params.append(filters["delivery_date_to"])
    if filters.get("ad_id"):
        clauses.append("ad_id = ?")
        params.append(filters["ad_id"])
    deliveries = fetch_all(
        "delivery_report",
        f"SELECT * FROM delivery_report WHERE {' AND '.join(clauses)} ORDER BY delivery_date, delivery_id",
        params,
    )
    enriched: list[dict[str, Any]] = []
    for delivery in deliveries:
        ad = fetch_one("ads", "SELECT * FROM ads WHERE ad_id = ?", (delivery["ad_id"],))
        if ad is None:
            raise LookupError(f"Delivery {delivery['delivery_id']} references missing ad {delivery['ad_id']}")
        if filters.get("campaign_id") and ad["campaign_id"] != filters["campaign_id"]:
            continue
        if filters.get("ad_source") and ad["ad_source"] != filters["ad_source"]:
            continue
        enriched.append({**delivery, "ad": ad})
    return _json({"scope_id": scope_id, "deliveries": enriched, "source_ids": [r["delivery_id"] for r in enriched]})


@_logged_tool
def get_funnel(delivery_id: str, as_of: str, event: str | None = None) -> str:
    date.fromisoformat(as_of)
    clauses = ["delivery_id = ?", "reported_on <= ?"]
    params: list[Any] = [delivery_id, as_of]
    if event is not None:
        clauses.append("event = ?")
        params.append(event)
    rows = fetch_all(
        "outcome_reports",
        f"SELECT * FROM outcome_reports WHERE {' AND '.join(clauses)} ORDER BY event, stage, reported_on DESC",
        params,
    )
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        latest.setdefault((row["event"], row["stage"]), row)
    selected = list(latest.values())
    for row in selected:
        row["status"] = (
            "pending"
            if row["count"] is None or (row["settles_on"] and row["settles_on"] > as_of)
            else "confirmed"
        )
    return _json({"delivery_id": delivery_id, "reports": selected, "source_ids": [r["report_id"] for r in selected]})


@_logged_tool
def get_secondary(delivery_id: str, as_of: str, metric: str | None = None) -> str:
    date.fromisoformat(as_of)
    clauses = ["delivery_id = ?", "reported_on <= ?"]
    params: list[Any] = [delivery_id, as_of]
    if metric is not None:
        clauses.append("metric = ?")
        params.append(metric)
    rows = fetch_all(
        "secondary_reports",
        f"SELECT * FROM secondary_reports WHERE {' AND '.join(clauses)} ORDER BY metric, reported_on DESC",
        params,
    )
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        latest.setdefault(row["metric"], row)
    selected = list(latest.values())
    for row in selected:
        row["status"] = (
            "pending"
            if row["numerator"] is None or (row["settles_on"] and row["settles_on"] > as_of)
            else "confirmed"
        )
    return _json({"delivery_id": delivery_id, "reports": selected, "source_ids": [r["report_id"] for r in selected]})


@_logged_tool
def get_ab_test(delivery_id: str | None = None, ad_id: str | None = None, as_of: str | None = None) -> str:
    if (delivery_id is None) == (ad_id is None):
        raise ValueError("Provide exactly one of delivery_id or ad_id")
    date_limit = as_of or "9999-12-31"
    date.fromisoformat(date_limit)
    matching = (
        [delivery_id]
        if delivery_id is not None
        else [
            row["delivery_id"]
            for row in fetch_all("delivery_report", "SELECT delivery_id FROM delivery_report WHERE ad_id = ?", (ad_id,))
        ]
    )
    if not matching:
        return _json({"comparisons": [], "source_ids": []})
    marks = ",".join("?" for _ in matching)
    tests = fetch_all(
        "ab_tests",
        f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({marks}) AND reported_on <= ?",
        (*matching, date_limit),
    )
    comparison_ids = [r["comparison_id"] for r in tests]
    if not comparison_ids:
        return _json({"comparisons": [], "source_ids": []})
    marks = ",".join("?" for _ in comparison_ids)
    rows = fetch_all(
        "ab_tests",
        f"SELECT * FROM ab_tests WHERE comparison_id IN ({marks}) AND reported_on <= ? ORDER BY comparison_id, arm_id, delivery_id",
        (*comparison_ids, date_limit),
    )
    return _json({"comparisons": rows, "source_ids": [r["comparison_id"] for r in rows]})


@_logged_tool
def get_video_segments(
    delivery_id: str,
    start: int | None = None,
    end: int | None = None,
    as_of: str | None = None,
) -> str:
    clauses = ["delivery_id = ?"]
    params: list[Any] = [delivery_id]
    if start is not None:
        clauses.append("segment_end_ms > ?")
        params.append(start)
    if end is not None:
        clauses.append("segment_start_ms < ?")
        params.append(end)
    if as_of is not None:
        date.fromisoformat(as_of)
        clauses.append("reported_on <= ?")
        params.append(as_of)
    rows = fetch_all(
        "video_segment_metrics",
        f"SELECT * FROM video_segment_metrics WHERE {' AND '.join(clauses)} ORDER BY segment_start_ms",
        params,
    )
    return _json({"delivery_id": delivery_id, "segments": rows, "source_ids": [r["segment_report_id"] for r in rows]})


@_logged_tool
def inspect_creative(ad_id: str) -> str:
    ad = fetch_one("ads", "SELECT * FROM ads WHERE ad_id = ?", (ad_id,))
    if ad is None:
        raise LookupError(f"Unknown ad: {ad_id}")
    media_path = (DATASET_DIR / ad["media_path"]).resolve() if ad["media_path"] else None
    dataset_root = DATASET_DIR.resolve()
    if media_path is not None and dataset_root not in media_path.parents:
        raise ValueError(f"Creative path escapes dataset directory for {ad_id}")
    return _json(
        {
            "source_id": ad_id,
            **ad,
            "media_exists": bool(media_path and media_path.is_file()),
            "media_size_bytes": media_path.stat().st_size if media_path and media_path.is_file() else None,
        }
    )
