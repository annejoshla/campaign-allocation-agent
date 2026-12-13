"""Deterministic schema, arithmetic, eligibility, and cap validation."""

from __future__ import annotations

import json
import math
from typing import Any


OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]
JSON_COLUMNS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]


def parse_json_array(value: str, column: str) -> list[dict[str, Any]]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as error:
        raise ValueError(f"{column} is not valid JSON: {error}") from error
    if not isinstance(parsed, list) or any(not isinstance(item, dict) for item in parsed):
        raise ValueError(f"{column} must be a JSON array of objects")
    return parsed


def validate_plan(
    row: dict[str, Any],
    budget_usd: float,
    eligible_scope_ids: set[str],
    candidate_caps: dict[tuple[str, str], float],
    scope_caps: dict[str, float | None],
    secondary_pass: dict[tuple[str, str], bool],
    ad_sources: dict[str, str],
) -> list[str]:
    """Return all deterministic plan errors; an empty list means valid."""
    errors: list[str] = []
    if list(row) != OUTPUT_COLUMNS:
        errors.append("Output columns or order do not match the published contract")
        return errors
    arrays: dict[str, list[dict[str, Any]]] = {}
    for column in JSON_COLUMNS:
        try:
            arrays[column] = parse_json_array(row[column], column)
        except ValueError as error:
            errors.append(str(error))
    try:
        unallocated = float(row["unallocated_budget_usd"])
    except (TypeError, ValueError):
        errors.append("unallocated_budget_usd must be numeric")
        return errors
    allocations = arrays.get("allocations_json", [])
    total = 0.0
    by_scope: dict[str, float] = {}
    for allocation in allocations:
        ad_id = allocation.get("ad_variant_id")
        scope = allocation.get("scope")
        scope_id = scope.get("scope_id") if isinstance(scope, dict) else None
        amount = allocation.get("allocation_usd")
        if not isinstance(ad_id, str) or not isinstance(scope_id, str):
            errors.append("Each allocation needs ad_variant_id and scope.scope_id")
            continue
        if not isinstance(amount, (int, float)) or not math.isfinite(amount) or amount < 0:
            errors.append(f"Allocation for {ad_id}/{scope_id} has an invalid amount")
            continue
        key = (ad_id, scope_id)
        if scope_id not in eligible_scope_ids:
            errors.append(f"Allocation uses ineligible scope {scope_id}")
        if ad_sources.get(ad_id) != "campaign":
            errors.append(f"Allocation uses non-client ad {ad_id}")
        if not secondary_pass.get(key, False):
            errors.append(f"Allocation uses an ad that did not pass the secondary limit: {ad_id}/{scope_id}")
        if amount > candidate_caps.get(key, 0.0) + 0.01:
            errors.append(f"Allocation exceeds ad-specific capacity for {ad_id}/{scope_id}")
        total += amount
        by_scope[scope_id] = by_scope.get(scope_id, 0.0) + amount
    if total > budget_usd + 0.01:
        errors.append("Total rollout allocation exceeds the request budget")
    if not math.isclose(total + unallocated, budget_usd, abs_tol=0.01):
        errors.append("Unallocated budget does not reconcile to rollout allocations")
    for scope_id, amount in by_scope.items():
        cap = scope_caps.get(scope_id)
        if cap is not None and amount > cap + 0.01:
            errors.append(f"Allocation exceeds scope cap for {scope_id}")
    return errors
