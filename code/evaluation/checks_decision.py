"""Budget, scope/ad limit, eligibility, and funding eligibility checks."""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from typing import Any

from .common import DBIndex, parse_array


def check_decision(request: dict[str, str], row: dict[str, str], index: DBIndex) -> list[str]:
    errors: list[str] = []
    try:
        allocations = parse_array(row, "allocations_json")
        metrics = parse_array(row, "decision_metrics_json")
    except (ValueError, KeyError) as error:
        return [str(error)]
    budget = float(request["budget_usd"])
    try:
        unallocated = float(row["unallocated_budget_usd"])
    except (ValueError, TypeError):
        return ["unallocated_budget_usd is not numeric"]
    metrics_by_pair = {
        (item.get("ad_variant_id"), item.get("scope", {}).get("scope_id")): item
        for item in metrics
    }
    scope_spend: dict[str, float] = defaultdict(float)
    pair_spend: dict[tuple[str, str], float] = defaultdict(float)
    total = 0.0
    for allocation in allocations:
        ad_id = allocation.get("ad_variant_id")
        scope = allocation.get("scope")
        scope_id = scope.get("scope_id") if isinstance(scope, dict) else None
        amount = allocation.get("allocation_usd")
        if not isinstance(ad_id, str) or not isinstance(scope_id, str):
            errors.append("Allocation lacks ad_variant_id or scope.scope_id")
            continue
        if not isinstance(amount, (int, float)) or amount < 0:
            errors.append(f"Negative or invalid allocation for {ad_id}/{scope_id}")
            continue
        total += amount
        pair_spend[(ad_id, scope_id)] += amount
        scope_spend[scope_id] += amount
        scope_row = index.scopes.get(scope_id)
        ad = index.ads.get(ad_id)
        if scope_row is None or scope_row["case_id"] != request["case_id"] or scope_row["eligible"] != 1:
            errors.append(f"Funded scope {scope_id} is not eligible for this case")
        if ad is None or ad["ad_source"] != "campaign" or ad["campaign_id"] != request["campaign_id"]:
            errors.append(f"Funded ad {ad_id} is not a client campaign ad")
        metric = metrics_by_pair.get((ad_id, scope_id))
        if metric is None or metric.get("secondary", {}).get("meets_limit") is not True:
            errors.append(f"Funded ad {ad_id}/{scope_id} lacks a passing secondary check")
    if total > budget + 0.01:
        errors.append("Rollout allocations exceed budget")
    if abs((total + unallocated) - budget) > 0.01:
        errors.append("Unallocated budget does not reconcile to rollout allocations")
    for scope_id, spend in scope_spend.items():
        cap = index.scopes[scope_id]["max_spend_usd"]
        if cap is not None and spend > cap + 0.01:
            errors.append(f"Scope spend cap exceeded for {scope_id}")
    as_of = request["as_of"]
    for (ad_id, scope_id), spend in pair_spend.items():
        applicable = [
            limit
            for limit in index.ad_limits.get((scope_id, ad_id), [])
            if limit["effective_on"] <= as_of and limit["reported_on"] <= as_of
        ]
        applicable.sort(key=lambda limit: (limit["effective_on"], limit["reported_on"]), reverse=True)
        if applicable:
            limit = applicable[0]
            cap = limit["max_spend_usd"]
            if cap is not None and spend > cap + 0.01:
                errors.append(f"Ad spend limit exceeded for {ad_id}/{scope_id}")
            metric = metrics_by_pair.get((ad_id, scope_id), {})
            if limit["remaining_capacity"] is not None:
                outcomes = metric.get("qualifying_outcomes")
                historical_spend = metric.get("spend_usd")
                if outcomes and historical_spend and historical_spend / outcomes * limit["remaining_capacity"] + 0.01 < spend:
                    errors.append(f"Ad fulfillment capacity exceeded for {ad_id}/{scope_id}")
    return errors
