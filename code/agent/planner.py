"""Case evidence assembly, constrained allocation, and narrative planning."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from . import creative, llm
from .allocator import Candidate, allocate
from .db import fetch_one
from .metrics import (
    cost_per_outcome,
    net_value_per_outcome,
    passes_limit,
    secondary_rate_percent,
    two_proportion_test,
    wilson_bound_percent,
)
from .tools import (
    get_ab_test,
    get_ad_limits,
    get_brief,
    get_case_scopes,
    get_funnel,
    get_secondary,
    get_video_segments,
    query_delivery,
)

SMALL_SAMPLE_THRESHOLD = 20


def _decode(value: str) -> dict[str, Any]:
    result = json.loads(value)
    if not isinstance(result, dict):
        raise ValueError("Evidence tool returned an unexpected JSON shape")
    return result


def _ref(refs: dict[str, str], source_id: str | None, detail: str) -> None:
    if source_id:
        refs.setdefault(source_id, detail)


def _secondary_status(report: dict[str, Any] | None, delivery_date: str, as_of: str) -> str:
    if report is None:
        return "unavailable"
    if report["status"] == "pending":
        return "pending"
    end_date = date.fromisoformat(delivery_date) + timedelta(days=report["window_days"])
    if date.fromisoformat(as_of) < end_date:
        return "partial_window"
    return "confirmed"


def signed_contribution_per_outcome(
    request: dict[str, str], ad_id: str, limit: dict[str, Any] | None
) -> float | None:
    if limit:
        reason = str(limit.get("reason") or "")
        match = re.search(
            r"\bcontribution\s+is\s+\$\s*(\d+(?:\.\d{1,2})?)\s+per\s+qualifying\b",
            reason,
            re.I,
        )
        if match:
            return float(match.group(1))

    question = request["question"]
    effective = re.search(r"\beffective on (\d{4}-\d{2}-\d{2})\b", question, re.I)
    if not effective or effective.group(1) <= request["as_of"]:
        escaped_ad_id = re.escape(ad_id)
        patterns = (
            rf"\$\s*(\d+(?:\.\d{{1,2}})?)\s+per\s+[^.;\n]*?\bfor\s+{escaped_ad_id}\b",
            rf"\$\s*(\d+(?:\.\d{{1,2}})?)\s+for\s+{escaped_ad_id}\b",
        )
        for pattern in patterns:
            match = re.search(pattern, question, re.I)
            if match:
                return float(match.group(1))
    value = request.get("outcome_value_usd") or ""
    try:
        return float(value) if value else None
    except ValueError:
        return None


def booking_price(
    request: dict[str, str], limit: dict[str, Any] | None, budget_usd: float
) -> float | None:
    question = request["question"]
    reason = str(limit.get("reason") or "") if limit else ""
    reason_price = re.search(r"\bfull\s+\$\s*(\d+(?:\.\d{1,2})?)\s+booking\b", reason, re.I)
    question_price = re.search(
        r"\b(?:one more|last|next)\s+\$\s*(\d+(?:\.\d{1,2})?)\s+(?:block|booking|reservation)\b",
        question,
        re.I,
    )
    if reason_price:
        return float(reason_price.group(1))
    if question_price:
        return float(question_price.group(1))
    fixed_booking = bool(
        re.search(r"\b(reservation|booking|reserved|full[- ]budget alternative|at most one)\b", question, re.I)
    )
    if not fixed_booking:
        return None
    if limit and limit.get("max_spend_usd") is not None:
        return float(limit["max_spend_usd"])
    return budget_usd


def _test_arm_metrics(
    test_rows: list[dict[str, Any]], request: dict[str, str], refs: dict[str, str]
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in test_rows:
        grouped[row["arm_id"]].append(row)
    arms: list[dict[str, Any]] = []
    for arm_id, rows in sorted(grouped.items()):
        spend = outcomes = clicks = impressions = 0
        outcome_complete = secondary_complete = True
        secondary_num = secondary_den = 0
        secondary_window: int | None = None
        delivery_ids: list[str] = []
        for test_row in rows:
            delivery_id = test_row["delivery_id"]
            delivery_ids.append(delivery_id)
            delivery = fetch_one("delivery_report", "SELECT * FROM delivery_report WHERE delivery_id = ?", (delivery_id,))
            if delivery is None:
                raise LookupError(f"A/B test references missing delivery {delivery_id}")
            spend += delivery["spend_usd"]
            clicks += delivery["clicks"]
            impressions += delivery["impressions"]
            _ref(refs, delivery_id, f"Delivery in {test_row['comparison_id']} arm {arm_id}.")
            funnel = _decode(get_funnel(delivery_id, request["as_of"], request["success_event"]))["reports"]
            matching_outcome = next((r for r in funnel if r["stage"] == "outcome"), None)
            if matching_outcome is not None:
                _ref(refs, matching_outcome["report_id"], f"Qualifying outcome evidence for A/B arm {arm_id}.")
            if matching_outcome is None or matching_outcome["status"] != "confirmed":
                outcome_complete = False
            else:
                outcomes += matching_outcome["count"]
            secondary_reports = _decode(
                get_secondary(delivery_id, request["as_of"], request["secondary_metric"])
            )["reports"]
            secondary_report = secondary_reports[0] if secondary_reports else None
            if secondary_report is not None:
                _ref(refs, secondary_report["report_id"], f"Secondary metric evidence for A/B arm {arm_id}.")
            state = _secondary_status(secondary_report, delivery["delivery_date"], request["as_of"])
            if state != "confirmed" or secondary_report is None:
                secondary_complete = False
            else:
                secondary_num += secondary_report["numerator"]
                secondary_den += secondary_report["denominator"]
                secondary_window = secondary_report["window_days"]
        outcome_value = outcomes if outcome_complete else None
        secondary_value = secondary_rate_percent(secondary_num, secondary_den) if secondary_complete else None
        secondary_direction = "upper" if request["secondary_operator"] in {"<", "<="} else "lower"
        secondary_bound = (
            wilson_bound_percent(secondary_num, secondary_den, secondary_direction)
            if secondary_complete and secondary_den < SMALL_SAMPLE_THRESHOLD
            else secondary_value
        )
        secondary_passes = (
            passes_limit(
                secondary_bound,
                request["secondary_operator"],
                float(request["secondary_limit_pct"]),
            )
            if secondary_complete
            else None
        )
        arms.append(
            {
                "arm_id": arm_id,
                "delivery_ids": delivery_ids,
                "spend_usd": round(spend, 2),
                "qualifying_outcomes": outcome_value,
                "cost_per_outcome_usd": cost_per_outcome(spend, outcome_value),
                "outcome_status": "confirmed" if outcome_complete else "pending_or_unavailable",
                "secondary": {
                    "name": request["secondary_metric"],
                    "numerator": secondary_num if secondary_complete else None,
                    "denominator": secondary_den if secondary_complete else None,
                    "window_days": secondary_window,
                    "rate_percent": round(secondary_value, 4) if secondary_value is not None else None,
                    "status": "confirmed" if secondary_complete else "pending_or_unavailable",
                    "uncertainty_bound_percent": round(secondary_bound, 4) if secondary_bound is not None else None,
                    "operator": request["secondary_operator"],
                    "limit_percent": float(request["secondary_limit_pct"]),
                    "meets_limit": secondary_passes,
                },
                "clicks": clicks,
                "impressions": impressions,
            }
        )
    return arms


def _completed_comparisons(
    delivery_ids: list[str], request: dict[str, str], refs: dict[str, str]
) -> list[dict[str, Any]]:
    comparisons: dict[str, list[dict[str, Any]]] = {}
    seen_delivery_ids: set[str] = set()
    for delivery_id in delivery_ids:
        if delivery_id in seen_delivery_ids:
            continue
        seen_delivery_ids.add(delivery_id)
        records = _decode(get_ab_test(delivery_id=delivery_id, as_of=request["as_of"]))["comparisons"]
        for record in records:
            comparisons.setdefault(record["comparison_id"], []).append(record)
    result: list[dict[str, Any]] = []
    for comparison_id, rows in sorted(comparisons.items()):
        unique_rows = {row["delivery_id"]: row for row in rows}
        rows = list(unique_rows.values())
        refs.setdefault(comparison_id, "Completed comparison design and arm assignment.")
        arms = _test_arm_metrics(rows, request, refs)
        changed = list(dict.fromkeys(row["changed_element"] for row in rows))
        held_fixed = list(dict.fromkeys(row["held_fixed"] for row in rows))
        significance = None
        if (
            len(arms) == 2
            and all(arm["outcome_status"] == "confirmed" for arm in arms)
            and all(arm["clicks"] > 0 and arm["qualifying_outcomes"] <= arm["clicks"] for arm in arms)
        ):
            significance = two_proportion_test(
                arms[0]["qualifying_outcomes"],
                arms[0]["clicks"],
                arms[1]["qualifying_outcomes"],
                arms[1]["clicks"],
            )
        arm_summaries = []
        for arm in arms:
            secondary = arm["secondary"]
            primary_text = (
                f"{arm['qualifying_outcomes']} confirmed outcomes at ${arm['cost_per_outcome_usd']:.2f} each"
                if arm["cost_per_outcome_usd"] is not None
                else "qualifying outcome result pending or unavailable"
            )
            secondary_text = (
                f"{secondary['numerator']}/{secondary['denominator']} {secondary['name']} "
                f"({secondary['rate_percent']}%, conservative bound {secondary['uncertainty_bound_percent']}%, "
                f"limit pass={secondary['meets_limit']})"
                if secondary["rate_percent"] is not None
                else f"{secondary['name']} result pending or unavailable"
            )
            arm_summaries.append(f"{arm['arm_id']}: {primary_text}; {secondary_text}")
        finding = " ".join(arm_summaries)
        if len(arms) == 2 and arms[0]["secondary"]["meets_limit"] != arms[1]["secondary"]["meets_limit"]:
            passing = next((arm["arm_id"] for arm in arms if arm["secondary"]["meets_limit"] is True), None)
            failing = next((arm["arm_id"] for arm in arms if arm["secondary"]["meets_limit"] is False), None)
            finding += f" The secondary-limit result favors {passing}; {failing} does not pass, changing the eligible recommendation."
        else:
            finding += " The comparison does not establish a secondary-limit preference that changes today's recommendation."
        result.append(
            {
                "status": "analyzed",
                "comparison_id": comparison_id,
                "arms": arms,
                "varied": changed,
                "held_fixed": held_fixed,
                "finding": finding + " Do not infer element-level causality unless the changed element is isolated.",
                "reported_on": max(row["reported_on"] for row in rows),
                "two_proportion_test_outcome_per_click": significance,
            }
        )
    return result


def _case_candidates(
    request: dict[str, str], refs: dict[str, str]
) -> tuple[list[dict[str, Any]], list[Candidate], dict[str, float | None], dict[str, float], dict[tuple[str, str], bool], dict[str, str], list[str]]:
    scopes = _decode(get_case_scopes(request["case_id"]))["scopes"]
    eligible_scopes = [scope for scope in scopes if scope["eligible"] == 1]
    scope_ids = {scope["scope_id"] for scope in eligible_scopes}
    scope_caps = {scope["scope_id"]: scope["max_spend_usd"] for scope in eligible_scopes}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    deliveries: list[dict[str, Any]] = []
    for scope in eligible_scopes:
        _ref(refs, scope["scope_id"], f"Eligible client scope: {scope['country']} {scope.get('region') or ''}, {scope['channel']}.")
        result = _decode(
            query_delivery(
                scope["scope_id"],
                {"campaign_id": request["campaign_id"], "ad_source": "campaign"},
                request["as_of"],
            )
        )
        for delivery in result["deliveries"]:
            grouped[(delivery["ad_id"], scope["scope_id"])].append(delivery)
            deliveries.append(delivery)
    details: list[dict[str, Any]] = []
    candidates: list[Candidate] = []
    candidate_caps: dict[tuple[str, str], float] = {}
    secondary_pass: dict[tuple[str, str], bool] = {}
    ad_sources: dict[str, str] = {}
    evidence_ads: set[str] = set()

    for (ad_id, scope_id), records in sorted(grouped.items()):
        ad = records[0]["ad"]
        ad_sources[ad_id] = ad["ad_source"]
        evidence_ads.add(ad_id)
        spend = sum(record["spend_usd"] for record in records)
        confirmed_outcomes = 0
        outcome_complete = True
        outcome_status = "confirmed"
        outcome_source_ids: list[str] = []
        secondary_numerator = secondary_denominator = 0
        secondary_complete = True
        secondary_status = "confirmed"
        secondary_source_ids: list[str] = []
        windows: set[int] = set()
        limits = _decode(get_ad_limits(scope_id, ad_id, request["as_of"]))["limits"]
        limit = limits[0] if limits else None
        if limit:
            _ref(refs, limit["limit_id"], limit["reason"])
        for record in records:
            _ref(refs, record["delivery_id"], f"{ad_id} delivery in scope {scope_id}; spend ${record['spend_usd']:.2f}.")
            funnel = _decode(
                get_funnel(record["delivery_id"], request["as_of"], request["success_event"])
            )["reports"]
            outcome = next((item for item in funnel if item["stage"] == "outcome"), None)
            if outcome is not None:
                _ref(refs, outcome["report_id"], f"{ad_id} qualifying outcome evidence in {scope_id}.")
            if outcome is None or outcome["status"] != "confirmed":
                outcome_complete = False
                if outcome is None:
                    if outcome_status == "confirmed":
                        outcome_status = "unavailable"
                else:
                    outcome_status = "pending"
            else:
                confirmed_outcomes += outcome["count"]
                outcome_source_ids.append(outcome["report_id"])
            secondary_records = _decode(
                get_secondary(record["delivery_id"], request["as_of"], request["secondary_metric"])
            )["reports"]
            secondary = secondary_records[0] if secondary_records else None
            if secondary is not None:
                _ref(refs, secondary["report_id"], f"{ad_id} {request['secondary_metric']} evidence in {scope_id}.")
            state = _secondary_status(secondary, record["delivery_date"], request["as_of"])
            if secondary is None or state != "confirmed":
                secondary_complete = False
                if state == "pending" or (state == "partial_window" and secondary_status != "pending"):
                    secondary_status = state
                elif state == "unavailable" and secondary_status == "confirmed":
                    secondary_status = "unavailable"
            else:
                secondary_numerator += secondary["numerator"]
                secondary_denominator += secondary["denominator"]
                windows.add(secondary["window_days"])
                secondary_source_ids.append(secondary["report_id"])

        primary_value: float | int | None
        primary_status = outcome_status
        economics: dict[str, Any] | None = None
        if request["objective"] == "cost_per_outcome":
            primary_value = cost_per_outcome(spend, confirmed_outcomes) if outcome_complete else None
            primary_unit = "USD"
        elif request["objective"] in {"max_confirmed_outcomes", "maximize_confirmed_outcomes"}:
            primary_value = confirmed_outcomes if outcome_complete else None
            primary_unit = "count"
        elif request["objective"] == "net_value":
            contribution = signed_contribution_per_outcome(request, ad_id, limit)
            incentive = float(request.get("incentive_cost_usd") or 0)
            reservation_price = booking_price(request, limit, float(request["budget_usd"]))
            primary_unit = "USD"
            primary_value = None
            if outcome_complete and contribution is not None:
                net_per_outcome = contribution - incentive
                if reservation_price is not None and spend > 0:
                    projected_outcomes = math.floor(reservation_price * confirmed_outcomes / spend)
                    primary_value = net_per_outcome * projected_outcomes - reservation_price
                    primary_status = "projected"
                elif reservation_price is not None:
                    projected_outcomes = None
                    primary_status = "unavailable"
                else:
                    projected_outcomes = None
                    primary_value = net_per_outcome * confirmed_outcomes - spend
                    primary_status = "confirmed"
                economics = {
                    "contribution_per_outcome_usd": round(contribution, 4),
                    "incentive_per_outcome_usd": round(incentive, 4),
                    "net_per_outcome_usd": round(net_per_outcome, 4),
                    "booking_price_usd": reservation_price,
                    "projected_outcomes": projected_outcomes,
                }
            else:
                primary_status = "unavailable" if outcome_complete else outcome_status
        else:
            primary_value = cost_per_outcome(spend, confirmed_outcomes) if outcome_complete else None
            primary_unit = "USD"
        raw_secondary = (
            secondary_rate_percent(secondary_numerator, secondary_denominator) if secondary_complete else None
        )
        direction = "upper" if request["secondary_operator"] in {"<", "<="} else "lower"
        conservative_bound = (
            wilson_bound_percent(secondary_numerator, secondary_denominator, direction)
            if secondary_complete and secondary_denominator < SMALL_SAMPLE_THRESHOLD
            else raw_secondary
        )
        passed = (
            passes_limit(conservative_bound, request["secondary_operator"], float(request["secondary_limit_pct"]))
            if secondary_complete
            else None
        )
        secondary_pass[(ad_id, scope_id)] = passed is True
        if raw_secondary is not None:
            raw_secondary = round(raw_secondary, 4)
        if conservative_bound is not None:
            conservative_bound = round(conservative_bound, 4)
        if primary_value is not None:
            primary_value = round(primary_value, 4) if isinstance(primary_value, float) else primary_value
        metric: dict[str, Any] = {
            "ad_variant_id": ad_id,
            "scope": {"scope_id": scope_id},
            "spend_usd": round(spend, 2),
            "qualifying_outcomes": confirmed_outcomes if outcome_complete else None,
            "primary": {
                "name": request["objective"],
                "value": primary_value,
                "unit": primary_unit,
                "status": primary_status,
            },
            "secondary": {
                "name": request["secondary_metric"],
                "value": raw_secondary,
                "unit": "percent",
                "status": secondary_status,
                "operator": request["secondary_operator"],
                "limit": float(request["secondary_limit_pct"]),
                "meets_limit": passed,
                "numerator": secondary_numerator if secondary_complete else None,
                "denominator": secondary_denominator if secondary_complete else None,
                "window_days": next(iter(windows)) if len(windows) == 1 else None,
                "uncertainty_bound_percent": conservative_bound,
            },
            "evidence_source_ids": sorted(set(outcome_source_ids + secondary_source_ids)),
        }
        if economics is not None:
            metric["net_value_per_outcome_usd"] = economics["net_per_outcome_usd"]
            if economics["booking_price_usd"] is not None:
                metric["economics"] = economics
        elif request.get("outcome_value_usd") and request.get("incentive_cost_usd"):
            metric["net_value_per_outcome_usd"] = net_value_per_outcome(
                float(request["outcome_value_usd"]), float(request["incentive_cost_usd"])
            )
        details.append(metric)

        if not outcome_complete or passed is not True:
            efficiency = 0.0
        elif request["objective"] == "net_value":
            if primary_value is None or primary_value <= 0:
                efficiency = 0.0
            elif economics and economics["booking_price_usd"] is not None:
                efficiency = primary_value / economics["booking_price_usd"]
            else:
                efficiency = primary_value / spend if spend > 0 else 0.0
        elif request["objective"] in {"max_confirmed_outcomes", "maximize_confirmed_outcomes"}:
            efficiency = float(confirmed_outcomes)
        else:
            efficiency = confirmed_outcomes / spend if spend > 0 else 0.0
        max_spend = float(request["budget_usd"])
        if limit is not None:
            if limit["max_spend_usd"] is not None:
                max_spend = min(max_spend, float(limit["max_spend_usd"]))
            if limit["remaining_capacity"] is not None:
                unit_cost = cost_per_outcome(spend, confirmed_outcomes) if outcome_complete else None
                capacity_spend = unit_cost * limit["remaining_capacity"] if unit_cost is not None else 0.0
                max_spend = min(max_spend, capacity_spend)
        if economics and economics["booking_price_usd"] is not None:
            reservation_price = float(economics["booking_price_usd"])
            scope_cap = scope_caps.get(scope_id)
            if (
                max_spend + 0.01 < reservation_price
                or float(request["budget_usd"]) + 0.01 < reservation_price
                or (scope_cap is not None and float(scope_cap) + 0.01 < reservation_price)
            ):
                max_spend = 0.0
                efficiency = 0.0
            else:
                max_spend = reservation_price
        candidate_caps[(ad_id, scope_id)] = max(0.0, max_spend)
        candidates.append(
            Candidate(
                ad_id=ad_id,
                scope_id=scope_id,
                efficiency=efficiency,
                max_spend_usd=max(0.0, max_spend),
                secondary_pass=passed is True,
                source=ad["ad_source"],
            )
        )
    if request["objective"] == "net_value":
        fixed_booking_metrics = [
            item
            for item in details
            if item.get("economics", {}).get("booking_price_usd") is not None
            and item["primary"]["value"] is not None
            and item["primary"]["value"] > 0
            and item["secondary"]["meets_limit"] is True
            and candidate_caps.get((item["ad_variant_id"], item["scope"]["scope_id"]), 0) > 0
        ]
        if fixed_booking_metrics:
            best = max(
                fixed_booking_metrics,
                key=lambda item: (
                    float(item["primary"]["value"]),
                    item["ad_variant_id"],
                    item["scope"]["scope_id"],
                ),
            )
            best_key = (best["ad_variant_id"], best["scope"]["scope_id"])
            candidates = [
                Candidate(
                    ad_id=candidate.ad_id,
                    scope_id=candidate.scope_id,
                    efficiency=candidate.efficiency if (candidate.ad_id, candidate.scope_id) == best_key else 0.0,
                    max_spend_usd=candidate.max_spend_usd,
                    secondary_pass=candidate.secondary_pass,
                    source=candidate.source,
                )
                for candidate in candidates
            ]
    return details, candidates, scope_caps, candidate_caps, secondary_pass, ad_sources, sorted(evidence_ads)


def _wants_creative(question: str) -> bool:
    return bool(re.search(r"\b(creative|video|image|copy|headline|opening|shot|test|compare|visual|scene|cta)\b", question, re.I))


def _timestamp_ms(value: int) -> str:
    minutes, remainder = divmod(value, 60000)
    seconds, milliseconds = divmod(remainder, 1000)
    fraction = f".{milliseconds:03d}" if milliseconds else ""
    return f"{minutes:02d}:{seconds:02d}{fraction}"


def _top_metric(metrics: list[dict[str, Any]], request: dict[str, str]) -> dict[str, Any] | None:
    supported = [
        item
        for item in metrics
        if item["primary"]["status"] in {"confirmed", "projected"} and item["primary"]["value"] is not None
    ]
    if not supported:
        return None
    passing = [item for item in supported if item["secondary"]["meets_limit"] is True]
    ranked = passing or supported
    if request["objective"] in {"max_confirmed_outcomes", "maximize_confirmed_outcomes"}:
        return min(
            ranked,
            key=lambda item: (
                -int(item["qualifying_outcomes"] or 0),
                item["ad_variant_id"],
                item["scope"]["scope_id"],
            ),
        )
    if request["objective"] == "net_value":
        return max(
            ranked,
            key=lambda item: (
                float(item["primary"]["value"]),
                item["ad_variant_id"],
                item["scope"]["scope_id"],
            ),
        )
    return min(
        ranked,
        key=lambda item: (
            float("inf") if item["primary"]["value"] is None else float(item["primary"]["value"]),
            -int(item["qualifying_outcomes"] or 0),
            item["ad_variant_id"],
            item["scope"]["scope_id"],
        ),
    )


def _parse_video_window(question: str) -> tuple[int, int] | None:
    timecodes = re.search(
        r"(\d{1,2}):(\d{2})\s*(?:-|to|–|—)\s*(\d{1,2}):(\d{2})",
        question,
    )
    if timecodes:
        start = (int(timecodes.group(1)) * 60 + int(timecodes.group(2))) * 1000
        end = (int(timecodes.group(3)) * 60 + int(timecodes.group(4))) * 1000
        return (start, end) if end > start else None
    seconds = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:-|to|–|—)\s*(\d+(?:\.\d+)?)\s*(?:seconds|second|s)\b",
        question,
        re.I,
    )
    if seconds:
        start = int(float(seconds.group(1)) * 1000)
        end = int(float(seconds.group(2)) * 1000)
        return (start, end) if end > start else None
    return None


def _stub_narrative(
    request: dict[str, str],
    allocations: list[dict[str, Any]],
    metrics: list[dict[str, Any]],
    creatives: list[dict[str, Any]],
    video_segments: list[dict[str, Any]],
    video_window: tuple[int, int] | None,
    completed: list[dict[str, Any]],
    unallocated_budget: float,
) -> dict[str, Any]:
    allocated = {
        (item["ad_variant_id"], item["scope"]["scope_id"]): item["allocation_usd"]
        for item in allocations
    }
    summaries = []
    for metric in metrics:
        key = (metric["ad_variant_id"], metric["scope"]["scope_id"])
        primary = metric["primary"]
        secondary = metric["secondary"]
        primary_value = (
            f"${primary['value']:.2f} per outcome"
            if primary["name"] == "cost_per_outcome" and primary["value"] is not None
            else f"${primary['value']:.2f} net contribution ({primary['status']})"
            if primary["name"] == "net_value" and primary["value"] is not None
            else f"{primary['value']} confirmed outcomes"
            if primary["value"] is not None
            else f"primary result {primary['status']}"
        )
        secondary_value = (
            f"{secondary['value']:.2f}% raw, conservative bound "
            f"{secondary['uncertainty_bound_percent']:.2f}%"
            if secondary["value"] is not None and secondary["uncertainty_bound_percent"] is not None
            else f"secondary result {secondary['status']}"
        )
        if key in allocated:
            summaries.append(
                f"Fund {key[0]} in {key[1]} for ${allocated[key]:.2f}: {primary_value}; "
                f"{secondary['name']} {secondary_value} against {secondary['operator']} {secondary['limit']}%."
            )
        elif secondary["meets_limit"] is not True:
            summaries.append(
                f"Do not fund {key[0]} in {key[1]}: {secondary['name']} {secondary_value} "
                f"does not establish the {secondary['operator']} {secondary['limit']}% limit."
            )
    rationale_parts = summaries[:3]
    if completed:
        rationale_parts.append(f"Completed comparison: {completed[0]['finding']}")
    spent = sum(allocated.values())
    rationale_parts.append(
        f"Rollout spend is ${spent:.2f} of the ${float(request['budget_usd']):.2f} budget; "
        f"${unallocated_budget:.2f} remains unallocated and test costs are excluded."
    )
    rationale = " ".join(rationale_parts)
    recommendations: list[dict[str, Any]] = []
    proposed: list[dict[str, Any]] = []
    top_metric = _top_metric(metrics, request)
    preferred_ad_id = top_metric["ad_variant_id"] if top_metric else None
    creative_by_id = {item["ad_id"]: item for item in creatives}
    source = creative_by_id.get(preferred_ad_id) if preferred_ad_id else None
    if source is None:
        source = next((item for item in creatives if item.get("ad_copy") or item.get("cta")), None)
    asks_for_followup = bool(re.search(r"\b(test|compare|comparison|experiment)\b|a/b", request["question"], re.I))
    if not completed or asks_for_followup:
        test_cost = estimate_test_cost(request["question"])
        deadline = request.get("decision_deadline") or ""
        days_available = None
        if deadline:
            try:
                days_available = (date.fromisoformat(deadline) - date.fromisoformat(request["as_of"])).days
            except ValueError:
                days_available = None
        reporting_days = max(
            (item["secondary"]["window_days"] for item in metrics if item["secondary"]["window_days"] is not None),
            default=None,
        )
        current_arm = f"current creative {preferred_ad_id}" if preferred_ad_id else "current eligible creative"
        proposed.append(
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": [current_arm, "single-element variation"],
                "varied": ["one creative element"],
                "held_fixed": ["audience", "placement", "offer", "budget", "measurement window"],
                "decision_rule": (
                    f"Change the plan only if confirmed {request['success_event']} results improve the "
                    f"{request['objective']} and {request['secondary_metric']} meets "
                    f"{request['secondary_operator']} {request['secondary_limit_pct']}% after both arms settle."
                ),
                "estimated_cost_usd": test_cost,
                "available_for_test_usd": round(unallocated_budget, 2),
                "fits_budget": test_cost <= unallocated_budget if test_cost is not None else None,
                "shortfall_usd": max(0.0, round(test_cost - unallocated_budget, 2)) if test_cost is not None else None,
                "timing": {
                    "delivery_days": None,
                    "reporting_days": reporting_days,
                    "decision_deadline": request["decision_deadline"],
                    "days_available_after_as_of": days_available,
                    "fits_deadline": None,
                    "note": "Delivery duration is not supplied; reporting_days uses the observed secondary review window, so deadline feasibility is unknown without a delivery estimate.",
                },
            }
        )
    if video_segments and re.search(r"\b(opening|timestamp|video|shot)\b", request["question"], re.I):
        segment = max(
            video_segments,
            key=lambda item: (
                item.get("cta_clicks") if item.get("cta_clicks") is not None else -1,
                item.get("playbacks_at_end", 0),
            ),
        )
        start = segment["segment_start_ms"]
        end = segment["segment_end_ms"]
        reference = f"segment {_timestamp_ms(start)}–{_timestamp_ms(end)}"
        if video_window:
            reference += (
                f"; requested window {_timestamp_ms(video_window[0])}–{_timestamp_ms(video_window[1])}"
            )
        recommendations.append(
            {
                "ad_variant_id": segment["ad_id"],
                "element": "video segment",
                "proposed_change": (
                    f"Test the {_timestamp_ms(start)}–{_timestamp_ms(end)} segment as the opening; it recorded "
                    f"{segment.get('cta_clicks', 0)} CTA clicks and {segment.get('playbacks_at_end', 0)} end playbacks. "
                    "The segment table does not describe the scene, so verify the footage before production."
                ),
                "reference": reference,
                "source_id": segment["segment_report_id"],
            }
        )
    new_creative = bool(
        re.search(r"\b(new creative|new ad|fresh concept|create a creative|make a creative)\b", request["question"], re.I)
    )
    if source and _wants_creative(request["question"]):
        copy = source.get("ad_copy") or ""
        cta = source.get("cta") or ""
        copy_quote = f"“{copy}”" if copy else "No ad copy is recorded for the selected ad."
        cta_quote = f"“{cta}”" if cta else "No CTA is recorded for the selected ad."
        if new_creative:
            proposed_change = (
                "Scene: depict the product or offer explicitly named in the source copy in a qualifying-use context; "
                "do not add unverified features. "
                f"Headline/copy: adapt the observed line {copy_quote} CTA: use the recorded action {cta_quote}."
            )
            element = "new creative brief"
            recommendation_ad_id = None
        else:
            proposed_change = (
                "Use the catalog copy and recorded CTA as the control for any follow-up comparison. "
                "The catalog has no separate visual-tag field, so no image scene is inferred."
            )
            element = "copy and CTA baseline"
            recommendation_ad_id = source["ad_id"]
        recommendations.append(
            {
                "ad_variant_id": recommendation_ad_id,
                "element": "new creative" if new_creative else element,
                "proposed_change": proposed_change,
                "reference": f"Exact catalog copy: {copy_quote} CTA: {cta_quote}",
                "source_id": source["source_id"],
            }
        )
    if creatives and not allocations:
        rationale += " No placement met the evidence and secondary-limit requirements for rollout."
    return {
        "creative_recommendations_json": recommendations,
        "comparisons_json": proposed,
        "rationale": rationale,
    }


def estimate_test_cost(question: str) -> float | None:
    per_arm_matches = list(
        re.finditer(
            r"\$\s*(\d+(?:\.\d{1,2})?)(?:\s+of\s+[\w ]+?)?\s+(?:for\s+)?(?:each|per)[ -]?arm"
            r"|\$\s*(\d+(?:\.\d{1,2})?)-per-arm",
            question,
            re.I,
        )
    )
    per_arm = [float(next(group for group in match.groups() if group is not None)) for match in per_arm_matches]
    unique_per_arm = list(dict.fromkeys(per_arm))
    if unique_per_arm:
        total = 2 * sum(unique_per_arm)
    else:
        total = 0.0
    fee_matches = list(
        re.finditer(r"\$\s*(\d+(?:\.\d{1,2})?)", question)
    )
    fee_values = []
    for match in fee_matches:
        context = question[max(0, match.start() - 35) : min(len(question), match.end() + 35)]
        if re.search(r"\b(one[- ]time|setup fee|fee)\b", context, re.I):
            amount = float(match.group(1))
            if not any(abs(amount - value) < 0.001 for value in per_arm):
                fee_values.append(amount)
    total += sum(dict.fromkeys(fee_values))
    if unique_per_arm or fee_values:
        return total
    explicit_total = re.search(
        r"(?:test|experiment|both arms)[^$\n]{0,45}\$\s*(\d+(?:\.\d{1,2})?)\s*(?:total|in total)",
        question,
        re.I,
    )
    return float(explicit_total.group(1)) if explicit_total else None


def plan_case(request: dict[str, str], *, stub: bool = False) -> dict[str, Any]:
    """Build one output-contract row from as-of evidence and deterministic constraints."""
    refs: dict[str, str] = {}
    brief = _decode(get_brief(request["campaign_id"]))
    scopes = _decode(get_case_scopes(request["case_id"]))["scopes"]
    metrics, candidates, scope_caps, candidate_caps, secondary_pass, ad_sources, _ads = _case_candidates(request, refs)
    budget = float(request["budget_usd"])
    allocations, unallocated = allocate(candidates, budget, scope_caps)

    delivery_ids: list[str] = []
    delivery_records: dict[str, dict[str, Any]] = {}
    for metric in metrics:
        pair_deliveries = _decode(
            query_delivery(
                metric["scope"]["scope_id"],
                {"campaign_id": request["campaign_id"], "ad_id": metric["ad_variant_id"], "ad_source": "campaign"},
                request["as_of"],
            )
        )["deliveries"]
        for delivery in pair_deliveries:
            delivery_ids.append(delivery["delivery_id"])
            delivery_records[delivery["delivery_id"]] = delivery
    completed = _completed_comparisons(delivery_ids, request, refs)

    creative_evidence: list[dict[str, Any]] = []
    video_evidence: list[dict[str, Any]] = []
    video_window: tuple[int, int] | None = None
    if _wants_creative(request["question"]):
        creative_ids = sorted({item["ad_variant_id"] for item in metrics})
        creative_evidence = [creative.inspect_ad(ad_id, use_vlm=not stub) for ad_id in creative_ids]
        creative_by_id = {item["ad_id"]: item for item in creative_evidence}
        for item in creative_evidence:
            _ref(refs, item["source_id"], f"Campaign ad copy, CTA, and creative asset for {item['ad_id']}.")
        video_window = _parse_video_window(request["question"])
        start_ms, end_ms = video_window if video_window else (None, None)
        for delivery_id, delivery in delivery_records.items():
            creative_item = creative_by_id[delivery["ad_id"]]
            if Path(creative_item["media_path"]).suffix.lower() not in {".mp4", ".mov"}:
                continue
            segment_data = _decode(
                get_video_segments(delivery_id, start_ms, end_ms, request["as_of"])
            )
            for segment in segment_data["segments"]:
                video_evidence.append(
                    {
                        **segment,
                        "ad_id": delivery["ad_id"],
                        "requested_window_ms": list(video_window) if video_window else None,
                    }
                )
                _ref(
                    refs,
                    segment["segment_report_id"],
                    f"Video segment {segment['segment_start_ms']}–{segment['segment_end_ms']} ms for {delivery_id}.",
                )

    prompt_context = {
        "request": request,
        "campaign_brief": {"path": brief["path"], "text": brief["text"]},
        "eligible_scopes": [
            {"scope_id": s["scope_id"], "audience": s["audience"], "language": s["language"], "channel": s["channel"]}
            for s in scopes
            if s["eligible"] == 1
        ],
        "candidate_metrics": metrics,
        "rollout_allocations": allocations,
        "unallocated_budget_usd": unallocated,
        "completed_comparisons": completed,
        "creative_evidence": creative_evidence,
        "video_segments": video_evidence,
        "requested_video_window_ms": list(video_window) if video_window else None,
    }
    if stub:
        narrative = _stub_narrative(
            request,
            allocations,
            metrics,
            creative_evidence,
            video_evidence,
            video_window,
            completed,
            unallocated,
        )
    else:
        narrative = llm.complete_json(
            "You write concise campaign recommendations grounded only in supplied evidence. "
            "Return JSON with creative_recommendations_json (array), comparisons_json (array of proposed tests only), "
            "and rationale (string). Never invent source IDs, rates, timestamps, or causal creative effects. "
            "Do not repeat completed comparisons; do not claim a pending result is known. "
            "Only credit an individual creative element if audience, placement, and offer were held fixed. "
            "Compare copy language with the audience language setting rather than inferring language fit from country. "
            "For a new-creative request, give an actionable brief with scene, headline/copy, CTA, and evidence. "
            "For video-window requests, include the requested window bounds and cite timestamps from the original media. "
            "When proposing a test, name arms, varied element, held-fixed factors, primary/secondary decision rule, "
            "both-arm cost plus fees, available post-rollout budget, any shortfall, and delivery/reporting timing "
            "against the deadline when specified. Cite exact copy or media details from creative evidence.",
            json.dumps(prompt_context, ensure_ascii=False, separators=(",", ":")),
            max_tokens=1100,
        )
    proposed = narrative.get("comparisons_json", [])
    if not isinstance(proposed, list):
        proposed = []
    comparisons = completed + proposed
    row = {
        "case_id": request["case_id"],
        "allocations_json": json.dumps(allocations, ensure_ascii=False, separators=(",", ":")),
        "unallocated_budget_usd": f"{unallocated:.2f}",
        "decision_metrics_json": json.dumps(metrics, ensure_ascii=False, separators=(",", ":")),
        "creative_recommendations_json": json.dumps(
            narrative.get("creative_recommendations_json", []), ensure_ascii=False, separators=(",", ":")
        ),
        "comparisons_json": json.dumps(comparisons, ensure_ascii=False, separators=(",", ":")),
        "evidence_refs_json": json.dumps(
            [{"source_id": source_id, "detail": detail} for source_id, detail in sorted(refs.items())],
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        "rationale": str(narrative.get("rationale", "")),
    }
    row["_validation"] = {
        "eligible_scope_ids": {scope["scope_id"] for scope in scopes if scope["eligible"] == 1},
        "candidate_caps": candidate_caps,
        "scope_caps": scope_caps,
        "secondary_pass": secondary_pass,
        "ad_sources": ad_sources,
    }
    return row


def repair_plan(request: dict[str, str], row: dict[str, Any], errors: list[str]) -> dict[str, Any]:
    repaired = llm.complete_json(
        "Repair the supplied campaign plan to satisfy the output schema and listed validation errors. "
        "Return a JSON object with exactly these output columns: case_id, allocations_json, "
        "unallocated_budget_usd, decision_metrics_json, creative_recommendations_json, comparisons_json, "
        "evidence_refs_json, rationale. Keep all evidence cutoff, campaign eligibility, budget, and secondary "
        "constraints. Do not invent IDs or facts.",
        json.dumps({"request": request, "plan": row, "validation_errors": errors}, ensure_ascii=False),
        max_tokens=1600,
    )
    expected = set(
        (
            "case_id",
            "allocations_json",
            "unallocated_budget_usd",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
            "rationale",
        )
    )
    if set(repaired) != expected:
        raise ValueError("LLM repair did not return exactly the required output fields.")
    repaired["case_id"] = request["case_id"]
    for column in (
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ):
        if not isinstance(repaired[column], str):
            repaired[column] = json.dumps(repaired[column], separators=(",", ":"), ensure_ascii=False)
    return repaired
