"""Metric reconstruction and comparison/test/creative reasoning checks."""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from typing import Any

from agent.metrics import cost_per_outcome, passes_limit, secondary_rate_percent, wilson_bound_percent
from agent.planner import (
    SMALL_SAMPLE_THRESHOLD,
    booking_price,
    estimate_test_cost,
    signed_contribution_per_outcome,
)

from .common import DBIndex, parse_array


def _latest(rows: list[dict[str, Any]], cutoff: str, key: tuple[str, ...]) -> dict[tuple[str, ...], dict[str, Any]]:
    selected: dict[tuple[str, ...], dict[str, Any]] = {}
    for row in sorted(rows, key=lambda item: item["reported_on"], reverse=True):
        if row["reported_on"] <= cutoff:
            selected.setdefault(tuple(row[field] for field in key), row)
    return selected


def _same_number(actual: Any, expected: float | int | None, tolerance: float = 0.03) -> bool:
    if expected is None:
        return actual is None
    return isinstance(actual, (int, float)) and abs(float(actual) - float(expected)) <= tolerance


def _recompute_metric(
    request: dict[str, str], metric: dict[str, Any], index: DBIndex
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    ad_id = metric.get("ad_variant_id")
    scope = metric.get("scope")
    scope_id = scope.get("scope_id") if isinstance(scope, dict) else None
    if not isinstance(ad_id, str) or not isinstance(scope_id, str):
        return {}, ["Metric entry is missing its ad or scope"]
    ad = index.ads.get(ad_id)
    if ad is None or ad["campaign_id"] != request["campaign_id"] or ad["ad_source"] != "campaign":
        return {}, [f"Metric entry references non-client or wrong-campaign ad {ad_id}"]
    deliveries = [
        delivery
        for delivery in index.deliveries.values()
        if delivery["scope_id"] == scope_id
        and delivery["ad_id"] == ad_id
        and delivery["delivery_date"] <= request["as_of"]
    ]
    spend = sum(item["spend_usd"] for item in deliveries)
    outcomes = 0
    primary_complete = bool(deliveries)
    primary_state = "confirmed" if deliveries else "unavailable"
    secondary_num = secondary_den = 0
    secondary_complete = bool(deliveries)
    secondary_state = "confirmed" if deliveries else "unavailable"
    secondary_windows: set[int] = set()
    for delivery in deliveries:
        outcome_rows = [
            row
            for row in index.outcomes.get(delivery["delivery_id"], [])
            if row["event"] == request["success_event"] and row["stage"] == "outcome"
        ]
        latest_outcome = _latest(outcome_rows, request["as_of"], ("event", "stage")).get(
            (request["success_event"], "outcome")
        )
        if latest_outcome is None:
            primary_complete = False
            if primary_state == "confirmed":
                primary_state = "unavailable"
        elif latest_outcome["count"] is None or (
            latest_outcome["settles_on"] and latest_outcome["settles_on"] > request["as_of"]
        ):
            primary_complete = False
            primary_state = "pending"
        else:
            outcomes += latest_outcome["count"]

        secondary_rows = [
            row
            for row in index.secondary.get(delivery["delivery_id"], [])
            if row["metric"] == request["secondary_metric"]
        ]
        latest_secondary = _latest(secondary_rows, request["as_of"], ("metric",)).get(
            (request["secondary_metric"],)
        )
        if latest_secondary is None:
            secondary_complete = False
            if secondary_state == "confirmed":
                secondary_state = "unavailable"
        elif latest_secondary["numerator"] is None or (
            latest_secondary["settles_on"] and latest_secondary["settles_on"] > request["as_of"]
        ):
            secondary_complete = False
            if secondary_state != "pending":
                secondary_state = "pending"
        elif date.fromisoformat(request["as_of"]) < (
            date.fromisoformat(delivery["delivery_date"]) + timedelta(days=latest_secondary["window_days"])
        ):
            secondary_complete = False
            if secondary_state not in {"pending"}:
                secondary_state = "partial_window"
        else:
            secondary_num += latest_secondary["numerator"]
            secondary_den += latest_secondary["denominator"]
            secondary_windows.add(latest_secondary["window_days"])

    primary_value = None
    if primary_complete:
        if request["objective"] == "cost_per_outcome":
            primary_value = cost_per_outcome(spend, outcomes)
        elif request["objective"] in {"max_confirmed_outcomes", "maximize_confirmed_outcomes"}:
            primary_value = outcomes
        elif request["objective"] == "net_value":
            applicable = [
                limit
                for limit in index.ad_limits.get((scope_id, ad_id), [])
                if limit["effective_on"] <= request["as_of"]
                and limit["reported_on"] <= request["as_of"]
            ]
            applicable.sort(
                key=lambda limit: (limit["effective_on"], limit["reported_on"]),
                reverse=True,
            )
            limit = applicable[0] if applicable else None
            contribution = signed_contribution_per_outcome(request, ad_id, limit)
            if contribution is not None:
                incentive = float(request.get("incentive_cost_usd") or 0)
                reservation = booking_price(request, limit, float(request["budget_usd"]))
                net_per_outcome = contribution - incentive
                if reservation is not None and spend > 0:
                    projected_outcomes = int(reservation * outcomes / spend)
                    primary_value = net_per_outcome * projected_outcomes - reservation
                    primary_state = "projected"
                elif reservation is not None:
                    primary_state = "unavailable"
                else:
                    primary_value = net_per_outcome * outcomes - spend
                    primary_state = "confirmed"
            else:
                primary_state = "unavailable"
        else:
            primary_value = cost_per_outcome(spend, outcomes)
    secondary_value = secondary_rate_percent(secondary_num, secondary_den) if secondary_complete else None
    direction = "upper" if request["secondary_operator"] in {"<", "<="} else "lower"
    bound = (
        wilson_bound_percent(secondary_num, secondary_den, direction)
        if secondary_complete and secondary_den < SMALL_SAMPLE_THRESHOLD
        else secondary_value
    )
    meets_limit = (
        passes_limit(bound, request["secondary_operator"], float(request["secondary_limit_pct"]))
        if secondary_complete
        else None
    )
    return {
        "spend": spend,
        "outcomes": outcomes if primary_complete else None,
        "primary_value": primary_value,
        "primary_status": primary_state,
        "secondary_value": secondary_value,
        "secondary_state": secondary_state,
        "secondary_numerator": secondary_num if secondary_complete else None,
        "secondary_denominator": secondary_den if secondary_complete else None,
        "secondary_bound": bound,
        "secondary_meets": meets_limit,
        "secondary_window": next(iter(secondary_windows)) if len(secondary_windows) == 1 else None,
    }, errors


def _check_proposed_test(
    request: dict[str, str], comparisons: list[dict[str, Any]], unallocated: float
) -> list[str]:
    errors: list[str] = []
    price_mentions_test = bool(
        re.search(r"(?:test|arm|fee)[^$]{0,80}\$\s*\d|\$\s*\d[^.\n]{0,80}(?:test|arm|fee)", request["question"], re.I)
    )
    for test in comparisons:
        if test.get("status") != "proposed":
            continue
        if not isinstance(test.get("arms"), list) or len(test["arms"]) < 2:
            errors.append("Proposed test must identify at least two arms")
        for field in ("varied", "held_fixed"):
            if not isinstance(test.get(field), list) or not test[field]:
                errors.append(f"Proposed test must state {field}")
        rule = str(test.get("decision_rule", "")).lower()
        if not rule or request["success_event"].lower() not in rule or request["secondary_metric"].lower() not in rule:
            errors.append("Proposed test decision rule must include the primary event and secondary metric")
        timing = test.get("timing")
        if not isinstance(timing, dict) or "delivery_days" not in timing or "reporting_days" not in timing:
            errors.append("Proposed test must state delivery and reporting timing against the decision deadline")
        if price_mentions_test:
            for field in ("estimated_cost_usd", "available_for_test_usd", "fits_budget", "shortfall_usd"):
                if field not in test:
                    errors.append(f"Priced proposed test is missing {field}")
            estimated = estimate_test_cost(request["question"])
            if estimated is not None and not _same_number(test.get("estimated_cost_usd"), estimated):
                errors.append(f"Proposed test cost must include both priced arms and fees (${estimated:.2f})")
            if isinstance(test.get("available_for_test_usd"), (int, float)) and abs(
                float(test["available_for_test_usd"]) - unallocated
            ) > 0.01:
                errors.append("Proposed test budget availability must equal rollout unallocated budget")
            if estimated is not None and isinstance(test.get("fits_budget"), bool):
                if test["fits_budget"] != (estimated <= unallocated):
                    errors.append("Proposed test budget-fit result is incorrect")
            if estimated is not None and not _same_number(
                test.get("shortfall_usd"), max(0.0, estimated - unallocated)
            ):
                errors.append("Proposed test shortfall is incorrect")
    return errors


def check_reasoning(
    request: dict[str, str], row: dict[str, str], index: DBIndex, *, llm_judge: bool = False
) -> list[str]:
    errors: list[str] = []
    try:
        metrics = parse_array(row, "decision_metrics_json")
        comparisons = parse_array(row, "comparisons_json")
        recommendations = parse_array(row, "creative_recommendations_json")
        refs = parse_array(row, "evidence_refs_json")
    except (ValueError, KeyError) as error:
        return [str(error)]
    for metric in metrics:
        expected, metric_errors = _recompute_metric(request, metric, index)
        errors.extend(metric_errors)
        if not expected:
            continue
        if not _same_number(metric.get("spend_usd"), expected["spend"]):
            errors.append(f"{metric.get('ad_variant_id')}/{metric.get('scope', {}).get('scope_id')} spend mismatch")
        if not _same_number(metric.get("qualifying_outcomes"), expected["outcomes"]):
            errors.append(f"{metric.get('ad_variant_id')} qualifying-outcome count mismatch")
        primary = metric.get("primary", {})
        if not _same_number(primary.get("value"), expected["primary_value"]):
            errors.append(f"{metric.get('ad_variant_id')} primary metric mismatch")
        if primary.get("status") != expected["primary_status"]:
            errors.append(f"{metric.get('ad_variant_id')} primary status mismatch")
        secondary = metric.get("secondary", {})
        if not _same_number(secondary.get("value"), expected["secondary_value"]):
            errors.append(f"{metric.get('ad_variant_id')} secondary rate mismatch")
        if not _same_number(secondary.get("numerator"), expected["secondary_numerator"]):
            errors.append(f"{metric.get('ad_variant_id')} secondary numerator mismatch")
        if not _same_number(secondary.get("denominator"), expected["secondary_denominator"]):
            errors.append(f"{metric.get('ad_variant_id')} secondary denominator mismatch")
        if not _same_number(secondary.get("uncertainty_bound_percent"), expected["secondary_bound"]):
            errors.append(f"{metric.get('ad_variant_id')} secondary uncertainty bound mismatch")
        if secondary.get("meets_limit") != expected["secondary_meets"]:
            errors.append(f"{metric.get('ad_variant_id')} secondary limit check mismatch")
        if secondary.get("status") != expected["secondary_state"]:
            errors.append(f"{metric.get('ad_variant_id')} secondary status mismatch")

    errors.extend(_check_proposed_test(request, comparisons, float(row["unallocated_budget_usd"])))
    analyzed = [item for item in comparisons if item.get("status") == "analyzed"]
    for recommendation in recommendations:
        element = str(recommendation.get("element", "")).lower()
        change = str(recommendation.get("proposed_change", "")).lower()
        claims_credit = bool(re.search(r"\b(outperformed|caused|improved|winner|best|drove|increased)\b", change))
        if claims_credit and element and element not in {"whole ad", "creative brief", "new creative"}:
            isolated = any(
                element in " ".join(item.get("varied", [])).lower()
                and "audience" in " ".join(item.get("held_fixed", [])).lower()
                and "placement" in " ".join(item.get("held_fixed", [])).lower()
                and "offer" in " ".join(item.get("held_fixed", [])).lower()
                for item in analyzed
            )
            if not isolated:
                errors.append(f"Element-level creative credit for {element} lacks an isolating A/B test")
    for recommendation in recommendations:
        reference = str(recommendation.get("reference", ""))
        seconds = re.search(r"(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?", reference)
        if seconds:
            fraction = (seconds.group(3) or "").ljust(3, "0")
            milliseconds = (
                (int(seconds.group(1)) * 60 + int(seconds.group(2))) * 1000
                + (int(fraction) if fraction else 0)
            )
            source_ids = {ref.get("source_id") for ref in refs}
            has_segment = any(
                source_id in index.video_segments
                and index.video_segments[source_id]["segment_start_ms"] <= milliseconds < index.video_segments[source_id]["segment_end_ms"]
                for source_id in source_ids
            )
            if not has_segment:
                errors.append("Video timestamp recommendation is not supported by a cited segment report")
    if llm_judge and recommendations:
        from agent.llm import complete_json

        evidence = {
            "recommendations": recommendations,
            "cited_evidence": [ref for ref in refs if ref.get("source_id") in index.ads or str(ref.get("source_id", "")).startswith("video-segment_")],
        }
        result = complete_json(
            "Judge whether each marketing creative claim is directly supported by the supplied cited evidence. "
            "Return JSON with supported (boolean) and issues (array of strings).",
            json.dumps(evidence, ensure_ascii=False),
            max_tokens=500,
        )
        if result.get("supported") is not True:
            errors.extend(f"LLM creative judge: {issue}" for issue in result.get("issues", ["claims unsupported"]))
    return errors
