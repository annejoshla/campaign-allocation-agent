"""Evidence ownership, cutoff, citation, and retrieval-trace checks."""

from __future__ import annotations

from typing import Any

from .common import DBIndex, parse_array


def _belongs_to_case(source_id: str, case_id: str, campaign_id: str, index: DBIndex) -> tuple[bool, str | None]:
    case_scopes = {scope_id for scope_id, row in index.scopes.items() if row["case_id"] == case_id}
    if source_id in index.scopes:
        return source_id in case_scopes, "scope"
    if source_id in index.deliveries:
        delivery = index.deliveries[source_id]
        return delivery["scope_id"] in case_scopes, "delivery"
    if source_id in index.ads:
        ad = index.ads[source_id]
        return ad["campaign_id"] == campaign_id, "ad"
    if source_id in index.outcome_by_id:
        report = index.outcome_by_id[source_id]
        delivery = index.deliveries.get(report["delivery_id"])
        return bool(delivery and delivery["scope_id"] in case_scopes), "outcome"
    if source_id in index.secondary_by_id:
        report = index.secondary_by_id[source_id]
        delivery = index.deliveries.get(report["delivery_id"])
        return bool(delivery and delivery["scope_id"] in case_scopes), "secondary"
    if source_id in index.video_segments:
        segment = index.video_segments[source_id]
        delivery = index.deliveries.get(segment["delivery_id"])
        return bool(delivery and delivery["scope_id"] in case_scopes), "video"
    if source_id in index.ad_limit_by_id:
        limit = index.ad_limit_by_id[source_id]
        return limit["scope_id"] in case_scopes, "limit"
    if source_id in index.ab_tests:
        rows = index.ab_tests[source_id]
        belongs = any(
            row["delivery_id"] in index.deliveries
            and index.deliveries[row["delivery_id"]]["scope_id"] in case_scopes
            for row in rows
        )
        return belongs, "ab_test"
    return False, None


def _published_on_or_before(source_id: str, kind: str, cutoff: str, index: DBIndex) -> bool:
    if kind == "delivery":
        return index.deliveries[source_id]["delivery_date"] <= cutoff
    if kind == "outcome":
        return index.outcome_by_id[source_id]["reported_on"] <= cutoff
    if kind == "secondary":
        return index.secondary_by_id[source_id]["reported_on"] <= cutoff
    if kind == "video":
        return index.video_segments[source_id]["reported_on"] <= cutoff
    if kind == "limit":
        limit = index.ad_limit_by_id[source_id]
        return limit["effective_on"] <= cutoff and limit["reported_on"] <= cutoff
    if kind == "ab_test":
        return all(row["reported_on"] <= cutoff for row in index.ab_tests[source_id])
    return True


def check_evidence(
    request: dict[str, str],
    row: dict[str, str],
    index: DBIndex,
    tool_calls: list[dict[str, Any]],
) -> list[str]:
    errors: list[str] = []
    try:
        refs = parse_array(row, "evidence_refs_json")
        recommendations = parse_array(row, "creative_recommendations_json")
        comparisons = parse_array(row, "comparisons_json")
    except (ValueError, KeyError) as error:
        return [str(error)]
    calls_by_name: dict[str, list[dict[str, Any]]] = {}
    for call in tool_calls:
        calls_by_name.setdefault(call["tool_name"], []).append(call)
    if not any(request["campaign_id"] in str(call.get("arguments", {})) for call in calls_by_name.get("get_brief", [])):
        errors.append("Campaign brief retrieval is missing from the tool-call log")
    if not any(request["case_id"] in str(call.get("arguments", {})) for call in calls_by_name.get("get_case_scopes", [])):
        errors.append("Case scope retrieval is missing from the tool-call log")

    for ref in refs:
        source_id = ref.get("source_id")
        if not isinstance(source_id, str):
            errors.append("Evidence reference has no string source_id")
            continue
        belongs, kind = _belongs_to_case(source_id, request["case_id"], request["campaign_id"], index)
        if kind is None:
            errors.append(f"Cited source {source_id} does not exist in the supplied databases")
        elif not belongs:
            errors.append(f"Cited source {source_id} does not belong to {request['case_id']}")
        elif not _published_on_or_before(source_id, kind, request["as_of"], index):
            errors.append(f"Cited source {source_id} is dated after as_of")

    if recommendations:
        inspected_ads = {
            str(call.get("arguments", {}).get("args", [""])[0])
            for call in calls_by_name.get("inspect_creative", [])
            if call.get("arguments", {}).get("args")
        }
        for recommendation in recommendations:
            ad_id = recommendation.get("ad_variant_id")
            if ad_id and ad_id not in inspected_ads:
                errors.append(f"Creative recommendation for {ad_id} lacks a logged creative inspection")
    for comparison in comparisons:
        if comparison.get("status") != "analyzed":
            continue
        comparison_id = comparison.get("comparison_id")
        delivery_ids = {
            arm_delivery
            for record in index.ab_tests.get(comparison_id, [])
            for arm_delivery in (record["delivery_id"],)
        }
        retrieved = any(
            call.get("arguments", {}).get("delivery_id") in delivery_ids
            for call in calls_by_name.get("get_ab_test", [])
        )
        if not retrieved:
            errors.append(f"Completed comparison {comparison_id} lacks matching A/B retrieval in the tool-call log")
    for ref in refs:
        source_id = ref.get("source_id")
        segment = index.video_segments.get(source_id)
        if segment is None:
            continue
        matching_call = False
        for call in calls_by_name.get("get_video_segments", []):
            arguments = call.get("arguments", {})
            positional = arguments.get("args", [])
            if (positional and positional[0] == segment["delivery_id"]) or arguments.get("delivery_id") == segment["delivery_id"]:
                matching_call = True
                break
        if not matching_call:
            errors.append(f"Video segment {source_id} is cited without retrieval of its delivery")
    return errors
