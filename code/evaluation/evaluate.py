"""Evaluate one agent run and write per-case evidence, reasoning, and decision verdicts."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from agent.llm import set_run_id as set_llm_run_id

from .checks_decision import check_decision
from .checks_evidence import check_evidence
from .checks_reasoning import check_reasoning
from .common import ROOT, DBIndex, load_csv, load_index, load_tool_calls


def _read_plans(path: Path) -> tuple[list[str] | None, list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return reader.fieldnames, list(reader)


def _find_manifest(output_path: Path, request_count: int) -> dict[str, Any]:
    directory = Path(__file__).resolve().parents[1] / "logs" / "runs"
    manifests = [json.loads(path.read_text(encoding="utf-8")) for path in directory.glob("*.json")]
    matches = [
        item
        for item in manifests
        if Path(item["output_path"]) == output_path.resolve() and item["request_count"] == request_count
    ]
    if not matches:
        raise FileNotFoundError("No matching run manifest; run the agent first or provide --run-id.")
    return max(matches, key=lambda item: Path(directory / f"{item['run_id']}.json").stat().st_mtime)


def _funding(row: dict[str, str]) -> tuple[set[str], dict[tuple[str, str], float]]:
    allocations = json.loads(row["allocations_json"])
    ads = {item["ad_variant_id"] for item in allocations}
    amounts: dict[tuple[str, str], float] = {}
    for item in allocations:
        key = (item["ad_variant_id"], item["scope"]["scope_id"])
        amounts[key] = amounts.get(key, 0.0) + float(item["allocation_usd"])
    return ads, amounts


def _sample_calibration(output_rows: list[dict[str, str]]) -> tuple[float, float, int, dict[str, tuple[float, float]]]:
    sample_path = ROOT / "dataset" / "sample_output.csv"
    expected_rows = load_csv(sample_path)
    generated = {row["case_id"]: row for row in output_rows}
    overlaps: list[float] = []
    distances: list[float] = []
    scores: dict[str, tuple[float, float]] = {}
    for expected in expected_rows:
        actual = generated.get(expected["case_id"])
        if actual is None:
            continue
        expected_ads, expected_amounts = _funding(expected)
        actual_ads, actual_amounts = _funding(actual)
        union = expected_ads | actual_ads
        overlap = len(expected_ads & actual_ads) / len(union) if union else 1.0
        distance = (
            sum(abs(actual_amounts.get(key, 0.0) - expected_amounts.get(key, 0.0)) for key in expected_amounts.keys() | actual_amounts.keys())
        )
        overlaps.append(overlap)
        distances.append(distance)
        scores[expected["case_id"]] = (overlap, distance)
    return (
        sum(overlaps) / len(overlaps) if overlaps else 0.0,
        sum(distances) / len(distances) if distances else 0.0,
        len(overlaps),
        scores,
    )


def evaluate(
    output_path: Path,
    request_path: Path,
    report_path: Path,
    run_id: str | None = None,
    llm_judge: bool = False,
    calibration_output: Path | None = None,
) -> tuple[int, int]:
    requests = load_csv(request_path)
    output_columns, output_rows = _read_plans(output_path)
    plans: dict[str, dict[str, str]] = {}
    duplicate_ids: set[str] = set()
    for row in output_rows:
        if row["case_id"] in plans:
            duplicate_ids.add(row["case_id"])
        plans[row["case_id"]] = row
    if run_id is None:
        run_id = _find_manifest(output_path, len(requests))["run_id"]
    set_llm_run_id(f"evaluator-{run_id}")
    tool_calls = load_tool_calls(Path(__file__).resolve().parents[1] / "logs" / "tool_calls.jsonl", run_id)
    index = load_index()
    verdicts: list[dict[str, Any]] = []
    for request in requests:
        case_id = request["case_id"]
        row = plans.get(case_id)
        if row is None:
            verdicts.append(
                {
                    "case_id": case_id,
                    "verdict": "FAIL",
                    "reason": "No output row for this request",
                    "evidence": False,
                    "reasoning": False,
                    "decision": False,
                    "errors": ["Missing output row"],
                    "unallocated_pct": 100.0,
                }
            )
            continue
        evidence_errors = check_evidence(request, row, index, tool_calls)
        reasoning_errors = check_reasoning(request, row, index, llm_judge=llm_judge)
        decision_errors = check_decision(request, row, index)
        if duplicate_ids and case_id in duplicate_ids:
            decision_errors.append("Duplicate output row for case ID")
        if not output_columns or output_columns != [
            "case_id",
            "allocations_json",
            "unallocated_budget_usd",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
            "rationale",
        ]:
            decision_errors.append("Output columns do not match the required header/order")
        group_states = {
            "evidence": not evidence_errors,
            "reasoning": not reasoning_errors,
            "decision": not decision_errors,
        }
        failed_groups = [name for name, passed in group_states.items() if not passed]
        verdict = "PASS" if not failed_groups else "FAIL" if not group_states["decision"] else "PARTIAL"
        all_errors = evidence_errors + reasoning_errors + decision_errors
        budget = float(request["budget_usd"])
        unallocated_pct = (
            float(row["unallocated_budget_usd"]) / budget * 100 if budget > 0 else 0.0
        )
        reason = "All automated evidence, reasoning, and decision checks passed." if not all_errors else all_errors[0]
        verdicts.append(
            {
                "case_id": case_id,
                "verdict": verdict,
                "reason": reason.replace("\n", " "),
                **group_states,
                "errors": all_errors,
                "unallocated_pct": unallocated_pct,
            }
        )

    calibration_rows = (
        _read_plans(calibration_output)[1] if calibration_output is not None else output_rows
    )
    sample_overlap, allocation_distance, calibration_cases, calibration_scores = _sample_calibration(
        calibration_rows
    )
    group_rates = {
        group: sum(bool(item[group]) for item in verdicts) / len(verdicts) if verdicts else 0.0
        for group in ("evidence", "reasoning", "decision")
    }
    worst = sorted(
        verdicts,
        key=lambda item: (
            -sum(not item[group] for group in ("evidence", "reasoning", "decision")),
            -calibration_scores.get(item["case_id"], (0.0, 0.0))[1],
            -item.get("unallocated_pct", 0.0),
            item["case_id"],
        ),
    )[:10]
    lines = [
        "# Evaluation",
        "",
        f"- Run ID: `{run_id}`",
        f"- Requests evaluated: {len(requests)}",
        f"- Output rows: {len(output_rows)}",
        f"- LLM creative judge: {'enabled' if llm_judge else 'not run (deterministic checks only)'}",
        "",
        "## Check-group pass rates",
        "",
        "| Group | Pass rate | Passing cases |",
        "| --- | ---: | ---: |",
    ]
    for group, rate in group_rates.items():
        passing = sum(bool(item[group]) for item in verdicts)
        lines.append(f"| {group.title()} | {rate:.1%} | {passing}/{len(verdicts)} |")
    lines.extend(
        [
            "",
            "## Sample calibration (reference only)",
            "",
            f"- Matched sample cases: {calibration_cases}",
            f"- Mean funded-ad Jaccard overlap: {sample_overlap:.3f}",
            f"- Mean absolute allocation distance: ${allocation_distance:.2f} per matched case",
            "",
            "## Worst 10 cases",
            "",
            "If fewer than 10 cases fail, the remaining review cases are ranked by the largest unallocated-budget share; retaining unsupported spend is intentional.",
            "",
            "| Case | Verdict | Failed groups | Calibration distance / unallocated share | First issue |",
            "| --- | --- | --- | ---: | --- |",
        ]
    )
    for item in worst:
        failed = ", ".join(group for group in ("evidence", "reasoning", "decision") if not item[group]) or "none"
        distance = calibration_scores.get(item["case_id"])
        distance_text = f"${distance[1]:.2f}" if distance else f"{item.get('unallocated_pct', 0.0):.1f}% unallocated"
        lines.append(f"| {item['case_id']} | {item['verdict']} | {failed} | {distance_text} | {item['reason']} |")
    lines.extend(["", "## Per-case verdicts", ""])
    for item in verdicts:
        lines.append(f"- **{item['case_id']} — {item['verdict']}:** {item['reason']}")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sum(item["verdict"] == "PASS" for item in verdicts), len(verdicts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a generated campaign plan CSV.")
    parser.add_argument("--output", type=Path, default=ROOT / "output.csv")
    parser.add_argument("--requests", type=Path, default=ROOT / "dataset" / "marketing_requests.csv")
    parser.add_argument("--report", type=Path, default=Path(__file__).with_name("evaluation.md"))
    parser.add_argument("--run-id")
    parser.add_argument("--llm-judge", action="store_true")
    parser.add_argument("--calibration-output", type=Path)
    args = parser.parse_args(argv)
    if args.llm_judge:
        from agent.llm import validate_environment

        validate_environment()
    passed, total = evaluate(
        args.output,
        args.requests,
        args.report,
        args.run_id,
        args.llm_judge,
        args.calibration_output,
    )
    print(f"PASS {passed}/{total}; report={args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
