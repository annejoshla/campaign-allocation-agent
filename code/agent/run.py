"""Batch runner for scored and sample campaign requests."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
ENV_PATH = REPO_ROOT / ".env"
if not ENV_PATH.is_file():
    ENV_PATH = CODE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=False)

from . import llm, planner, tools, validator


def _read_requests(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        expected = {
            "case_id",
            "campaign_id",
            "question",
            "as_of",
            "decision_deadline",
            "budget_usd",
            "objective",
            "success_event",
            "outcome_value_usd",
            "incentive_cost_usd",
            "secondary_metric",
            "secondary_operator",
            "secondary_limit_pct",
        }
        if reader.fieldnames is None or not expected.issubset(reader.fieldnames):
            raise ValueError(f"Request CSV is missing required columns: {sorted(expected)}")
        return list(reader)


def _plan_one(request: dict[str, str], no_llm: bool) -> dict[str, Any]:
    deterministic = no_llm or llm.is_no_llm()
    while True:
        try:
            result = planner.plan_case(request, stub=deterministic)
            validation = result.pop("_validation")
            errors = validator.validate_plan(
                result,
                float(request["budget_usd"]),
                validation["eligible_scope_ids"],
                validation["candidate_caps"],
                validation["scope_caps"],
                validation["secondary_pass"],
                validation["ad_sources"],
            )
            if errors and not deterministic:
                result = planner.repair_plan(request, result, errors)
                errors = validator.validate_plan(
                    result,
                    float(request["budget_usd"]),
                    validation["eligible_scope_ids"],
                    validation["candidate_caps"],
                    validation["scope_caps"],
                    validation["secondary_pass"],
                    validation["ad_sources"],
                )
            if errors:
                raise ValueError(f"Plan validation failed for {request['case_id']}: {'; '.join(errors)}")
            return result
        except (llm.LLMRateLimitExceeded, llm.LLMDisabledError):
            if deterministic:
                raise
            deterministic = True
            llm.set_no_llm(True)


def run(
    *,
    request_path: Path,
    output_path: Path,
    limit: int | None,
    case_id: str | None,
    workers: int,
    no_llm: bool,
) -> tuple[str, int]:
    if workers < 1:
        raise ValueError("--workers must be at least 1")
    run_id = str(uuid.uuid4())
    llm.set_run_id(run_id)
    llm.set_no_llm(no_llm)
    tools.set_run_id(run_id)
    requests = _read_requests(request_path)
    if case_id:
        requests = [request for request in requests if request["case_id"] == case_id]
        if not requests:
            raise ValueError(f"Case ID not found in request file: {case_id}")
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be at least 1")
        requests = requests[:limit]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        planned = list(pool.map(lambda request: _plan_one(request, no_llm), requests))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.{run_id}.tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=validator.OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(planned)
    temporary_path.replace(output_path)
    manifest_path = Path(__file__).resolve().parents[1] / "logs" / "runs" / f"{run_id}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "request_path": str(request_path.resolve()),
                "output_path": str(output_path.resolve()),
                "request_count": len(planned),
                "stub": llm.is_no_llm(),
                "no_llm": llm.is_no_llm(),
                "llm_fallback": not no_llm and llm.is_no_llm(),
                "case_ids": [request["case_id"] for request in requests],
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    return run_id, len(planned)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate campaign plans from the supplied data.")
    parser.add_argument("--sample", action="store_true", help="Use the 37-row sample request file.")
    parser.add_argument("--limit", type=int, help="Process only the first N requests.")
    parser.add_argument("--case", help="Process one case ID.")
    parser.add_argument("--workers", type=int, default=2, help="Parallel case workers.")
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Generate the full plan deterministically without any model calls.",
    )
    parser.add_argument("--stub", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help="Output CSV path.")
    args = parser.parse_args(argv)
    request_path = REPO_ROOT / "dataset" / (
        "sample_marketing_requests.csv" if args.sample else "marketing_requests.csv"
    )
    output_path = args.output or REPO_ROOT / ("output.sample.csv" if args.sample else "output.csv")
    no_llm = args.no_llm or args.stub
    try:
        llm.validate_environment(allow_stub=no_llm)
        run_id, count = run(
            request_path=request_path,
            output_path=output_path,
            limit=args.limit,
            case_id=args.case,
            workers=args.workers,
            no_llm=no_llm,
        )
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 2
    print(f"RUN_ID={run_id}")
    print(f"WROTE {count} plans to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
