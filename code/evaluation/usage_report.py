"""Build token and estimated-cost totals for one completed agent run."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .common import ROOT


CODE_DIR = Path(__file__).resolve().parents[1]


def _manifest_for_output(output_path: Path) -> dict[str, Any]:
    directory = CODE_DIR / "logs" / "runs"
    matches = []
    for path in directory.glob("*.json"):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if Path(manifest["output_path"]) == output_path.resolve():
            matches.append(manifest)
    if not matches:
        raise FileNotFoundError("No run manifest matches this output CSV.")
    return max(matches, key=lambda item: (directory / f"{item['run_id']}.json").stat().st_mtime)


def build_report(output_path: Path, report_path: Path, run_id: str | None = None) -> None:
    manifest = _manifest_for_output(output_path)
    selected_run = run_id or manifest["run_id"]
    if selected_run != manifest["run_id"]:
        manifest_path = CODE_DIR / "logs" / "runs" / f"{selected_run}.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"No manifest found for run {selected_run}.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if int(manifest["request_count"]) != 500:
        raise ValueError("The usage report must be generated from the final 500-request run.")
    prices = json.loads((CODE_DIR / "config" / "prices.json").read_text(encoding="utf-8"))
    log_path = CODE_DIR / "logs" / "llm_calls.jsonl"
    entries = []
    if log_path.exists():
        with log_path.open(encoding="utf-8") as file:
            entries = [json.loads(line) for line in file if json.loads(line).get("run_id") == selected_run]
    totals: dict[tuple[str, str], dict[str, float]] = defaultdict(
        lambda: {"calls": 0, "cache_hits": 0, "input_tokens": 0, "output_tokens": 0, "cost": 0.0}
    )
    missing_prices: set[str] = set()
    for entry in entries:
        key = (entry.get("provider", "unknown"), entry.get("model", "unknown"))
        bucket = totals[key]
        if entry.get("cached"):
            bucket["cache_hits"] += 1
            continue
        attempts = 1 + int(entry.get("retry_count", 0))
        bucket["calls"] += attempts
        input_tokens = int(entry.get("input_tokens", 0))
        output_tokens = int(entry.get("output_tokens", 0))
        bucket["input_tokens"] += input_tokens
        bucket["output_tokens"] += output_tokens
        price = prices.get(key[1])
        if price is not None:
            bucket["cost"] += (
                input_tokens / 1000 * float(price["input_per_1k"])
                + output_tokens / 1000 * float(price["output_per_1k"])
            )
        else:
            missing_prices.add(key[1])
    if (manifest.get("no_llm") or manifest.get("stub")) and not totals:
        totals[("offline", "deterministic-stub")] = {
            "calls": 0,
            "cache_hits": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost": 0.0,
        }
    request_count = int(manifest["request_count"])
    calls = sum(bucket["calls"] for bucket in totals.values())
    input_tokens = sum(bucket["input_tokens"] for bucket in totals.values())
    output_tokens = sum(bucket["output_tokens"] for bucket in totals.values())
    total_cost = sum(bucket["cost"] for bucket in totals.values())
    if manifest.get("no_llm"):
        run_mode = (
            "deterministic after HTTP 429 fallback"
            if manifest.get("llm_fallback")
            else "deterministic no-LLM"
        )
    elif manifest.get("stub"):
        run_mode = "offline deterministic stub"
    else:
        run_mode = "live model run"
    lines = [
        "# Token usage and estimated cost",
        "",
        f"- Run ID: `{selected_run}`",
        f"- Run mode: {run_mode}",
        f"- Requests in run: {request_count}",
        f"- Providers: {', '.join(sorted({provider for provider, _ in totals})) or 'none'}",
        f"- Models: {', '.join(sorted({model for _, model in totals})) or 'none'}",
        "",
        "| Provider | Model | API calls | Cache hits | Input tokens | Output tokens | Total tokens | Estimated cost |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (provider, model), bucket in sorted(totals.items()):
        model_cost = "n/a (missing price)" if model in missing_prices else f"${bucket['cost']:.6f}"
        lines.append(
            f"| {provider} | {model} | {int(bucket['calls'])} | {int(bucket['cache_hits'])} | "
            f"{int(bucket['input_tokens'])} | {int(bucket['output_tokens'])} | "
            f"{int(bucket['input_tokens'] + bucket['output_tokens'])} | {model_cost} |"
        )
    cost_total_text = f"${total_cost:.6f}" if not missing_prices else f"${total_cost:.6f} known; incomplete"
    cost_request_text = (
        f"${total_cost / request_count:.6f}"
        if request_count and not missing_prices
        else f"${total_cost / request_count:.6f} known; incomplete"
        if request_count
        else "$0.000000"
    )
    lines.extend(
        [
            "",
            f"- Total API calls: {calls}",
            f"- Total input tokens: {input_tokens}",
            f"- Total output tokens: {output_tokens}",
            f"- Total tokens: {input_tokens + output_tokens}",
            f"- Average tokens per request: {(input_tokens + output_tokens) / request_count if request_count else 0:.2f}",
            f"- Estimated total cost: {cost_total_text}",
            f"- Estimated cost per request: {cost_request_text}",
            "",
            "Prices are loaded from `config/prices.json`; cache hits contribute no billed tokens. "
            "Retries count as API calls; failed calls with no returned usage contribute zero reported tokens.",
        ]
    )
    model_calls = [entry for entry in entries if not entry.get("cached")]
    lines.extend(["", "## LLM calls made", ""])
    if not model_calls:
        lines.append("No LLM calls were made for this run.")
    else:
        lines.extend(
            [
                "| Call record | Provider | Model | Result | Attempts | Input tokens | Output tokens |",
                "| ---: | --- | --- | --- | ---: | ---: | ---: |",
            ]
        )
        for index, entry in enumerate(model_calls, 1):
            result = (
                f"failed ({entry['error_type']})"
                if entry.get("status") == "error"
                else "completed"
            )
            attempts = 1 + int(entry.get("retry_count", 0))
            lines.append(
                f"| {index} | {entry.get('provider', 'unknown')} | {entry.get('model', 'unknown')} | "
                f"{result} | {attempts} | {int(entry.get('input_tokens', 0))} | "
                f"{int(entry.get('output_tokens', 0))} |"
            )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report usage from a run manifest and model-call log.")
    parser.add_argument("--output", type=Path, default=ROOT / "output.csv")
    parser.add_argument("--report", type=Path, default=Path(__file__).with_name("usage_report.md"))
    parser.add_argument("--run-id")
    args = parser.parse_args(argv)
    build_report(args.output, args.report, args.run_id)
    print(f"WROTE {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
