"""Deterministic campaign metrics and small-sample uncertainty calculations."""

from __future__ import annotations

import math
from typing import Any


def rate(numerator: int | None, denominator: int | None, scale: float = 1.0) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator * scale


def funnel_rates(counts: dict[str, int | None], denominator: int | None) -> dict[str, float | None]:
    return {event: rate(count, denominator) for event, count in counts.items()}


def cost_per_outcome(spend_usd: float, outcomes: int | None) -> float | None:
    if outcomes is None or outcomes <= 0:
        return None
    return spend_usd / outcomes


def net_value_per_outcome(outcome_value_usd: float, incentive_cost_usd: float) -> float:
    return outcome_value_usd - incentive_cost_usd


def secondary_rate_percent(numerator: int | None, denominator: int | None) -> float | None:
    return rate(numerator, denominator, 100.0)


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> tuple[float, float] | None:
    if trials <= 0 or successes < 0 or successes > trials:
        return None
    p = successes / trials
    z2 = z * z
    denominator = 1 + z2 / trials
    center = (p + z2 / (2 * trials)) / denominator
    margin = z * math.sqrt(p * (1 - p) / trials + z2 / (4 * trials * trials)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def wilson_bound_percent(successes: int, trials: int, direction: str, z: float = 1.959963984540054) -> float | None:
    interval = wilson_interval(successes, trials, z)
    if interval is None:
        return None
    if direction not in {"lower", "upper"}:
        raise ValueError("direction must be 'lower' or 'upper'")
    return interval[0 if direction == "lower" else 1] * 100


def two_proportion_test(success_a: int, trials_a: int, success_b: int, trials_b: int) -> dict[str, Any]:
    if min(trials_a, trials_b) <= 0 or not (0 <= success_a <= trials_a and 0 <= success_b <= trials_b):
        return {"z": None, "p_value_two_sided": None}
    p_a, p_b = success_a / trials_a, success_b / trials_b
    pooled = (success_a + success_b) / (trials_a + trials_b)
    se = math.sqrt(pooled * (1 - pooled) * (1 / trials_a + 1 / trials_b))
    if se == 0:
        return {"z": 0.0, "p_value_two_sided": 1.0}
    z_score = (p_a - p_b) / se
    p_value = math.erfc(abs(z_score) / math.sqrt(2))
    return {"z": z_score, "p_value_two_sided": p_value}


def passes_limit(value_percent: float | None, operator: str, limit_percent: float) -> bool | None:
    if value_percent is None:
        return None
    if operator == "<=":
        return value_percent <= limit_percent
    if operator == "<":
        return value_percent < limit_percent
    if operator == ">=":
        return value_percent >= limit_percent
    if operator == ">":
        return value_percent > limit_percent
    raise ValueError(f"Unsupported secondary operator: {operator}")
