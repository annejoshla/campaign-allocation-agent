"""Greedy constrained rollout allocation using confirmed primary outcomes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Candidate:
    ad_id: str
    scope_id: str
    efficiency: float
    max_spend_usd: float
    secondary_pass: bool
    source: str = "campaign"


def allocate(
    candidates: list[Candidate],
    budget_usd: float,
    scope_caps: dict[str, float | None],
) -> tuple[list[dict[str, Any]], float]:
    """Spend on the most efficient eligible candidates within all recorded caps."""
    if budget_usd < 0:
        raise ValueError("budget_usd cannot be negative")
    eligible = [
        candidate
        for candidate in candidates
        if candidate.source == "campaign"
        and candidate.secondary_pass
        and candidate.efficiency > 0
        and candidate.max_spend_usd > 0
    ]
    eligible.sort(key=lambda c: (-c.efficiency, c.scope_id, c.ad_id))
    scope_spend = {scope_id: 0.0 for scope_id in scope_caps}
    remaining = round(budget_usd, 2)
    allocations: list[dict[str, Any]] = []
    for candidate in eligible:
        if remaining <= 0:
            break
        if candidate.scope_id not in scope_spend:
            continue
        scope_cap = scope_caps[candidate.scope_id]
        scope_room = remaining if scope_cap is None else max(0.0, scope_cap - scope_spend[candidate.scope_id])
        amount = round(min(remaining, candidate.max_spend_usd, scope_room), 2)
        if amount <= 0:
            continue
        allocations.append(
            {
                "ad_variant_id": candidate.ad_id,
                "scope": {"scope_id": candidate.scope_id},
                "allocation_usd": amount,
            }
        )
        scope_spend[candidate.scope_id] += amount
        remaining = round(remaining - amount, 2)
    return allocations, remaining
