"""Seed splits and market scenarios used by every experiment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Disjoint by construction; tests assert it.
TRAIN_SEEDS = range(0, 10_000)
VALIDATION_SEEDS = range(10_000, 11_000)
TEST_SEEDS = range(20_000, 21_000)


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    config: dict[str, Any] = field(default_factory=dict)
    # Intervention applied at the given fraction of the episode.
    shock: tuple[str, dict[str, Any]] | None = None
    shock_at: float = 0.5
    seen_in_training: bool = True


SCENARIOS: dict[str, Scenario] = {
    s.name: s
    for s in (
        Scenario("normal", "No tax and no shocks."),
        Scenario("tax", "Sellers pay a 1% transaction tax throughout.", {"tax_bps": 100}),
        Scenario(
            "price_shock",
            "Fundamental value falls 30% halfway through.",
            shock=("price_shock", {"multiplier": 0.7}),
            seen_in_training=False,
        ),
        Scenario(
            "supply_shock",
            "Half of every agent's units are destroyed halfway through.",
            shock=("supply_shock", {"multiplier": 0.5}),
            seen_in_training=False,
        ),
        Scenario(
            "no_trend_followers",
            "The ten trend followers are removed from the market.",
            {"num_trend": 0},
            seen_in_training=False,
        ),
    )
}
