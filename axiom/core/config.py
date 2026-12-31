"""Simulation configuration and money helpers.

All money is held in integer cents and all inventory in whole units, so the
conservation laws in :mod:`axiom.core.ledger` hold exactly, not approximately.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

ClearingMode = Literal["double_auction", "call_auction"]
CLEARING_MODES: tuple[ClearingMode, ...] = ("double_auction", "call_auction")

BPS = 10_000


def to_cents(amount: float) -> int:
    """Convert a currency amount to integer cents."""
    return round(amount * 100)


def tax_on(notional: int, rate_bps: int) -> int:
    """Tax in cents on ``notional`` cents, rounded half up. Never exceeds the notional."""
    return (notional * rate_bps + BPS // 2) // BPS


@dataclass(frozen=True)
class SimulationConfig:
    """Everything that determines a run. Same config and actions give the same run."""

    num_random: int = 16
    num_trend: int = 10
    num_contrarian: int = 10
    num_rl: int = 0
    clearing_mode: ClearingMode = "double_auction"
    tax_bps: int = 0
    redistribute_tax: bool = False
    seed: int = 42

    initial_cash: int = 100_000  # cents
    initial_inventory: int = 10
    initial_price: int = 10_000  # cents
    order_ttl: int = 5  # steps a resting order survives

    # Latent fundamental value: a mean-reverting log process.
    fundamental_volatility: float = 0.01
    fundamental_reversion: float = 0.02
    # Weight random traders put on the fundamental rather than the last price.
    fundamental_weight: float = 0.3

    def __post_init__(self) -> None:
        counts = (self.num_random, self.num_trend, self.num_contrarian, self.num_rl)
        if any(n < 0 for n in counts):
            raise ValueError("agent counts must be non-negative")
        if sum(counts) < 2:
            raise ValueError("a market needs at least two agents")
        if self.clearing_mode not in CLEARING_MODES:
            raise ValueError(f"unknown clearing mode: {self.clearing_mode}")
        if not 0 <= self.tax_bps <= BPS:
            raise ValueError("tax_bps must be between 0 and 10000")
        if self.initial_cash < 0 or self.initial_inventory < 0:
            raise ValueError("initial endowments must be non-negative")
        if self.initial_price < 1:
            raise ValueError("initial_price must be at least one cent")
        if self.order_ttl < 1:
            raise ValueError("order_ttl must be at least one step")
        if self.fundamental_volatility < 0:
            raise ValueError("fundamental_volatility must be non-negative")
        if not 0 <= self.fundamental_reversion <= 1 or not 0 <= self.fundamental_weight <= 1:
            raise ValueError("fundamental_reversion and fundamental_weight must be in [0, 1]")

    def with_changes(self, **changes: Any) -> SimulationConfig:
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
