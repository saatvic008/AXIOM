"""Performance and inequality metrics. Standard library only."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence


def gini(values: Sequence[float]) -> float:
    """Gini coefficient of non-negative values, in [0, 1).

    The Gini coefficient is not meaningful for negative values, so they raise.
    Net worth here cannot be negative because agents cannot borrow or short.
    """
    if any(v < 0 for v in values):
        raise ValueError("gini is undefined for negative values")
    total = sum(values)
    n = len(values)
    if n == 0 or total == 0:
        return 0.0
    weighted = sum((2 * i - n - 1) * v for i, v in enumerate(sorted(values), start=1))
    return weighted / (n * total)


def top_share(values: Sequence[float], fraction: float = 0.1) -> float:
    """Share of the total held by the richest ``fraction`` of members."""
    total = sum(values)
    if not values or total <= 0:
        return 0.0
    count = max(1, math.ceil(fraction * len(values)))
    return sum(sorted(values)[-count:]) / total


def simple_returns(series: Sequence[float]) -> list[float]:
    return [b / a - 1.0 for a, b in itertools.pairwise(series) if a > 0]


def volatility(series: Sequence[float]) -> float:
    """Sample standard deviation of per-step simple returns. Not annualized."""
    returns = simple_returns(series)
    if len(returns) < 2:
        return 0.0
    mean = sum(returns) / len(returns)
    return math.sqrt(sum((r - mean) ** 2 for r in returns) / (len(returns) - 1))


def max_drawdown(series: Sequence[float]) -> float:
    """Largest peak-to-trough loss as a fraction of the peak, in [0, 1]."""
    peak, worst = -math.inf, 0.0
    for value in series:
        peak = max(peak, value)
        if peak > 0:
            worst = max(worst, 1.0 - value / peak)
    return worst
