"""Reward definition for the learning agents."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class RewardConfig:
    """``r = x - risk_aversion * x**2``, then blended within a coalition.

    ``x`` is the change in an agent's marked-to-market portfolio value over the
    step, excluding transfers, in percent of its initial net worth. Taxes are
    already deducted from cash, so they need no extra term.

    With ``coalition_weight = w > 0``, agents that chose the same signal receive
    ``(1 - w) * own + w * coalition mean``. The environment assigns this sharing;
    it is not something agents discover.
    """

    risk_aversion: float = 0.05
    coalition_weight: float = 0.0

    def __post_init__(self) -> None:
        if self.risk_aversion < 0 or not 0 <= self.coalition_weight <= 1:
            raise ValueError("risk_aversion must be >= 0 and coalition_weight in [0, 1]")


def compute_rewards(
    before: Mapping[str, int],
    after: Mapping[str, int],
    initial: Mapping[str, int],
    signals: Mapping[str, int],
    config: RewardConfig,
) -> dict[str, float]:
    own = {}
    for agent_id in after:
        change = 100.0 * (after[agent_id] - before[agent_id]) / initial[agent_id]
        own[agent_id] = change - config.risk_aversion * change * change
    w = config.coalition_weight
    if w == 0:
        return own

    members: dict[int, list[str]] = {}
    for agent_id in own:
        if signals.get(agent_id, 0) > 0:
            members.setdefault(signals[agent_id], []).append(agent_id)
    blended = dict(own)
    for group in members.values():
        mean = sum(own[a] for a in group) / len(group)
        for agent_id in group:
            blended[agent_id] = (1 - w) * own[agent_id] + w * mean
    return blended
