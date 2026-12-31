"""Runs a trained policy in the external slots of a simulation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from axiom.rl.policy import NumpyPolicy
from axiom.rl.spaces import decode_action, observe

if TYPE_CHECKING:
    from axiom.core.agents import OrderIntent
    from axiom.core.simulation import Simulation


class PolicyController:
    """Chooses orders for every slot whose strategy is ``rl``."""

    def __init__(self, sim: Simulation, policy: NumpyPolicy) -> None:
        self.sim = sim
        self.policy = policy
        self.slots = [a for a in sim.slot_ids if sim.agents[a].kind == "rl"]
        self.signals = dict.fromkeys(self.slots, 0)

    def orders(self) -> dict[str, OrderIntent | None]:
        if not self.slots:
            return {}
        batch = np.stack([observe(self.sim, a, self.signals) for a in self.slots])
        actions = self.policy.act(batch)
        self.signals = {a: int(s) for a, (_, s) in zip(self.slots, actions, strict=True)}
        return {
            a: decode_action(self.sim, a, int(trade))
            for a, (trade, _) in zip(self.slots, actions, strict=True)
        }
