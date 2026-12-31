"""Trading strategies.

A strategy sees a :class:`MarketView` (public data plus its own account) and
returns at most one order. It never touches the ledger or the book directly.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from axiom.core.ledger import Account
from axiom.core.orderbook import Side


@dataclass(frozen=True)
class OrderIntent:
    side: Side
    price: int
    quantity: int


@dataclass(frozen=True)
class MarketView:
    """What a strategy may observe when it acts."""

    last_price: int
    closes: Sequence[int]  # closing prices of completed steps, oldest first
    best_bid: int | None
    best_ask: int | None
    private_value: float | None  # only random traders receive one


def feasible_quantity(account: Account, side: Side, price: int, wanted: int) -> int:
    """Largest quantity up to ``wanted`` that available balances can back."""
    if side == "buy":
        return max(0, min(wanted, account.available_cash // max(price, 1)))
    return max(0, min(wanted, account.available_inventory))


def moving_average(closes: Sequence[int], window: int) -> float:
    recent = closes[-window:]
    return sum(recent) / len(recent)


class Agent:
    """Base class. Each agent owns a private, seeded random stream."""

    kind = "base"
    replaces_orders = False  # cancel open orders before every decision

    def __init__(self, agent_id: str, account: Account, rng: random.Random) -> None:
        self.agent_id = agent_id
        self.account = account
        self.rng = rng

    def decide(self, view: MarketView) -> OrderIntent | None:
        raise NotImplementedError

    def _order(self, side: Side, price: float, wanted: int) -> OrderIntent | None:
        cents = max(1, round(price))
        quantity = feasible_quantity(self.account, side, cents, wanted)
        return OrderIntent(side, cents, quantity) if quantity else None


class RandomTrader(Agent):
    """Picks a side at random and quotes a noisy private valuation.

    The valuation blends the last price with the latent fundamental value; see
    ``Simulation._private_value``. These traders supply liquidity and are the
    only channel through which fundamental shocks reach the market price.
    """

    kind = "random"
    noise = 0.02
    max_quantity = 3

    def decide(self, view: MarketView) -> OrderIntent | None:
        side: Side = "buy" if self.rng.random() < 0.5 else "sell"
        shock = self.rng.gauss(0.0, self.noise)
        quantity = self.rng.randint(1, self.max_quantity)
        anchor = view.private_value if view.private_value is not None else view.last_price
        return self._order(side, anchor * math.exp(shock), quantity)


class MovingAverageTrader(Agent):
    """Compares the last price with its moving average and crosses the spread."""

    direction = 0  # +1 trades with the deviation, -1 against it
    aggression = 0.01

    def __init__(self, agent_id: str, account: Account, rng: random.Random) -> None:
        super().__init__(agent_id, account, rng)
        self.lookback = rng.randint(5, 20)
        self.threshold = rng.uniform(0.002, 0.015)
        self.max_quantity = 2

    def decide(self, view: MarketView) -> OrderIntent | None:
        if len(view.closes) < self.lookback:
            return None
        deviation = view.last_price / moving_average(view.closes, self.lookback) - 1.0
        if abs(deviation) < self.threshold:
            return None
        if deviation * self.direction > 0:
            return self._order("buy", view.last_price * (1 + self.aggression), self.max_quantity)
        return self._order("sell", view.last_price * (1 - self.aggression), self.max_quantity)


class TrendFollower(MovingAverageTrader):
    """Buys above the moving average, sells below it."""

    kind = "trend"
    direction = 1


class Contrarian(MovingAverageTrader):
    """Buys below the moving average, sells above it."""

    kind = "contrarian"
    direction = -1


class MarketMaker(Agent):
    """Quotes a random side 1% behind the last price and requotes every step.

    A deliberately simple liquidity provider. It is an evaluation baseline: a
    learned policy should beat it before it is credited with more than having
    found out that passive orders earn the spread.
    """

    kind = "market_maker"
    replaces_orders = True
    offset = 0.01
    quantity = 3

    def decide(self, view: MarketView) -> OrderIntent | None:
        if self.rng.random() < 0.5:
            return self._order("buy", view.last_price * (1 - self.offset), self.quantity)
        return self._order("sell", view.last_price * (1 + self.offset), self.quantity)


class HoldAgent(Agent):
    """Never trades. The passive benchmark in evaluations."""

    kind = "hold"

    def decide(self, view: MarketView) -> OrderIntent | None:
        return None


class ExternalAgent(Agent):
    """Controlled from outside: the caller passes its order to ``Simulation.step``."""

    kind = "rl"
    replaces_orders = True

    def decide(self, view: MarketView) -> OrderIntent | None:
        return None


STRATEGIES: dict[str, type[Agent]] = {
    cls.kind: cls
    for cls in (RandomTrader, TrendFollower, Contrarian, MarketMaker, HoldAgent, ExternalAgent)
}
