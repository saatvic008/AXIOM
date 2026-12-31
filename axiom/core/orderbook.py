"""Limit order book with price-time priority.

Two clearing mechanisms share the same book:

* **Continuous double auction** (``double_auction``): an incoming order trades
  immediately against the best opposite orders at the *resting* order's price.
  Any remainder rests in the book.
* **Uniform-price call auction** (``call_auction``): orders accumulate during the
  step and then clear together at one price. That price maximizes traded volume;
  ties are broken by the smallest absolute imbalance between demand and supply,
  then by distance to the reference price, then by the lower price. Fills are
  allocated by price-time priority.

Self-trading is prevented at submission: an order first cancels the agent's own
resting orders that it would cross. An agent's bids are therefore always below
its asks, so no mechanism can match it with itself.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from typing import Literal

from axiom.core.config import ClearingMode
from axiom.core.ledger import Ledger

Side = Literal["buy", "sell"]


@dataclass
class Order:
    order_id: int
    agent_id: str
    side: Side
    price: int
    quantity: int  # original size
    remaining: int
    expires_at: int  # first step at which the order is no longer valid

    @property
    def key(self) -> tuple[int, int]:
        """Sort key: best price first, then earliest arrival."""
        return (-self.price if self.side == "buy" else self.price, self.order_id)


@dataclass(frozen=True)
class Trade:
    step: int
    price: int
    quantity: int
    buyer_id: str
    seller_id: str
    tax: int


@dataclass
class _BookSide:
    keys: list[tuple[int, int]] = field(default_factory=list)
    orders: list[Order] = field(default_factory=list)

    def add(self, order: Order) -> None:
        index = bisect_left(self.keys, order.key)
        self.keys.insert(index, order.key)
        self.orders.insert(index, order)

    def remove(self, order: Order) -> None:
        index = bisect_left(self.keys, order.key)
        if index >= len(self.keys) or self.keys[index] != order.key:
            raise KeyError(order.order_id)
        del self.keys[index]
        del self.orders[index]


class OrderBook:
    """Matches orders and settles every fill through the ledger."""

    def __init__(self, ledger: Ledger, reference_price: int, tax_bps: int = 0) -> None:
        self.ledger = ledger
        self.last_price = reference_price
        self.tax_bps = tax_bps
        self.step = 0
        self.trades: list[Trade] = []  # trades of the current step
        self._bids = _BookSide()
        self._asks = _BookSide()
        self._orders: dict[int, Order] = {}
        self._next_id = 1

    # Inspection -------------------------------------------------------------

    @property
    def bids(self) -> list[Order]:
        return self._bids.orders

    @property
    def asks(self) -> list[Order]:
        return self._asks.orders

    @property
    def best_bid(self) -> int | None:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> int | None:
        return self.asks[0].price if self.asks else None

    def depth(self, side: Side, levels: int = 5) -> int:
        orders = self.bids if side == "buy" else self.asks
        return sum(o.remaining for o in orders[:levels])

    def get(self, order_id: int) -> Order | None:
        return self._orders.get(order_id)

    def orders_of(self, agent_id: str) -> list[Order]:
        return [o for o in self._orders.values() if o.agent_id == agent_id]

    # Order entry ------------------------------------------------------------

    def submit(
        self,
        agent_id: str,
        side: Side,
        price: int,
        quantity: int,
        ttl: int,
        mode: ClearingMode = "double_auction",
    ) -> Order | None:
        """Reserve funds and enter an order. Returns ``None`` if it is rejected.

        Orders that the agent cannot fully back with available cash or inventory
        are rejected outright, never partly accepted.
        """
        if side not in ("buy", "sell"):
            raise ValueError(f"unknown side: {side}")
        if price < 1 or quantity < 1 or ttl < 1:
            raise ValueError("price, quantity and ttl must be positive")

        # Reserve first, so a rejected order has no side effects on the book.
        if side == "buy":
            accepted = self.ledger.reserve_cash(agent_id, price * quantity)
        else:
            accepted = self.ledger.reserve_inventory(agent_id, quantity)
        if not accepted:
            return None

        for own in self.orders_of(agent_id):
            if (side == "buy" and own.side == "sell" and own.price <= price) or (
                side == "sell" and own.side == "buy" and own.price >= price
            ):
                self.cancel(own.order_id)

        order = Order(self._next_id, agent_id, side, price, quantity, quantity, self.step + ttl)
        self._next_id += 1
        if mode == "double_auction":
            self._match_incoming(order)
        if order.remaining:
            self._orders[order.order_id] = order
            (self._bids if side == "buy" else self._asks).add(order)
        return order

    def cancel(self, order_id: int) -> bool:
        """Remove a resting order and release what it still reserves."""
        order = self._orders.get(order_id)
        if order is None:
            return False
        self._remove(order)
        if order.side == "buy":
            self.ledger.release_cash(order.agent_id, order.price * order.remaining)
        else:
            self.ledger.release_inventory(order.agent_id, order.remaining)
        return True

    def cancel_all(self, agent_id: str, side: Side | None = None) -> int:
        orders = [o for o in self.orders_of(agent_id) if side is None or o.side == side]
        for order in orders:
            self.cancel(order.order_id)
        return len(orders)

    def begin_step(self, step: int) -> int:
        """Advance the clock and expire stale orders. Returns the number expired."""
        self.step = step
        self.trades = []
        expired = [o.order_id for o in self._orders.values() if o.expires_at <= step]
        for order_id in expired:
            self.cancel(order_id)
        return len(expired)

    # Matching ---------------------------------------------------------------

    def _remove(self, order: Order) -> None:
        (self._bids if order.side == "buy" else self._asks).remove(order)
        del self._orders[order.order_id]

    def _fill(self, bid: Order, ask: Order, price: int, quantity: int) -> None:
        tax = self.ledger.settle(
            bid.agent_id, ask.agent_id, price, bid.price, quantity, self.tax_bps
        )
        for order in (bid, ask):
            order.remaining -= quantity
            if order.remaining == 0 and order.order_id in self._orders:
                self._remove(order)
        self.trades.append(Trade(self.step, price, quantity, bid.agent_id, ask.agent_id, tax))
        self.last_price = price

    def _match_incoming(self, order: Order) -> None:
        opposite = self.asks if order.side == "buy" else self.bids
        while order.remaining and opposite:
            resting = opposite[0]
            if order.side == "buy":
                if resting.price > order.price:
                    break
                bid, ask = order, resting
            else:
                if resting.price < order.price:
                    break
                bid, ask = resting, order
            self._fill(bid, ask, resting.price, min(order.remaining, resting.remaining))

    def call_auction_price(self) -> tuple[int, int] | None:
        """Clearing price and volume under the documented rule, or ``None``."""
        if not self.bids or not self.asks or self.bids[0].price < self.asks[0].price:
            return None
        low, high = self.asks[0].price, self.bids[0].price
        # Demand and supply are constant strictly between neighbouring limit prices.
        # So the optimum is a limit price, a price one cent beside one, or the
        # reference price. Only prices from the best ask to the best bid can trade.
        limits = {o.price for o in self.bids} | {o.price for o in self.asks}
        candidates = {p + d for p in limits for d in (-1, 0, 1)} | {self.last_price}
        best: tuple[int, int, int, int] | None = None
        for price in candidates:
            if not low <= price <= high:
                continue
            demand = sum(o.remaining for o in self.bids if o.price >= price)
            supply = sum(o.remaining for o in self.asks if o.price <= price)
            volume = min(demand, supply)
            rank = (-volume, abs(demand - supply), abs(price - self.last_price), price)
            if best is None or rank < best:
                best = rank
        assert best is not None
        return best[3], -best[0]

    def run_call_auction(self) -> None:
        """Clear the book at a single uniform price."""
        result = self.call_auction_price()
        if result is None:
            return
        price, volume = result
        while volume:
            bid, ask = self.bids[0], self.asks[0]
            quantity = min(volume, bid.remaining, ask.remaining)
            self._fill(bid, ask, price, quantity)
            volume -= quantity
