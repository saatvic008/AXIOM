"""The simulation loop, interventions and recorded history."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from axiom.analysis.metrics import gini
from axiom.core.agents import STRATEGIES, Agent, MarketView, OrderIntent
from axiom.core.config import CLEARING_MODES, ClearingMode, SimulationConfig
from axiom.core.ledger import Ledger
from axiom.core.orderbook import OrderBook, Trade

MARK_WINDOW = 5
INTERVENTIONS = ("tax", "stimulus", "supply_shock", "price_shock", "clearing_mode")
# Bounds keep interventions meaningful and stop repeated shocks from overflowing.
MAX_FUNDAMENTAL_RATIO = 100.0


@dataclass(frozen=True)
class StepRecord:
    """Market state at the end of one step. Prices and money are in cents."""

    step: int
    price: int
    mark_price: int
    fundamental: int
    volume: int
    num_trades: int
    best_bid: int | None
    best_ask: int | None
    tax_collected: int
    treasury: int
    gini: float
    net_worth_by_kind: dict[str, float]


@dataclass(frozen=True)
class InterventionRecord:
    step: int
    kind: str
    params: dict[str, Any]
    effect: dict[str, Any]


class Simulation:
    """A closed exchange economy with one asset and one currency.

    Each step: expired orders leave the book, the fundamental moves, agents act
    in random order, the call auction clears if selected, and any tax dividend is
    paid. Every random draw comes from a stream derived from ``config.seed`` and
    a fixed name, so replacing one agent's strategy never changes the random
    numbers another agent sees. Paired experiments rely on this.
    """

    def __init__(
        self, config: SimulationConfig, external_strategy: str | Sequence[str] = "rl"
    ) -> None:
        """``external_strategy`` sets who fills the ``num_rl`` slots.

        It is one strategy name, or one per slot. Evaluations use it to put a
        baseline in exactly the seat that the trained policy would occupy.
        """
        self.config = config
        self.clearing_mode: ClearingMode = config.clearing_mode
        self.redistribute_tax = config.redistribute_tax
        self.step_count = 0
        self.ledger = Ledger()
        self.book = OrderBook(self.ledger, config.initial_price, config.tax_bps)
        self.agents: dict[str, Agent] = {}
        self.closes: list[int] = [config.initial_price]
        self.history: list[StepRecord] = []
        self.interventions: list[InterventionRecord] = []
        self.trades: list[Trade] = []
        self.network: Counter[tuple[str, str]] = Counter()  # (buyer, seller) -> units
        self.mark_price = config.initial_price
        self._recent_flow: list[tuple[int, int]] = []  # (notional, units) of traded steps
        self._log_fundamental = 0.0  # relative to its long-run mean
        self._fundamental_mean = float(config.initial_price)
        self._order_rng = self._stream("activation")
        self._fundamental_rng = self._stream("fundamental")

        slots = (
            [external_strategy] * config.num_rl
            if isinstance(external_strategy, str)
            else list(external_strategy)
        )
        if len(slots) != config.num_rl:
            raise ValueError("external_strategy must name one strategy per external slot")
        self.slot_ids = [f"slot-{i}" for i in range(config.num_rl)]
        roster = list(zip(self.slot_ids, slots, strict=True))
        roster += [(f"random-{i}", "random") for i in range(config.num_random)]
        roster += [(f"trend-{i}", "trend") for i in range(config.num_trend)]
        roster += [(f"contrarian-{i}", "contrarian") for i in range(config.num_contrarian)]
        for agent_id, kind in roster:
            if kind not in STRATEGIES:
                raise ValueError(f"unknown strategy: {kind}")
            account = self.ledger.open_account(
                agent_id, config.initial_cash, config.initial_inventory, config.initial_price
            )
            self.agents[agent_id] = STRATEGIES[kind](agent_id, account, self._stream(agent_id))
        self.initial_gini = self.current_gini()

    def _stream(self, name: str) -> random.Random:
        # String seeding hashes with SHA-512, so it is stable across processes.
        return random.Random(f"axiom/{self.config.seed}/{name}")

    # Observables ------------------------------------------------------------

    @property
    def fundamental(self) -> float:
        """Latent value of one unit, in cents. Not visible to trading rules or PPO."""
        return self._fundamental_mean * math.exp(self._log_fundamental)

    def current_gini(self) -> float:
        return gini([a.net_worth(self.mark_price) for a in self.ledger.accounts.values()])

    # Stepping ---------------------------------------------------------------

    def step(self, orders: Mapping[str, OrderIntent | None] | None = None) -> StepRecord:
        """Advance one step. ``orders`` holds the decisions of external agents.

        An external agent replaces its previous orders each step: open orders are
        cancelled before the new one is entered, including when it holds.
        """
        orders = orders or {}
        for agent_id in orders:
            if agent_id not in self.agents or self.agents[agent_id].kind != "rl":
                raise ValueError(f"not an external agent: {agent_id}")

        self.step_count += 1
        self.book.begin_step(self.step_count)
        cfg = self.config
        self._log_fundamental += (
            -cfg.fundamental_reversion * self._log_fundamental
            + cfg.fundamental_volatility * self._fundamental_rng.gauss(0.0, 1.0)
        )

        tax_before = self.ledger.total_tax
        # Sorting by independent keys means a change in one agent never reshuffles
        # the others.
        queue = sorted(self.agents.values(), key=lambda _: self._order_rng.random())
        for agent in queue:
            if agent.replaces_orders:
                self.book.cancel_all(agent.agent_id)
            if agent.kind == "rl":
                intent = orders.get(agent.agent_id)
            else:
                intent = agent.decide(self._view(agent))
            if intent is not None:
                self.book.submit(
                    agent.agent_id,
                    intent.side,
                    intent.price,
                    intent.quantity,
                    cfg.order_ttl,
                    self.clearing_mode,
                )
        if self.clearing_mode == "call_auction":
            self.book.run_call_auction()

        tax = self.ledger.total_tax - tax_before
        if self.redistribute_tax:
            self.ledger.redistribute_treasury()
        self.ledger.check()
        return self._record(tax)

    def run(self, steps: int) -> None:
        for _ in range(steps):
            self.step()

    def _view(self, agent: Agent) -> MarketView:
        last = self.book.last_price
        private = None
        if agent.kind == "random":
            w = self.config.fundamental_weight
            private = math.exp(w * math.log(self.fundamental) + (1 - w) * math.log(last))
        return MarketView(last, self.closes, self.book.best_bid, self.book.best_ask, private)

    def _record(self, tax: int) -> StepRecord:
        trades = self.book.trades
        self.trades.extend(trades)
        volume = notional = 0
        for trade in trades:
            volume += trade.quantity
            notional += trade.price * trade.quantity
            self.network[(trade.buyer_id, trade.seller_id)] += trade.quantity
        self.closes.append(self.book.last_price)
        if volume:
            self._recent_flow = [*self._recent_flow, (notional, volume)][-MARK_WINDOW:]
            # Mark to the volume-weighted price of recent trading steps. Marking to
            # the last print would let an agent revalue its whole portfolio with
            # one small trade.
            total = sum(units for _, units in self._recent_flow)
            self.mark_price = round(sum(value for value, _ in self._recent_flow) / total)

        worth: dict[str, list[int]] = {}
        for agent in self.agents.values():
            worth.setdefault(agent.kind, []).append(agent.account.net_worth(self.mark_price))
        record = StepRecord(
            step=self.step_count,
            price=self.book.last_price,
            mark_price=self.mark_price,
            fundamental=round(self.fundamental),
            volume=volume,
            num_trades=len(trades),
            best_bid=self.book.best_bid,
            best_ask=self.book.best_ask,
            tax_collected=tax,
            treasury=self.ledger.treasury,
            gini=self.current_gini(),
            net_worth_by_kind={k: sum(v) / len(v) for k, v in worth.items()},
        )
        self.history.append(record)
        return record

    # Interventions ----------------------------------------------------------

    def intervene(self, kind: str, **params: Any) -> InterventionRecord:
        """Apply an intervention between steps and record its exact effect.

        * ``tax``: ``rate_bps`` and optional ``redistribute``. Sellers pay it.
        * ``stimulus``: ``amount`` cents of new money each; ``target`` is ``all``
          or ``bottom`` (the poorer half by net worth).
        * ``supply_shock``: scales every holding by ``multiplier``, rounding down.
          Open asks are cancelled first.
        * ``price_shock``: scales the *fundamental value* by ``multiplier``. It
          never sets the market price, which only moves when agents trade.
        * ``clearing_mode``: ``mode``.
        """
        handlers: dict[str, Callable[..., dict[str, Any]]] = {
            "tax": self._set_tax,
            "stimulus": self._stimulus,
            "supply_shock": self._supply_shock,
            "price_shock": self._price_shock,
            "clearing_mode": self._set_clearing_mode,
        }
        if kind not in handlers:
            raise ValueError(f"unknown intervention: {kind}")
        try:
            effect = handlers[kind](**params)
        except TypeError as exc:
            raise ValueError(f"invalid parameters for {kind}") from exc
        self.ledger.check()
        record = InterventionRecord(self.step_count, kind, dict(params), effect)
        self.interventions.append(record)
        return record

    def _set_tax(self, rate_bps: int, redistribute: bool | None = None) -> dict[str, Any]:
        if not 0 <= rate_bps <= 10_000:
            raise ValueError("rate_bps must be between 0 and 10000")
        previous, self.book.tax_bps = self.book.tax_bps, int(rate_bps)
        if redistribute is not None:
            self.redistribute_tax = redistribute
        return {
            "previous_bps": previous,
            "rate_bps": self.book.tax_bps,
            "redistribute": self.redistribute_tax,
        }

    def _stimulus(self, amount: int, target: str = "all") -> dict[str, Any]:
        if target not in ("all", "bottom"):
            raise ValueError("target must be 'all' or 'bottom'")
        if amount <= 0:
            raise ValueError("amount must be positive")
        ids = list(self.agents)
        if target == "bottom":
            ids.sort(key=lambda i: self.ledger.accounts[i].net_worth(self.mark_price))
            ids = ids[: max(1, len(ids) // 2)]
        return {"minted": self.ledger.mint_transfer(ids, amount), "recipients": len(ids)}

    def _supply_shock(self, multiplier: float) -> dict[str, Any]:
        if not 0 <= multiplier <= 10:
            raise ValueError("multiplier must be between 0 and 10")
        cancelled = change = 0
        for agent_id in self.agents:
            cancelled += self.book.cancel_all(agent_id, "sell")
            change += self.ledger.scale_inventory(agent_id, round(multiplier * 1000), 1000)
        return {"units_changed": change, "asks_cancelled": cancelled}

    def _price_shock(self, multiplier: float) -> dict[str, Any]:
        if not 0.1 <= multiplier <= 10:
            raise ValueError("multiplier must be between 0.1 and 10")
        ratio = self._fundamental_mean * multiplier / self.config.initial_price
        if not 1 / MAX_FUNDAMENTAL_RATIO <= ratio <= MAX_FUNDAMENTAL_RATIO:
            raise ValueError("cumulative price shocks are limited to a factor of 100")
        before = round(self.fundamental)
        self._fundamental_mean *= multiplier
        return {"fundamental_before": before, "fundamental_after": round(self.fundamental)}

    def _set_clearing_mode(self, mode: ClearingMode) -> dict[str, Any]:
        if mode not in CLEARING_MODES:
            raise ValueError(f"unknown clearing mode: {mode}")
        previous, self.clearing_mode = self.clearing_mode, mode
        return {"previous": previous, "mode": mode}

    # Reproducibility --------------------------------------------------------

    def digest(self) -> str:
        """SHA-256 of all trades, history and balances. Equal runs give equal digests."""
        payload = {
            "trades": [asdict(t) for t in self.trades],
            "history": [asdict(r) for r in self.history],
            "accounts": [asdict(a) for a in self.ledger.accounts.values()],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
