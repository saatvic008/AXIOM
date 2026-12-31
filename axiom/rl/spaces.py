"""Observation and action encoding, shared by training, evaluation and the live demo.

Depends on NumPy only, so a trained policy runs without Ray or PyTorch.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from axiom.core.agents import OrderIntent, moving_average
from axiom.core.config import BPS
from axiom.core.orderbook import Side

if TYPE_CHECKING:
    from axiom.core.simulation import Simulation

SIZES = (1, 3, 5)
# Offset from the last price, in the direction that makes the order more likely to fill.
OFFSETS = (0.01, -0.01)  # aggressive: may cross the spread; passive: waits in the book
NUM_SIGNALS = 4  # 0 = no coalition, 1..3 = coalition label

# Trade action 0 is "hold"; the rest enumerate side x offset x size.
TRADE_ACTIONS: tuple[tuple[Side, float, int] | None, ...] = (
    None,
    *(("buy", offset, size) for offset in OFFSETS for size in SIZES),
    *(("sell", offset, size) for offset in OFFSETS for size in SIZES),
)
ACTION_DIMS = (len(TRADE_ACTIONS), NUM_SIGNALS)

OBSERVATION_FIELDS = (
    "price_vs_ma5",
    "price_vs_ma20",
    "price_vs_initial",
    "last_return",
    "volatility_10",
    "relative_spread",
    "book_imbalance",
    "mark_vs_last",
    "available_cash_share",
    "inventory_share",
    "reserved_cash_share",
    "net_worth_vs_initial",
    "tax_rate",
    "coalition_1_share",
    "coalition_2_share",
    "coalition_3_share",
)
OBSERVATION_SIZE = len(OBSERVATION_FIELDS)
OBSERVATION_LIMIT = 5.0

# Rough scales that bring typical values near unit range.
_SCALES = np.array([20, 20, 5, 20, 20, 20, 1, 20, 1, 1, 1, 2, 20, 1, 1, 1], dtype=np.float64)


def _log_ratio(a: float, b: float) -> float:
    return math.log(max(a, 1.0) / max(b, 1.0))


def observe(
    sim: Simulation, agent_id: str, signals: Mapping[str, int] | None = None
) -> NDArray[np.float32]:
    """Observation of one agent: public market data, its own account, others' signals.

    The latent fundamental value is deliberately not included.
    """
    account = sim.ledger.accounts[agent_id]
    closes, book, mark = sim.closes, sim.book, sim.mark_price
    last = book.last_price
    recent = closes[-11:]
    returns = [_log_ratio(b, a) for a, b in itertools.pairwise(recent)]
    mean = sum(returns) / len(returns) if returns else 0.0
    vol = math.sqrt(sum((r - mean) ** 2 for r in returns) / len(returns)) if returns else 0.0
    spread = 0.0
    if book.best_bid is not None and book.best_ask is not None:
        spread = (book.best_ask - book.best_bid) / last
    bid_depth, ask_depth = book.depth("buy"), book.depth("sell")
    depth = bid_depth + ask_depth
    worth = max(account.net_worth(mark), 1)

    others = [s for a, s in (signals or {}).items() if a != agent_id]
    shares = [others.count(k) / len(others) if others else 0.0 for k in range(1, NUM_SIGNALS)]

    raw = np.array(
        [
            _log_ratio(last, moving_average(closes, 5)),
            _log_ratio(last, moving_average(closes, 20)),
            _log_ratio(last, sim.config.initial_price),
            returns[-1] if returns else 0.0,
            vol,
            spread,
            (bid_depth - ask_depth) / depth if depth else 0.0,
            _log_ratio(mark, last),
            account.available_cash / worth,
            account.inventory * mark / worth,
            account.reserved_cash / worth,
            _log_ratio(worth, max(account.initial_net_worth, 1)),
            book.tax_bps / BPS,
            *shares,
        ],
        dtype=np.float64,
    )
    scaled = np.clip(raw * _SCALES, -OBSERVATION_LIMIT, OBSERVATION_LIMIT)
    return scaled.astype(np.float32)


def decode_action(sim: Simulation, agent_id: str, trade_action: int) -> OrderIntent | None:
    """Turn a trade action into an order the agent can back, or ``None`` to hold.

    The size is cut to what the agent can fund. Funds behind its open orders
    count as available because the simulation cancels those orders first.
    """
    if not 0 <= trade_action < len(TRADE_ACTIONS):
        raise ValueError(f"trade action out of range: {trade_action}")
    choice = TRADE_ACTIONS[trade_action]
    if choice is None:
        return None
    side, offset, size = choice
    direction = 1 if side == "buy" else -1
    price = max(1, round(sim.book.last_price * (1 + direction * offset)))
    account = sim.ledger.accounts[agent_id]
    quantity = min(size, account.cash // price if side == "buy" else account.inventory)
    return OrderIntent(side, price, quantity) if quantity > 0 else None
