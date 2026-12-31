"""Property-based tests: invariants that must hold for any sequence of events."""

from hypothesis import given, settings
from hypothesis import strategies as st

from axiom.core import Simulation, SimulationConfig
from axiom.core.ledger import Ledger
from axiom.core.orderbook import OrderBook

AGENTS = ["a", "b", "c", "d"]
orders = st.tuples(
    st.sampled_from(AGENTS),
    st.sampled_from(["buy", "sell"]),
    st.integers(80, 120),
    st.integers(1, 6),
)
events = st.lists(
    st.one_of(
        st.tuples(st.just("order"), orders),
        st.tuples(st.just("cancel"), st.integers(1, 30)),
        st.tuples(st.just("tick"), st.none()),
        st.tuples(st.just("tax"), st.integers(0, 10_000)),
        st.tuples(st.just("auction"), st.none()),
        st.tuples(st.just("redistribute"), st.none()),
        st.tuples(st.just("mint"), st.integers(0, 500)),
        st.tuples(st.just("supply"), st.integers(0, 3000)),
    ),
    max_size=60,
)


def new_book():
    ledger = Ledger()
    for name in AGENTS:
        ledger.open_account(name, 1_500, 12, 100)
    return OrderBook(ledger, 100)


def check_book(book):
    ledger = book.ledger
    ledger.check()
    for agent_id, account in ledger.accounts.items():
        own = book.orders_of(agent_id)
        # Reservations are exactly what the open orders need.
        assert account.reserved_cash == sum(o.price * o.remaining for o in own if o.side == "buy")
        assert account.reserved_inventory == sum(o.remaining for o in own if o.side == "sell")
        assert (account.cost_basis > 0) <= (account.inventory > 0)
        # Accounting identity for profit and loss.
        mark = 97
        gain = account.net_worth(mark) - account.initial_net_worth
        assert gain == account.realized_pnl + account.unrealized_pnl(mark) + account.transfers
    for side in (book.bids, book.asks):
        assert [o.key for o in side] == sorted(o.key for o in side)
        assert all(0 < o.remaining <= o.quantity for o in side)


@given(events, st.sampled_from(["double_auction", "call_auction"]))
@settings(max_examples=300, deadline=None)
def test_accounting_survives_any_event_sequence(sequence, mode):
    book = new_book()
    step = 0
    for kind, value in sequence:
        if kind == "order":
            agent, side, price, quantity = value
            book.submit(agent, side, price, quantity, ttl=3, mode=mode)
        elif kind == "cancel":
            book.cancel(value)
        elif kind == "tick":
            step += 1
            book.begin_step(step)
        elif kind == "tax":
            book.tax_bps = value
        elif kind == "auction":
            book.run_call_auction()
        elif kind == "redistribute":
            book.ledger.redistribute_treasury()
        elif kind == "mint":
            book.ledger.mint_transfer(["a", "b"], value)
        elif kind == "supply":
            book.cancel_all("c", "sell")
            book.ledger.scale_inventory("c", value, 1000)
        check_book(book)
        assert all(t.buyer_id != t.seller_id for t in book.trades)
        if mode == "double_auction" and book.bids and book.asks:
            assert book.best_bid < book.best_ask


@given(st.lists(orders, max_size=25), st.integers(80, 120))
@settings(max_examples=300, deadline=None)
def test_call_auction_matches_its_definition(batch, reference):
    """Compare with brute force over every integer price."""
    book = new_book()
    book.last_price = reference
    for agent, side, price, quantity in batch:
        book.submit(agent, side, price, quantity, ttl=3, mode="call_auction")
    bids = [(o.price, o.remaining) for o in book.bids]
    asks = [(o.price, o.remaining) for o in book.asks]

    def rank(price):
        demand = sum(q for p, q in bids if p >= price)
        supply = sum(q for p, q in asks if p <= price)
        return (-min(demand, supply), abs(demand - supply), abs(price - reference), price)

    best = min(rank(p) for p in range(70, 131))
    result = book.call_auction_price()
    if best[0] == 0:
        assert result is None
    else:
        assert result == (best[3], -best[0])
    book.run_call_auction()
    assert sum(t.quantity for t in book.trades) == -best[0]
    assert all(t.price == best[3] for t in book.trades)
    assert not (book.bids and book.asks and book.best_bid >= book.best_ask)
    check_book(book)


@given(
    st.integers(0, 2**32),
    st.integers(0, 6),
    st.integers(0, 6),
    st.integers(2, 6),
    st.sampled_from(["double_auction", "call_auction"]),
    st.integers(0, 2_000),
    st.booleans(),
)
@settings(max_examples=30, deadline=None)
def test_simulation_conserves_money_and_units(seed, trend, contrarian, rand, mode, tax, share):
    config = SimulationConfig(
        num_random=rand,
        num_trend=trend,
        num_contrarian=contrarian,
        clearing_mode=mode,
        tax_bps=tax,
        redistribute_tax=share,
        seed=seed,
    )
    sim = Simulation(config)
    sim.run(30)
    n = len(sim.agents)
    accounts = sim.ledger.accounts.values()
    assert sum(a.cash for a in accounts) + sim.ledger.treasury == n * config.initial_cash
    assert sum(a.inventory for a in accounts) == n * config.initial_inventory
    assert min(a.cash for a in accounts) >= 0
    assert sum(t.tax for t in sim.trades) == sim.ledger.total_tax
    assert all(0 <= r.gini < 1 for r in sim.history)
