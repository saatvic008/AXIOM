import pytest

from axiom.core.ledger import Ledger
from axiom.core.orderbook import OrderBook


@pytest.fixture
def book():
    ledger = Ledger()
    for name in "abcd":
        ledger.open_account(name, 100_000, 50, 100)
    return OrderBook(ledger, reference_price=100)


def fills(book):
    return [(t.buyer_id, t.seller_id, t.price, t.quantity) for t in book.trades]


def test_trade_executes_at_the_resting_price(book):
    book.submit("a", "sell", 95, 2, ttl=5)
    book.submit("b", "buy", 105, 2, ttl=5)
    assert fills(book) == [("b", "a", 95, 2)]
    # The buyer is refunded the difference to its limit.
    assert book.ledger.accounts["b"].cash == 100_000 - 190
    assert book.ledger.accounts["b"].reserved_cash == 0
    assert book.last_price == 95


def test_price_then_time_priority(book):
    book.submit("a", "sell", 101, 1, ttl=5)
    book.submit("b", "sell", 100, 1, ttl=5)
    book.submit("c", "sell", 100, 1, ttl=5)
    book.submit("d", "buy", 101, 3, ttl=5)
    assert fills(book) == [("d", "b", 100, 1), ("d", "c", 100, 1), ("d", "a", 101, 1)]


def test_partial_fill_leaves_the_remainder_reserved(book):
    order = book.submit("a", "sell", 100, 5, ttl=5)
    book.submit("b", "buy", 100, 2, ttl=5)
    assert order.remaining == 3
    assert book.ledger.accounts["a"].reserved_inventory == 3
    big = book.submit("b", "buy", 100, 10, ttl=5)
    assert big.remaining == 7
    assert book.best_ask is None
    assert book.best_bid == 100
    assert book.ledger.accounts["b"].reserved_cash == 700


def test_non_crossing_orders_rest(book):
    book.submit("a", "sell", 101, 1, ttl=5)
    book.submit("b", "buy", 99, 1, ttl=5)
    assert not book.trades
    assert (book.best_bid, book.best_ask) == (99, 101)


def test_unfunded_orders_are_rejected_without_side_effects(book):
    own = book.submit("a", "sell", 100, 50, ttl=5)
    assert book.submit("a", "sell", 100, 1, ttl=5) is None
    # Would also cross its own ask, which must survive the rejection.
    assert book.submit("a", "buy", 100, 2_000, ttl=5) is None
    assert book.get(own.order_id) is own


def test_cancel_releases_reservations(book):
    order = book.submit("a", "buy", 90, 3, ttl=5)
    assert book.cancel(order.order_id)
    assert not book.cancel(order.order_id)
    assert book.ledger.accounts["a"].reserved_cash == 0
    book.submit("a", "buy", 90, 1, ttl=5)
    book.submit("a", "sell", 110, 1, ttl=5)
    assert book.cancel_all("a", "sell") == 1
    assert book.cancel_all("a") == 1


def test_orders_expire(book):
    book.begin_step(1)
    book.submit("a", "buy", 90, 1, ttl=2)
    assert book.begin_step(2) == 0
    assert book.begin_step(3) == 1
    assert book.ledger.accounts["a"].reserved_cash == 0


@pytest.mark.parametrize("mode", ["double_auction", "call_auction"])
def test_self_trading_is_prevented(book, mode):
    ask = book.submit("a", "sell", 100, 2, ttl=5, mode=mode)
    book.submit("b", "sell", 101, 1, ttl=5, mode=mode)
    book.submit("a", "buy", 101, 1, ttl=5, mode=mode)
    book.run_call_auction()
    assert book.get(ask.order_id) is None
    assert [t[:2] for t in fills(book)] == [("a", "b")]


def test_tax_change_applies_to_later_fills(book):
    book.submit("a", "sell", 100, 2, ttl=5)
    book.tax_bps = 1000
    book.submit("b", "buy", 100, 1, ttl=5)
    assert book.trades[0].tax == 10


def test_call_auction_uses_one_price_and_maximizes_volume(book):
    for agent, side, price, quantity in [
        ("a", "buy", 110, 3),
        ("b", "buy", 100, 2),
        ("c", "sell", 90, 2),
        ("d", "sell", 100, 3),
    ]:
        book.submit(agent, side, price, quantity, ttl=5, mode="call_auction")
    assert not book.trades
    book.run_call_auction()
    assert {t.price for t in book.trades} == {100}
    assert sum(t.quantity for t in book.trades) == 5


def test_call_auction_tie_breaks_on_reference_price(book):
    book.submit("a", "buy", 120, 2, ttl=5, mode="call_auction")
    book.submit("b", "sell", 80, 2, ttl=5, mode="call_auction")
    assert book.call_auction_price() == (100, 2)  # any price in [80, 120] clears 2


def test_call_auction_without_overlap(book):
    assert book.call_auction_price() is None
    book.submit("a", "buy", 90, 1, ttl=5, mode="call_auction")
    book.submit("b", "sell", 95, 1, ttl=5, mode="call_auction")
    book.run_call_auction()
    assert not book.trades


@pytest.mark.parametrize(
    "bad", [("x", 1, 1, 1), ("buy", 0, 1, 1), ("buy", 1, 0, 1), ("buy", 1, 1, 0)]
)
def test_malformed_orders_raise(book, bad):
    side, price, quantity, ttl = bad
    with pytest.raises(ValueError):
        book.submit("a", side, price, quantity, ttl)
