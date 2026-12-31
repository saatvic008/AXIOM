import pytest

from axiom.core.config import tax_on
from axiom.core.ledger import AccountingError, Ledger


@pytest.fixture
def ledger():
    ledger = Ledger()
    ledger.open_account("a", 1000, 10, 100)
    ledger.open_account("b", 1000, 10, 100)
    return ledger


def fill(ledger, price=100, limit=100, units=2, tax_bps=0):
    assert ledger.reserve_cash("a", limit * units)
    assert ledger.reserve_inventory("b", units)
    return ledger.settle("a", "b", price, limit, units, tax_bps)


def test_settlement_moves_cash_units_and_tax(ledger):
    tax = fill(ledger, price=90, limit=100, units=2, tax_bps=1000)
    a, b = ledger.accounts["a"], ledger.accounts["b"]
    assert tax == 18
    assert (a.cash, a.inventory, a.reserved_cash) == (820, 12, 0)
    assert (b.cash, b.inventory, b.reserved_inventory) == (1162, 8, 0)
    assert ledger.treasury == ledger.total_tax == b.taxes_paid == 18
    ledger.check()


def test_reservations_block_double_spending(ledger):
    assert ledger.reserve_cash("a", 700)
    assert not ledger.reserve_cash("a", 301)
    assert ledger.reserve_cash("a", 300)
    assert ledger.accounts["a"].available_cash == 0
    assert ledger.reserve_inventory("b", 10)
    assert not ledger.reserve_inventory("b", 1)


def test_settlement_validates_balances_at_execution(ledger):
    with pytest.raises(AccountingError, match="insufficient cash"):
        ledger.settle("a", "b", 100, 100, 1, 0)
    ledger.reserve_cash("a", 100)
    with pytest.raises(AccountingError, match="insufficient inventory"):
        ledger.settle("a", "b", 100, 100, 1, 0)
    assert ledger.accounts["a"].cash == 1000  # nothing changed


def test_self_trade_and_price_above_limit_are_refused(ledger):
    ledger.reserve_cash("a", 500)
    ledger.reserve_inventory("a", 1)
    ledger.reserve_inventory("b", 1)
    with pytest.raises(AccountingError, match="self-trade"):
        ledger.settle("a", "a", 100, 100, 1, 0)
    with pytest.raises(AccountingError, match="invalid fill"):
        ledger.settle("a", "b", 101, 100, 1, 0)


def test_cannot_release_more_than_reserved(ledger):
    with pytest.raises(AccountingError):
        ledger.release_cash("a", 1)
    with pytest.raises(AccountingError):
        ledger.release_inventory("a", 1)


def test_realized_and_unrealized_pnl(ledger):
    fill(ledger, price=120, limit=120, units=5, tax_bps=1000)
    b = ledger.accounts["b"]
    # Proceeds 600, tax 60, average cost 500.
    assert b.realized_pnl == 40
    assert b.cost_basis == 500
    assert b.unrealized_pnl(120) == 100
    a = ledger.accounts["a"]
    assert a.realized_pnl == 0
    assert a.unrealized_pnl(120) == 10 * 20


def test_stimulus_is_minted_and_excluded_from_trading_returns(ledger):
    ledger.mint_transfer(["a"], 500)
    a = ledger.accounts["a"]
    assert (a.cash, a.transfers, ledger.minted) == (1500, 500, 500)
    assert a.trading_return(100) == 0.0
    ledger.check()


def test_redistribution_keeps_the_remainder_in_the_treasury(ledger):
    fill(ledger, units=1, tax_bps=100)
    fill(ledger, units=2, tax_bps=100)
    assert ledger.treasury == 3
    assert ledger.redistribute_treasury() == 2
    assert ledger.treasury == 1
    ledger.check()


def test_supply_changes_are_recorded(ledger):
    assert ledger.scale_inventory("a", 500, 1000) == -5
    assert ledger.accounts["a"].realized_pnl == -500
    assert ledger.scale_inventory("b", 1500, 1000) == 5
    assert ledger.accounts["b"].cost_basis == 1000
    assert (ledger.destroyed, ledger.issued) == (5, 5)
    ledger.check()


def test_supply_change_requires_released_inventory(ledger):
    ledger.reserve_inventory("a", 1)
    with pytest.raises(AccountingError):
        ledger.scale_inventory("a", 1, 2)


@pytest.mark.parametrize(
    ("field", "message"),
    [("cash", "money"), ("inventory", "assets"), ("reserved_cash", "bad cash")],
)
def test_check_detects_corruption(ledger, field, message):
    setattr(ledger.accounts["a"], field, 5000)
    with pytest.raises(AccountingError, match=message):
        ledger.check()


def test_tax_rounds_half_up_and_is_bounded():
    assert tax_on(50, 100) == 1
    assert tax_on(49, 100) == 0
    assert tax_on(123, 10_000) == 123


def test_invalid_accounts_are_refused(ledger):
    with pytest.raises(ValueError):
        ledger.open_account("a", 1, 1, 1)
    with pytest.raises(ValueError):
        ledger.open_account("c", -1, 1, 1)
