"""Accounts, reservations and conservation of money and assets.

Money and units change hands only through :class:`Ledger`. Two identities hold
after every operation, and :meth:`Ledger.check` verifies them:

* ``sum(cash) + treasury == initial_cash + minted``
* ``sum(inventory) == initial_units + issued - destroyed``

For every account, exactly:

``net_worth - initial_net_worth == realized + unrealized + transfers``
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from axiom.core.config import tax_on


class AccountingError(RuntimeError):
    """An operation would break a balance constraint or a conservation law."""


@dataclass
class Account:
    """Balances of one agent. Reserved amounts are part of the totals."""

    agent_id: str
    cash: int
    inventory: int
    cost_basis: int  # total cost, in cents, of the units currently held
    initial_net_worth: int
    reserved_cash: int = 0
    reserved_inventory: int = 0
    realized_pnl: int = 0
    transfers: int = 0  # stimulus and tax dividends received
    taxes_paid: int = 0
    traded_units: int = 0
    traded_notional: int = 0
    num_fills: int = 0

    @property
    def available_cash(self) -> int:
        return self.cash - self.reserved_cash

    @property
    def available_inventory(self) -> int:
        return self.inventory - self.reserved_inventory

    def net_worth(self, mark: int) -> int:
        return self.cash + self.inventory * mark

    def unrealized_pnl(self, mark: int) -> int:
        return self.inventory * mark - self.cost_basis

    def trading_value(self, mark: int) -> int:
        """Net worth excluding transfers, so stimulus is not mistaken for skill."""
        return self.net_worth(mark) - self.transfers

    def trading_return(self, mark: int) -> float:
        if self.initial_net_worth == 0:
            return 0.0
        return self.trading_value(mark) / self.initial_net_worth - 1.0

    def _remove_basis(self, units: int) -> int:
        """Release average-cost basis for ``units``; exact when all units leave."""
        removed = self.cost_basis * units // self.inventory
        self.cost_basis -= removed
        return removed


class Ledger:
    """Owns every account and the treasury."""

    def __init__(self) -> None:
        self.accounts: dict[str, Account] = {}
        self.treasury = 0
        self.initial_cash = 0
        self.initial_units = 0
        self.minted = 0
        self.issued = 0
        self.destroyed = 0
        self.total_tax = 0
        self.total_redistributed = 0

    def open_account(self, agent_id: str, cash: int, inventory: int, price: int) -> Account:
        if agent_id in self.accounts:
            raise ValueError(f"duplicate account: {agent_id}")
        if cash < 0 or inventory < 0:
            raise ValueError("opening balances must be non-negative")
        account = Account(agent_id, cash, inventory, inventory * price, cash + inventory * price)
        self.accounts[agent_id] = account
        self.initial_cash += cash
        self.initial_units += inventory
        return account

    # Reservations -----------------------------------------------------------

    def reserve_cash(self, agent_id: str, amount: int) -> bool:
        account = self.accounts[agent_id]
        if amount < 0 or account.available_cash < amount:
            return False
        account.reserved_cash += amount
        return True

    def reserve_inventory(self, agent_id: str, units: int) -> bool:
        account = self.accounts[agent_id]
        if units < 0 or account.available_inventory < units:
            return False
        account.reserved_inventory += units
        return True

    def release_cash(self, agent_id: str, amount: int) -> None:
        account = self.accounts[agent_id]
        if not 0 <= amount <= account.reserved_cash:
            raise AccountingError(f"{agent_id}: releasing more cash than reserved")
        account.reserved_cash -= amount

    def release_inventory(self, agent_id: str, units: int) -> None:
        account = self.accounts[agent_id]
        if not 0 <= units <= account.reserved_inventory:
            raise AccountingError(f"{agent_id}: releasing more inventory than reserved")
        account.reserved_inventory -= units

    # Settlement -------------------------------------------------------------

    def settle(
        self, buyer_id: str, seller_id: str, price: int, limit: int, units: int, tax_bps: int
    ) -> int:
        """Settle a fill at ``price`` against a bid reserved at ``limit``. Returns the tax.

        The seller pays the tax out of proceeds. The buyer gets back the difference
        between the reserved limit and the execution price. Balances are validated
        here, at execution time, before anything is changed.
        """
        buyer, seller = self.accounts[buyer_id], self.accounts[seller_id]
        notional = price * units
        if buyer_id == seller_id:
            raise AccountingError(f"{buyer_id}: self-trade")
        if units <= 0 or price <= 0 or price > limit:
            raise AccountingError("invalid fill")
        if buyer.reserved_cash < limit * units or buyer.cash < notional:
            raise AccountingError(f"{buyer_id}: insufficient cash at execution")
        if seller.reserved_inventory < units or seller.inventory < units:
            raise AccountingError(f"{seller_id}: insufficient inventory at execution")

        tax = tax_on(notional, tax_bps)
        basis = seller._remove_basis(units)

        buyer.reserved_cash -= limit * units
        buyer.cash -= notional
        buyer.inventory += units
        buyer.cost_basis += notional

        seller.reserved_inventory -= units
        seller.inventory -= units
        seller.cash += notional - tax
        seller.realized_pnl += notional - tax - basis
        seller.taxes_paid += tax

        self.treasury += tax
        self.total_tax += tax
        for account in (buyer, seller):
            account.traded_units += units
            account.traded_notional += notional
            account.num_fills += 1
        return tax

    # Policy operations ------------------------------------------------------

    def mint_transfer(self, agent_ids: Iterable[str], amount: int) -> int:
        """Create ``amount`` new cents for each agent (stimulus). Returns the total."""
        if amount < 0:
            raise ValueError("stimulus must be non-negative")
        total = 0
        for agent_id in agent_ids:
            account = self.accounts[agent_id]
            account.cash += amount
            account.transfers += amount
            total += amount
        self.minted += total
        return total

    def redistribute_treasury(self) -> int:
        """Pay the treasury out equally. The indivisible remainder stays in it."""
        if not self.accounts:
            return 0
        share = self.treasury // len(self.accounts)
        for account in self.accounts.values():
            account.cash += share
            account.transfers += share
        paid = share * len(self.accounts)
        self.treasury -= paid
        self.total_redistributed += paid
        return paid

    def scale_inventory(self, agent_id: str, numerator: int, denominator: int) -> int:
        """Scale one agent's holdings, rounding down. Returns the change in units.

        Destroyed units are written off as a realized loss; issued units enter
        at zero cost.
        """
        account = self.accounts[agent_id]
        if account.reserved_inventory:
            raise AccountingError(f"{agent_id}: cancel open asks before scaling inventory")
        target = account.inventory * numerator // denominator
        change = target - account.inventory
        if change < 0:
            account.realized_pnl -= account._remove_basis(-change)
            self.destroyed -= change
        else:
            self.issued += change
        account.inventory = target
        return change

    # Verification -----------------------------------------------------------

    def check(self) -> None:
        """Raise :class:`AccountingError` if any invariant is broken."""
        accounts = self.accounts.values()
        if sum(a.cash for a in accounts) + self.treasury != self.initial_cash + self.minted:
            raise AccountingError("money is not conserved")
        units = self.initial_units + self.issued - self.destroyed
        if sum(a.inventory for a in accounts) != units:
            raise AccountingError("assets are not conserved")
        for a in accounts:
            if not 0 <= a.reserved_cash <= a.cash:
                raise AccountingError(f"{a.agent_id}: bad cash balance")
            if not 0 <= a.reserved_inventory <= a.inventory:
                raise AccountingError(f"{a.agent_id}: bad inventory balance")
