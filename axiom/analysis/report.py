"""Structured summaries and files for a finished simulation."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from axiom.analysis.metrics import max_drawdown, top_share, volatility
from axiom.core.simulation import Simulation


def summarize_run(sim: Simulation) -> dict[str, Any]:
    """Summary of a run. Money is in currency units, not cents."""
    ledger, mark = sim.ledger, sim.mark_price
    prices = [sim.config.initial_price, *(r.price for r in sim.history)]
    worth = [a.net_worth(mark) for a in ledger.accounts.values()]
    groups: dict[str, list[str]] = {}
    for agent_id, agent in sim.agents.items():
        groups.setdefault(agent.kind, []).append(agent_id)
    by_kind = {}
    for kind, ids in groups.items():
        accounts = [ledger.accounts[i] for i in ids]
        n = len(accounts)
        by_kind[kind] = {
            "agents": n,
            "mean_net_worth": sum(a.net_worth(mark) for a in accounts) / n / 100,
            "mean_trading_return": sum(a.trading_return(mark) for a in accounts) / n,
            "mean_realized_pnl": sum(a.realized_pnl for a in accounts) / n / 100,
            "mean_unrealized_pnl": sum(a.unrealized_pnl(mark) for a in accounts) / n / 100,
            "mean_tax_paid": sum(a.taxes_paid for a in accounts) / n / 100,
            "mean_inventory": sum(a.inventory for a in accounts) / n,
        }
    return {
        "config": sim.config.to_dict(),
        "digest": sim.digest(),
        "steps": sim.step_count,
        "market": {
            "final_price": sim.book.last_price / 100,
            "min_price": min(prices) / 100,
            "max_price": max(prices) / 100,
            "return_volatility": volatility(prices),
            "max_drawdown": max_drawdown(prices),
            "trades": len(sim.trades),
            "volume": sum(t.quantity for t in sim.trades),
        },
        "wealth": {
            "initial_gini": sim.initial_gini,
            "final_gini": sim.current_gini(),
            "top_10_percent_share": top_share(worth),
            "by_strategy": by_kind,
        },
        "accounting": {
            "initial_cash": ledger.initial_cash / 100,
            "minted": ledger.minted / 100,
            "treasury": ledger.treasury / 100,
            "tax_collected": ledger.total_tax / 100,
            "tax_redistributed": ledger.total_redistributed / 100,
            "initial_units": ledger.initial_units,
            "units_issued": ledger.issued,
            "units_destroyed": ledger.destroyed,
        },
        "interventions": [asdict(i) for i in sim.interventions],
    }


def write_run(sim: Simulation, output_dir: str | Path) -> dict[str, Any]:
    """Write ``summary.json``, ``market.csv`` and ``trades.csv`` (prices in cents)."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary = summarize_run(sim)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    market = [{k: v for k, v in asdict(r).items() if k != "net_worth_by_kind"} for r in sim.history]
    for name, rows in (("market.csv", market), ("trades.csv", [asdict(t) for t in sim.trades])):
        with open(output / name, "w", newline="") as handle:
            if rows:
                writer = csv.DictWriter(handle, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    return summary
