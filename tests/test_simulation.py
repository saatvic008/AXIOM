import subprocess
import sys

import pytest

from axiom.core import Simulation, SimulationConfig
from axiom.core.agents import OrderIntent


def run(steps=60, **config):
    sim = Simulation(SimulationConfig(**config))
    sim.run(steps)
    return sim


def test_same_seed_same_run_across_processes():
    digest = run(seed=7).digest()
    assert run(seed=7).digest() == digest
    assert run(seed=8).digest() != digest
    code = (
        "from axiom.core import *;"
        "s=Simulation(SimulationConfig(seed=7));s.run(60);print(s.digest())"
    )
    for hash_seed in ("1", "2"):
        out = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={"PYTHONHASHSEED": hash_seed, "PYTHONPATH": "."},
        )
        assert out.stdout.strip() == digest


def test_market_trades_and_tracks_the_fundamental():
    sim = run(steps=300)
    assert sum(r.num_trades for r in sim.history) > 100
    gaps = [abs(r.price / r.fundamental - 1) for r in sim.history]
    assert sum(gaps) / len(gaps) < 0.1


def test_random_streams_do_not_depend_on_who_fills_a_slot():
    """Paired experiments need background agents to see the same draws."""
    config = SimulationConfig(num_rl=2, seed=3)
    a, b = Simulation(config, "hold"), Simulation(config, "contrarian")
    a.run(20)
    b.run(20)
    assert [r.fundamental for r in a.history] == [r.fundamental for r in b.history]
    assert a.agents["random-0"].rng.random() == b.agents["random-0"].rng.random()
    assert a._order_rng.random() == b._order_rng.random()


def test_trend_and_contrarian_take_opposite_sides():
    sim = Simulation(SimulationConfig(num_random=2, num_trend=1, num_contrarian=1))
    sim.closes = [9_000] * 20
    trend, contrarian = sim.agents["trend-0"], sim.agents["contrarian-0"]
    assert trend.decide(sim._view(trend)).side == "buy"
    assert contrarian.decide(sim._view(contrarian)).side == "sell"
    sim.closes = [10_000] * 20
    assert trend.decide(sim._view(trend)) is None
    sim.closes = [11_000] * 20
    assert trend.decide(sim._view(trend)).side == "sell"
    sim.closes = [11_000]
    assert trend.decide(sim._view(trend)) is None


def test_external_orders_replace_previous_ones():
    sim = Simulation(SimulationConfig(num_random=2, num_trend=0, num_contrarian=0, num_rl=1))
    sim.step({"slot-0": OrderIntent("buy", 5_000, 1)})
    assert len(sim.book.orders_of("slot-0")) == 1
    sim.step({"slot-0": None})
    assert sim.book.orders_of("slot-0") == []
    with pytest.raises(ValueError, match="not an external agent"):
        sim.step({"random-0": None})


def test_small_print_cannot_revalue_a_portfolio():
    sim = run(steps=30, num_rl=2)
    before = sim.mark_price
    sim._recent_flow.append((before * 3 * 1, 1))  # one unit at triple the price
    total = sum(units for _, units in sim._recent_flow)
    assert sum(v for v, _ in sim._recent_flow) / total < before * 1.1


@pytest.mark.parametrize("mode", ["double_auction", "call_auction"])
def test_interventions_have_exact_accounting(mode):
    sim = run(clearing_mode=mode, steps=30)
    n = len(sim.agents)

    record = sim.intervene("stimulus", amount=5_000, target="bottom")
    assert record.effect == {"minted": 5_000 * (n // 2), "recipients": n // 2}
    assert sim.ledger.minted == record.effect["minted"]

    units = sum(a.inventory for a in sim.ledger.accounts.values())
    change = sim.intervene("supply_shock", multiplier=0.5).effect["units_changed"]
    assert sum(a.inventory for a in sim.ledger.accounts.values()) == units + change
    assert change < 0
    assert sim.ledger.destroyed == -change

    price, value = sim.book.last_price, sim.fundamental
    sim.intervene("price_shock", multiplier=0.8)
    assert sim.book.last_price == price  # prices only move through trades
    assert sim.fundamental == pytest.approx(value * 0.8)

    sim.intervene("tax", rate_bps=200, redistribute=True)
    sim.run(20)
    assert sim.ledger.total_tax > 0
    assert sim.ledger.treasury < n  # only the indivisible remainder is left
    sim.intervene("clearing_mode", mode="double_auction")
    sim.run(5)
    assert len(sim.interventions) == 5


def test_price_shock_moves_the_market():
    base, shocked = run(steps=50), run(steps=50)
    shocked.intervene("price_shock", multiplier=0.6)
    base.run(60)
    shocked.run(60)
    assert shocked.book.last_price < 0.8 * base.book.last_price


@pytest.mark.parametrize(
    ("kind", "params"),
    [
        ("nope", {}),
        ("tax", {"rate_bps": -1}),
        ("tax", {"wrong": 1}),
        ("stimulus", {"amount": 0}),
        ("stimulus", {"amount": 1, "target": "x"}),
        ("supply_shock", {"multiplier": -1}),
        ("price_shock", {"multiplier": 0}),
        ("clearing_mode", {"mode": "x"}),
    ],
)
def test_invalid_interventions_change_nothing(kind, params):
    sim = run(steps=5)
    before = sim.digest()
    with pytest.raises(ValueError):
        sim.intervene(kind, **params)
    assert sim.digest() == before
    assert not sim.interventions


def test_cumulative_price_shocks_are_bounded():
    sim = run(steps=1)
    sim.intervene("price_shock", multiplier=10)
    sim.intervene("price_shock", multiplier=10)
    with pytest.raises(ValueError, match="cumulative"):
        sim.intervene("price_shock", multiplier=10)


@pytest.mark.parametrize(
    "bad",
    [
        {"num_random": -1},
        {"num_random": 1, "num_trend": 0, "num_contrarian": 0},
        {"clearing_mode": "x"},
        {"tax_bps": 10_001},
        {"initial_cash": -1},
        {"initial_price": 0},
        {"order_ttl": 0},
        {"fundamental_volatility": -0.1},
        {"fundamental_reversion": 2},
    ],
)
def test_invalid_configuration(bad):
    with pytest.raises(ValueError):
        SimulationConfig(**bad)


def test_invalid_slots():
    with pytest.raises(ValueError, match="one strategy per"):
        Simulation(SimulationConfig(num_rl=2), ["hold"])
    with pytest.raises(ValueError, match="unknown strategy"):
        Simulation(SimulationConfig(num_rl=1), "nope")
