"""Paired evaluation of trading strategies.

The unit of replication is the market seed. For each seed and scenario, the same
seats in the same market are given to each strategy in turn. Background agents
keep their own random streams, so differences between strategies are not caused
by different random draws. Metrics are averaged over the seats, then compared
across seeds.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np

from axiom.analysis.metrics import max_drawdown, volatility
from axiom.core.config import SimulationConfig
from axiom.core.simulation import Simulation
from axiom.experiments.scenarios import SCENARIOS, Scenario
from axiom.rl.controller import PolicyController
from axiom.rl.policy import NumpyPolicy

BASELINES = ("hold", "random", "trend", "contrarian", "market_maker")
METRICS = {
    "trading_return": "Change in cash plus marked-to-market inventory, excluding transfers",
    "return_at_fundamental": (
        "Same return with inventory valued at the latent fundamental, which no agent can influence"
    ),
    "max_drawdown": "Largest peak-to-trough fall in portfolio value",
    "volatility": "Standard deviation of per-step portfolio returns",
    "tax_paid": "Transaction tax paid, as a share of initial net worth",
    "turnover": "Traded value divided by initial net worth",
    "fills": "Fills per agent",
    "market_gini": "Gini coefficient of net worth over all agents at the end",
}


@dataclass(frozen=True)
class EpisodeResult:
    metrics: dict[str, float]
    signals: list[tuple[int, ...]]  # per step, only for trained policies


def run_episode(
    strategy: str | NumpyPolicy,
    scenario: Scenario,
    seed: int,
    num_slots: int = 4,
    steps: int = 200,
) -> EpisodeResult:
    """Put ``strategy`` in every evaluated seat of one market and measure it."""
    is_policy = isinstance(strategy, NumpyPolicy)
    config = SimulationConfig(num_rl=num_slots, seed=seed, **scenario.config)
    sim = Simulation(config, "rl" if is_policy else strategy)  # type: ignore[arg-type]
    controller = PolicyController(sim, strategy) if isinstance(strategy, NumpyPolicy) else None
    shock_step = round(scenario.shock_at * steps) if scenario.shock else None

    accounts = [sim.ledger.accounts[a] for a in sim.slot_ids]
    values: list[list[int]] = [[a.trading_value(sim.mark_price)] for a in accounts]
    signals: list[tuple[int, ...]] = []
    for step in range(steps):
        if step == shock_step and scenario.shock:
            kind, params = scenario.shock
            sim.intervene(kind, **params)
        sim.step(controller.orders() if controller else None)
        if controller:
            signals.append(tuple(controller.signals.values()))
        for series, account in zip(values, accounts, strict=True):
            series.append(account.trading_value(sim.mark_price))

    def average(items: Sequence[float]) -> float:
        return float(np.mean(items))

    metrics = {
        "trading_return": average([a.trading_return(sim.mark_price) for a in accounts]),
        "return_at_fundamental": average(
            [a.trading_return(round(sim.fundamental)) for a in accounts]
        ),
        "max_drawdown": average([max_drawdown(v) for v in values]),
        "volatility": average([volatility(v) for v in values]),
        "tax_paid": average([a.taxes_paid / a.initial_net_worth for a in accounts]),
        "turnover": average([a.traded_notional / a.initial_net_worth for a in accounts]),
        "fills": average([a.num_fills for a in accounts]),
        "market_gini": sim.current_gini(),
    }
    return EpisodeResult(metrics, signals)


def validation_score(
    policy: NumpyPolicy, seeds: Sequence[int], num_slots: int = 4, steps: int = 200
) -> float:
    """Mean trading return over validation seeds in the scenarios seen in training."""
    seen = [s for s in SCENARIOS.values() if s.seen_in_training]
    return float(
        np.mean(
            [
                run_episode(policy, scenario, seed, num_slots, steps).metrics["trading_return"]
                for scenario in seen
                for seed in seeds
            ]
        )
    )


def bootstrap_ci(
    values: Sequence[float], confidence: float = 0.95, resamples: int = 10_000, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean, resampling seeds."""
    data = np.asarray(values, dtype=np.float64)
    if data.size == 0:
        raise ValueError("no values")
    rng = np.random.default_rng(seed)
    means = data[rng.integers(0, data.size, (resamples, data.size))].mean(axis=1)
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)


def summarize(values: Sequence[float]) -> dict[str, float]:
    low, high = bootstrap_ci(values)
    return {"mean": float(np.mean(values)), "ci_low": low, "ci_high": high}


def compare(
    strategies: Mapping[str, Sequence[str | NumpyPolicy]],
    seeds: Sequence[int],
    scenarios: Sequence[str] = tuple(SCENARIOS),
    reference: str = "ppo",
    num_slots: int = 4,
    steps: int = 200,
    workers: int = 1,
) -> dict[str, Any]:
    """Evaluate strategies on common seeds. ``workers`` does not affect the results.

    Each strategy is a list of interchangeable members, such as PPO policies from
    independent training seeds. Members are averaged per market seed, so intervals
    describe market randomness; the spread over training seeds is reported in
    ``members``.
    """
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            run_all = partial(pool.map, chunksize=8)
            return _compare(strategies, seeds, scenarios, reference, num_slots, steps, run_all)
    return _compare(strategies, seeds, scenarios, reference, num_slots, steps, map)


def _episode_metrics(task: tuple[Any, ...]) -> list[float]:
    return list(run_episode(*task).metrics.values())


def _compare(
    strategies: Mapping[str, Sequence[str | NumpyPolicy]],
    seeds: Sequence[int],
    scenarios: Sequence[str],
    reference: str,
    num_slots: int,
    steps: int,
    run_all: Callable[..., Iterable[list[float]]],
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for scenario_name in scenarios:
        scenario = SCENARIOS[scenario_name]
        raw: dict[str, np.ndarray] = {}  # member x seed x metric
        for name, members in strategies.items():
            tasks = [(m, scenario, seed, num_slots, steps) for m in members for seed in seeds]
            episodes = np.array(list(run_all(_episode_metrics, tasks)))
            raw[name] = episodes.reshape(len(members), len(seeds), len(METRICS))
        entry: dict[str, Any] = {
            "description": scenario.description,
            "seen_in_training": scenario.seen_in_training,
            "strategies": {},
            "paired_return_difference": {},
        }
        for name, data in raw.items():
            per_seed = data.mean(axis=0)
            entry["strategies"][name] = {
                metric: summarize(per_seed[:, i]) for i, metric in enumerate(METRICS)
            }
            entry["strategies"][name]["per_seed_return"] = [
                round(float(v), 6) for v in per_seed[:, 0]
            ]
            if len(data) > 1:
                entry["strategies"][name]["members"] = [
                    float(v) for v in data[:, :, 0].mean(axis=1)
                ]
        if reference in raw:
            base = raw[reference].mean(axis=0)[:, 0]
            for name, data in raw.items():
                if name != reference:
                    difference = base - data.mean(axis=0)[:, 0]
                    entry["paired_return_difference"][name] = {
                        **summarize(difference),
                        "win_rate": float(np.mean(difference > 0)),
                    }
        results[scenario_name] = entry
    return {
        "design": {
            "seeds": [int(s) for s in seeds],
            "num_seeds": len(seeds),
            "steps": steps,
            "evaluated_agents": num_slots,
            "background_agents": {"random": 16, "trend": 10, "contrarian": 10},
            "confidence": 0.95,
            "interval": "percentile bootstrap over market seeds, 10000 resamples",
            "reference": reference,
        },
        "metrics": METRICS,
        "scenarios": results,
    }
