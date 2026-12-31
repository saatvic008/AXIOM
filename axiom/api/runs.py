"""Isolated in-memory simulation runs with bounded lifetime and count."""

from __future__ import annotations

import re
import secrets
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from axiom.api.schemas import (
    AgentState,
    InterventionResult,
    NetworkEdge,
    RunConfig,
    RunState,
    Snapshot,
    StepPoint,
)
from axiom.core.config import BPS, SimulationConfig, to_cents
from axiom.core.simulation import InterventionRecord, Simulation, StepRecord
from axiom.rl.controller import PolicyController
from axiom.rl.policy import NumpyPolicy

RUN_ID = re.compile(r"[0-9a-f]{32}")
PUBLIC_NAMES = {"rl": "ppo"}  # external slots are always driven by PPO here


class ApiError(Exception):
    """An expected failure with a stable machine-readable code."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _optional(cents: int | None) -> float | None:
    return None if cents is None else cents / 100


class Run:
    """One simulation. Callers must hold ``lock`` while touching it."""

    def __init__(self, run_id: str, config: RunConfig, policy: NumpyPolicy | None, limit: int):
        self.run_id = run_id
        self.config = config
        self.policy = policy
        self.max_steps = limit
        self.lock = threading.Lock()
        self.reset(config)

    def reset(self, config: RunConfig) -> None:
        if config.num_ppo and self.policy is None:
            raise ApiError(
                503, "policy_unavailable", "No trained policy is loaded. Set num_ppo to 0."
            )
        sim = Simulation(
            SimulationConfig(
                num_random=config.num_random,
                num_trend=config.num_trend,
                num_contrarian=config.num_contrarian,
                num_rl=config.num_ppo + config.num_market_maker,
                clearing_mode=config.clearing_mode,
                tax_bps=round(config.tax_rate * BPS),
                redistribute_tax=config.redistribute_tax,
                initial_cash=to_cents(config.initial_cash),
                initial_inventory=config.initial_inventory,
                fundamental_volatility=config.fundamental_volatility,
                seed=config.seed,
            ),
            ["rl"] * config.num_ppo + ["market_maker"] * config.num_market_maker,
        )
        self.config = config
        self.sim = sim
        self.controller = PolicyController(sim, self.policy) if self.policy else None
        self.paused = False

    @property
    def status(self) -> Any:
        if self.sim.step_count >= self.max_steps:
            return "finished"
        return "paused" if self.paused else "active"

    def step(self, steps: int) -> list[StepPoint]:
        if self.status == "finished":
            raise ApiError(
                409, "run_finished", f"The run reached its limit of {self.max_steps} steps."
            )
        if self.paused:
            raise ApiError(409, "run_paused", "The run is paused. Resume it before stepping.")
        steps = min(steps, self.max_steps - self.sim.step_count)
        return [
            point(self.sim.step(self.controller.orders() if self.controller else None))
            for _ in range(steps)
        ]

    def intervene(self, request: Any) -> InterventionResult:
        params = request.model_dump(exclude={"kind"})
        if request.kind == "tax":
            params["rate_bps"] = round(params.pop("rate") * BPS)
        elif request.kind == "stimulus":
            params["amount"] = to_cents(params["amount"])
        try:
            return intervention(self.sim.intervene(request.kind, **params))
        except ValueError as exc:
            raise ApiError(422, "invalid_intervention", str(exc)) from exc

    def state(self) -> RunState:
        sim, ledger = self.sim, self.sim.ledger
        return RunState(
            run_id=self.run_id,
            status=self.status,
            step=sim.step_count,
            max_steps=self.max_steps,
            config=self.config,
            clearing_mode=sim.clearing_mode,
            tax_rate=sim.book.tax_bps / BPS,
            redistribute_tax=sim.redistribute_tax,
            price=sim.book.last_price / 100,
            mark_price=sim.mark_price / 100,
            total_trades=len(sim.trades),
            total_volume=sum(r.volume for r in sim.history),
            gini=sim.current_gini(),
            initial_gini=sim.initial_gini,
            treasury=ledger.treasury / 100,
            tax_collected=ledger.total_tax / 100,
            money_minted=ledger.minted / 100,
            units_outstanding=ledger.initial_units + ledger.issued - ledger.destroyed,
        )

    def snapshot(self) -> Snapshot:
        mark = self.sim.mark_price
        agents = []
        for agent_id, agent in self.sim.agents.items():
            account = agent.account
            agents.append(
                AgentState(
                    agent_id=agent_id,
                    strategy=PUBLIC_NAMES.get(agent.kind, agent.kind),
                    cash=account.cash / 100,
                    inventory=account.inventory,
                    net_worth=account.net_worth(mark) / 100,
                    trading_return=account.trading_return(mark),
                    realized_pnl=account.realized_pnl / 100,
                    unrealized_pnl=account.unrealized_pnl(mark) / 100,
                    transfers=account.transfers / 100,
                    tax_paid=account.taxes_paid / 100,
                    fills=account.num_fills,
                )
            )
        heaviest = Counter(self.sim.network).most_common(400)
        return Snapshot(
            agents=agents,
            network=[NetworkEdge(buyer=b, seller=s, units=u) for (b, s), u in heaviest],
            interventions=[intervention(i) for i in self.sim.interventions],
        )


def point(record: StepRecord) -> StepPoint:
    return StepPoint(
        step=record.step,
        price=record.price / 100,
        fundamental=record.fundamental / 100,
        volume=record.volume,
        trades=record.num_trades,
        best_bid=_optional(record.best_bid),
        best_ask=_optional(record.best_ask),
        gini=record.gini,
        treasury=record.treasury / 100,
        net_worth_by_strategy={
            PUBLIC_NAMES.get(k, k): v / 100 for k, v in record.net_worth_by_kind.items()
        },
    )


def intervention(record: InterventionRecord) -> InterventionResult:
    params, effect = dict(record.params), dict(record.effect)
    # Convert internal units to the ones used by the API.
    if "rate_bps" in params:
        params["rate"] = params.pop("rate_bps") / BPS
        effect = {
            "previous_rate": effect["previous_bps"] / BPS,
            "rate": effect["rate_bps"] / BPS,
            "redistribute": effect["redistribute"],
        }
    for data, keys in (
        (params, ("amount",)),
        (effect, ("minted", "fundamental_before", "fundamental_after")),
    ):
        for key in keys:
            if key in data:
                data[key] /= 100
    return InterventionResult(step=record.step, kind=record.kind, params=params, effect=effect)


class RunManager:
    """Creates, finds and expires runs."""

    IDLE_BEFORE_EVICTION = 120.0

    def __init__(
        self,
        policy: NumpyPolicy | None,
        max_runs: int,
        ttl_seconds: float,
        max_steps: int,
        lock_timeout: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.policy = policy
        self.max_runs = max_runs
        self.ttl = ttl_seconds
        self.max_steps = max_steps
        self.lock_timeout = lock_timeout
        self._clock = clock
        self._lock = threading.Lock()
        self._runs: dict[str, Run] = {}
        self._used: dict[str, float] = {}

    def __len__(self) -> int:
        return len(self._runs)

    def create(self, config: RunConfig) -> Run:
        run = Run(secrets.token_hex(16), config, self.policy, self.max_steps)
        with self._lock:
            self._expire()
            if len(self._runs) >= self.max_runs:
                oldest = min(self._used, key=self._used.__getitem__)
                if self._clock() - self._used[oldest] < self.IDLE_BEFORE_EVICTION:
                    raise ApiError(
                        503, "at_capacity", "All simulation slots are in use. Try again shortly."
                    )
                self._drop(oldest)
            self._runs[run.run_id] = run
            self._used[run.run_id] = self._clock()
        return run

    @contextmanager
    def use(self, run_id: str) -> Iterator[Run]:
        """Exclusive access to a run. Requests for one run are serialized."""
        with self._lock:
            self._expire()
            run = self._runs.get(run_id) if RUN_ID.fullmatch(run_id) else None
            if run is None:
                raise ApiError(404, "run_not_found", "This run does not exist or has expired.")
            self._used[run_id] = self._clock()
        if not run.lock.acquire(timeout=self.lock_timeout):
            raise ApiError(409, "run_busy", "Another request is still using this run.")
        try:
            yield run
        finally:
            run.lock.release()

    def delete(self, run_id: str) -> None:
        with self._lock:
            if run_id not in self._runs:
                raise ApiError(404, "run_not_found", "This run does not exist or has expired.")
            self._drop(run_id)

    def _drop(self, run_id: str) -> None:
        del self._runs[run_id]
        del self._used[run_id]

    def _expire(self) -> None:
        cutoff = self._clock() - self.ttl
        for run_id in [r for r, used in self._used.items() if used < cutoff]:
            self._drop(run_id)
