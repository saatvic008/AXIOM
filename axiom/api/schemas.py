"""Request and response models. All money crossing the API is in currency units."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_AGENTS = 120
MAX_STEPS_PER_REQUEST = 100


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class RunConfig(Request):
    num_random: int = Field(16, ge=0, le=60)
    num_trend: int = Field(10, ge=0, le=40)
    num_contrarian: int = Field(10, ge=0, le=40)
    num_market_maker: int = Field(0, ge=0, le=10)
    num_ppo: int = Field(0, ge=0, le=8, description="Agents driven by the trained PPO policy")
    clearing_mode: Literal["double_auction", "call_auction"] = "double_auction"
    tax_rate: float = Field(0.0, ge=0, le=0.2, description="Share of trade value, paid by sellers")
    redistribute_tax: bool = False
    initial_cash: float = Field(1000, ge=0, le=100_000)
    initial_inventory: int = Field(10, ge=0, le=1000)
    fundamental_volatility: float = Field(0.01, ge=0, le=0.05)
    seed: int = Field(42, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def check_population(self) -> RunConfig:
        total = (
            self.num_random
            + self.num_trend
            + self.num_contrarian
            + self.num_market_maker
            + self.num_ppo
        )
        if not 2 <= total <= MAX_AGENTS:
            raise ValueError(f"the total number of agents must be between 2 and {MAX_AGENTS}")
        return self


class StepRequest(Request):
    steps: int = Field(1, ge=1, le=MAX_STEPS_PER_REQUEST)
    include_snapshot: bool = False


class TaxIntervention(Request):
    kind: Literal["tax"]
    rate: float = Field(ge=0, le=0.2)
    redistribute: bool = False


class StimulusIntervention(Request):
    kind: Literal["stimulus"]
    amount: float = Field(ge=0.01, le=10_000)
    target: Literal["all", "bottom"] = "all"


class SupplyShock(Request):
    kind: Literal["supply_shock"]
    multiplier: float = Field(ge=0, le=3)


class PriceShock(Request):
    kind: Literal["price_shock"]
    multiplier: float = Field(ge=0.2, le=3)


class ClearingModeChange(Request):
    kind: Literal["clearing_mode"]
    mode: Literal["double_auction", "call_auction"]


Intervention = Annotated[
    TaxIntervention | StimulusIntervention | SupplyShock | PriceShock | ClearingModeChange,
    Field(discriminator="kind"),
]


class EvaluationRequest(Request):
    strategy: Literal["ppo", "hold", "random", "trend", "contrarian", "market_maker"]
    scenario: Literal["normal", "tax", "price_shock", "supply_shock", "no_trend_followers"] = (
        "normal"
    )
    num_seeds: int = Field(3, ge=1, le=10)


class RunState(BaseModel):
    run_id: str
    status: Literal["active", "paused", "finished"]
    step: int
    max_steps: int
    config: RunConfig
    clearing_mode: str
    tax_rate: float
    redistribute_tax: bool
    price: float
    mark_price: float
    total_trades: int
    total_volume: int
    gini: float
    initial_gini: float
    treasury: float
    tax_collected: float
    money_minted: float
    units_outstanding: int


class StepPoint(BaseModel):
    step: int
    price: float
    fundamental: float
    volume: int
    trades: int
    best_bid: float | None
    best_ask: float | None
    gini: float
    treasury: float
    net_worth_by_strategy: dict[str, float]


class AgentState(BaseModel):
    agent_id: str
    strategy: str
    cash: float
    inventory: int
    net_worth: float
    trading_return: float
    realized_pnl: float
    unrealized_pnl: float
    transfers: float
    tax_paid: float
    fills: int


class NetworkEdge(BaseModel):
    buyer: str
    seller: str
    units: int


class InterventionResult(BaseModel):
    step: int
    kind: str
    params: dict[str, Any]
    effect: dict[str, Any]


class Snapshot(BaseModel):
    agents: list[AgentState]
    network: list[NetworkEdge]
    interventions: list[InterventionResult]


class StepResponse(BaseModel):
    run: RunState
    points: list[StepPoint]
    snapshot: Snapshot | None = None


class HistoryResponse(BaseModel):
    run_id: str
    points: list[StepPoint]


class InterventionResponse(BaseModel):
    run: RunState
    intervention: InterventionResult


class PolicyStatus(BaseModel):
    available: bool
    detail: str
    metadata: dict[str, Any] | None = None


class ErrorBody(BaseModel):
    code: str
    message: str
    fields: list[dict[str, str]] | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody
