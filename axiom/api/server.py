from typing import Any, Dict, Literal, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from axiom.analysis.report import generate_report, summarize_run
from axiom.core.environment import AxiomModel
from axiom.viz.network_d3 import export_network_json, render_d3_network_html

app = FastAPI(title="AXIOM Simulation & God Mode API", version="1.0.0")

# In-memory active simulation state
_state: Dict[str, Any] = {
    "model": AxiomModel(num_trend_followers=15, num_contrarians=15, num_noise_traders=10, seed=42)
}


class ResetRequest(BaseModel):
    num_trend_followers: int = Field(15, ge=0, le=200)
    num_contrarians: int = Field(15, ge=0, le=200)
    num_noise_traders: int = Field(10, ge=0, le=200)
    num_rl_agents: int = Field(0, ge=0, le=50)
    clearing_mode: Literal["double_auction", "walrasian"] = "double_auction"
    tax_rate: float = Field(0.0, ge=0.0, le=0.5)
    redistribute_tax: bool = False
    seed: Optional[int] = 42


class StepRequest(BaseModel):
    steps: int = Field(10, ge=1, le=1000)
    run_id: str = "latest"


class InterventionRequest(BaseModel):
    policy_type: Literal["tax", "stimulus", "supply_shock", "price_shock", "clearing_mode"]
    params: Dict[str, Any] = Field(default_factory=dict)
    run_id: str = "latest"


@app.get("/health")
def health():
    model: AxiomModel = _state["model"]
    return {
        "status": "ok",
        "step": model.schedule.steps,
        "last_price": model.market.last_price,
        "clearing_mode": model.clearing_mode,
        "tax_rate": model.market.tax_rate,
        "total_trades": len(model.trade_logs),
    }


@app.post("/simulation/reset")
def reset_simulation(req: ResetRequest):
    model = AxiomModel(
        num_trend_followers=req.num_trend_followers,
        num_contrarians=req.num_contrarians,
        num_rl_agents=req.num_rl_agents,
        num_noise_traders=req.num_noise_traders,
        clearing_mode=req.clearing_mode,
        tax_rate=req.tax_rate,
        redistribute_tax=req.redistribute_tax,
        seed=req.seed,
    )
    _state["model"] = model
    model.save_logs(run_id="latest")
    return {"status": "reset", "num_agents": model.num_agents, "clearing_mode": model.clearing_mode}


@app.post("/simulation/step")
def step_simulation(req: StepRequest):
    model: AxiomModel = _state["model"]
    for _ in range(req.steps):
        model.step()
    model.save_logs(run_id=req.run_id)
    return {
        "step": model.schedule.steps,
        "last_price": model.market.last_price,
        "total_trades": len(model.trade_logs),
    }


@app.post("/simulation/intervene")
def intervene(req: InterventionRequest):
    model: AxiomModel = _state["model"]
    try:
        record = model.inject_policy(req.policy_type, **req.params)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    model.save_logs(run_id=req.run_id)
    return {"status": "applied", "intervention": record}


@app.get("/metrics/summary")
def metrics_summary(run_id: str = "latest"):
    return summarize_run(run_id=run_id)


@app.get("/metrics/network")
def metrics_network(run_id: str = "latest"):
    return export_network_json(run_id=run_id)


@app.get("/viz/network", response_class=HTMLResponse)
def viz_network(run_id: str = "latest"):
    data = export_network_json(run_id=run_id)
    return HTMLResponse(content=render_d3_network_html(data))


@app.post("/reports/generate")
def create_report(run_id: str = "latest"):
    out = generate_report(run_id=run_id)
    return {"json_path": out["json_path"], "md_path": out["md_path"], "summary": out["summary"]}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
