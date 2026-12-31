"""FastAPI application: simulation runs, recorded evaluation and the dashboard."""

from __future__ import annotations

import hmac
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException

from axiom import __version__
from axiom.api import schemas as s
from axiom.api.middleware import ServiceMiddleware, configure_logging, logger
from axiom.api.runs import ApiError, RunManager, point
from axiom.api.settings import PACKAGE_ROOT, Settings
from axiom.core import Simulation, SimulationConfig
from axiom.experiments.evaluate import run_episode, summarize
from axiom.experiments.scenarios import SCENARIOS, TEST_SEEDS
from axiom.rl.policy import NumpyPolicy, PolicyFormatError

STATIC = PACKAGE_ROOT / "web"


def _load_policy(settings: Settings) -> tuple[NumpyPolicy | None, str]:
    if not settings.policy_path.is_file():
        return None, "No trained policy file is installed."
    try:
        return NumpyPolicy.load(settings.policy_path), "Trained PPO policy loaded."
    except PolicyFormatError as exc:
        logger.error("policy rejected", extra={"fields": {"reason": str(exc)}})
        return None, "The installed policy file is not compatible with this version."


def _load_evaluation(settings: Settings) -> dict[str, Any] | None:
    try:
        return json.loads(settings.evaluation_path.read_text())
    except (OSError, ValueError):
        return None


def _error(status: int, code: str, message: str, fields: Any = None) -> JSONResponse:
    body = {"error": {"code": code, "message": message, "fields": fields}}
    headers = {"Retry-After": "15"} if status == 503 else None
    return JSONResponse(body, status_code=status, headers=headers)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    configure_logging()
    policy, policy_detail = _load_policy(settings)
    evaluation = _load_evaluation(settings)
    manager = RunManager(
        policy,
        settings.max_runs,
        settings.run_ttl_seconds,
        settings.max_run_steps,
        settings.lock_timeout_seconds,
    )
    jobs = threading.BoundedSemaphore(settings.max_concurrent_jobs)

    app = FastAPI(
        title="AXIOM",
        version=__version__,
        description="Multi-agent market simulator. Money is in currency units.",
        responses={status: {"model": s.ErrorResponse} for status in (404, 409, 422, 503)},
    )
    app.state.manager = manager
    app.add_middleware(ServiceMiddleware, max_body_bytes=settings.max_body_bytes)

    @contextmanager
    def compute_slot() -> Iterator[None]:
        """Bound the number of simulations computing at once."""
        if not jobs.acquire(timeout=settings.lock_timeout_seconds):
            raise ApiError(503, "server_busy", "The server is busy. Try again shortly.")
        try:
            yield
        finally:
            jobs.release()

    def require_admin(authorization: Annotated[str | None, Header()] = None) -> None:
        if settings.admin_token is None:
            raise ApiError(403, "admin_disabled", "This operation is disabled on this server.")
        expected = f"Bearer {settings.admin_token}"
        if not hmac.compare_digest((authorization or "").encode(), expected.encode()):
            raise ApiError(401, "unauthorized", "A valid admin token is required.")

    # Errors -----------------------------------------------------------------

    @app.exception_handler(ApiError)
    def handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
        return _error(exc.status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    def handle_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        fields = [
            {"field": ".".join(str(p) for p in e["loc"][1:]), "message": e["msg"]}
            for e in exc.errors()
        ]
        return _error(422, "invalid_request", "The request is not valid.", fields)

    @app.exception_handler(HTTPException)
    def handle_http(request: Request, exc: HTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return _error(exc.status_code, code, str(exc.detail))

    @app.exception_handler(Exception)
    def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.error("unhandled error", exc_info=exc)
        return _error(500, "internal_error", "Something went wrong on the server.")

    # Service ----------------------------------------------------------------

    @app.get("/healthz", tags=["service"])
    def health() -> dict[str, str | None]:
        """The process is alive."""
        return {"status": "ok", "version": __version__, "commit": settings.commit}

    @app.get("/readyz", tags=["service"])
    def ready() -> JSONResponse:
        """The server can run simulations. Optional components are reported."""
        try:
            Simulation(SimulationConfig(num_random=2, num_trend=0, num_contrarian=0)).step()
            simulator = True
        except Exception as exc:
            logger.error("readiness check failed", exc_info=exc)
            simulator = False
        body = {
            "status": "ready" if simulator else "unavailable",
            "simulator": simulator,
            "policy": policy is not None,
            "evaluation": evaluation is not None,
            "active_runs": len(manager),
        }
        return JSONResponse(body, status_code=200 if simulator else 503)

    # Runs -------------------------------------------------------------------

    @app.post("/api/runs", status_code=201, tags=["runs"])
    def create_run(config: s.RunConfig) -> s.RunState:
        """Create an isolated simulation. Keep the ``run_id``; it is the only handle."""
        return manager.create(config).state()

    @app.get("/api/runs/{run_id}", tags=["runs"])
    def get_run(run_id: str) -> s.RunState:
        with manager.use(run_id) as run:
            return run.state()

    @app.delete("/api/runs/{run_id}", status_code=204, tags=["runs"])
    def delete_run(run_id: str) -> None:
        manager.delete(run_id)

    @app.post("/api/runs/{run_id}/step", tags=["runs"])
    def step_run(run_id: str, request: s.StepRequest) -> s.StepResponse:
        with manager.use(run_id) as run, compute_slot():
            points = run.step(request.steps)
            snapshot = run.snapshot() if request.include_snapshot else None
            return s.StepResponse(run=run.state(), points=points, snapshot=snapshot)

    @app.post("/api/runs/{run_id}/pause", tags=["runs"])
    def pause_run(run_id: str) -> s.RunState:
        """Refuse further steps until the run is resumed."""
        with manager.use(run_id) as run:
            run.paused = True
            return run.state()

    @app.post("/api/runs/{run_id}/resume", tags=["runs"])
    def resume_run(run_id: str) -> s.RunState:
        with manager.use(run_id) as run:
            run.paused = False
            return run.state()

    @app.post("/api/runs/{run_id}/reset", tags=["runs"])
    def reset_run(run_id: str, config: s.RunConfig | None = None) -> s.RunState:
        """Restart from step 0, with the same configuration unless a new one is sent."""
        with manager.use(run_id) as run:
            run.reset(config or run.config)
            return run.state()

    @app.post("/api/runs/{run_id}/interventions", tags=["runs"])
    def intervene(run_id: str, request: s.Intervention) -> s.InterventionResponse:
        """Apply a tax, stimulus, supply shock, price shock or clearing-mode change."""
        with manager.use(run_id) as run:
            result = run.intervene(request)
            return s.InterventionResponse(run=run.state(), intervention=result)

    @app.get("/api/runs/{run_id}/history", tags=["runs"])
    def history(run_id: str, since: Annotated[int, Query(ge=0)] = 0) -> s.HistoryResponse:
        """Recorded market data for steps after ``since``."""
        with manager.use(run_id) as run:
            points = [point(r) for r in run.sim.history[since:]]
            return s.HistoryResponse(run_id=run_id, points=points)

    @app.get("/api/runs/{run_id}/snapshot", tags=["runs"])
    def snapshot(run_id: str) -> s.Snapshot:
        """Every account, the trade network and the interventions so far."""
        with manager.use(run_id) as run:
            return run.snapshot()

    # Models -----------------------------------------------------------------

    @app.get("/api/policy", tags=["models"])
    def policy_status() -> s.PolicyStatus:
        return s.PolicyStatus(
            available=policy is not None,
            detail=policy_detail,
            metadata=policy.metadata if policy else None,
        )

    @app.get("/api/evaluation", tags=["models"])
    def recorded_evaluation() -> dict[str, Any]:
        """Recorded held-out results. Nothing is computed by this endpoint."""
        if evaluation is None:
            raise ApiError(404, "no_evaluation", "No recorded evaluation is installed.")
        return evaluation

    @app.post("/api/admin/evaluations", tags=["admin"], dependencies=[Depends(require_admin)])
    def evaluate(request: s.EvaluationRequest) -> dict[str, Any]:
        """Run a small held-out evaluation now. Needs ``AXIOM_ADMIN_TOKEN``."""
        strategy: str | NumpyPolicy = request.strategy
        if request.strategy == "ppo":
            if policy is None:
                raise ApiError(503, "policy_unavailable", policy_detail)
            strategy = policy
        with compute_slot():
            returns = [
                run_episode(strategy, SCENARIOS[request.scenario], seed).metrics["trading_return"]
                for seed in TEST_SEEDS[: request.num_seeds]
            ]
        return {**request.model_dump(), "trading_return": summarize(returns), "returns": returns}

    # Dashboard --------------------------------------------------------------

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    logger.info(
        "started",
        extra={"fields": {"environment": settings.environment, "policy": policy is not None}},
    )
    return app
