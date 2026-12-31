import json
import logging
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from axiom.api.app import create_app
from axiom.api.middleware import JsonFormatter
from axiom.api.runs import ApiError, RunManager
from axiom.api.schemas import RunConfig
from axiom.api.settings import Settings

SMALL = {"num_random": 6, "num_trend": 2, "num_contrarian": 2, "seed": 5}
TOKEN = "t" * 32


@pytest.fixture
def make_client(tmp_path, policy):
    def build(with_policy=True, **settings):
        path = tmp_path / "policy.npz"
        if with_policy:
            policy.save(path)
        evaluation = tmp_path / "evaluation.json"
        defaults = {"policy_path": path, "evaluation_path": evaluation, "max_run_steps": 50}
        return TestClient(create_app(Settings(**{**defaults, **settings})))

    return build


@pytest.fixture
def client(make_client):
    return make_client()


def create(client, **config):
    response = client.post("/api/runs", json={**SMALL, **config})
    assert response.status_code == 201, response.text
    return response.json()["run_id"]


def step(client, run_id, steps=5, **extra):
    return client.post(f"/api/runs/{run_id}/step", json={"steps": steps, **extra})


def code(response):
    return response.json()["error"]["code"]


def test_health_and_readiness(client):
    assert client.get("/healthz").json()["status"] == "ok"
    body = client.get("/readyz").json()
    assert body["status"] == "ready"
    assert body["policy"] is True
    assert body["evaluation"] is False


def test_run_lifecycle(client):
    run_id = create(client)
    body = step(client, run_id, 10, include_snapshot=True).json()
    assert [p["step"] for p in body["points"]] == list(range(1, 11))
    assert body["run"]["step"] == 10
    assert len(body["snapshot"]["agents"]) == 10
    assert sum(e["units"] for e in body["snapshot"]["network"]) == body["run"]["total_volume"]

    history = client.get(f"/api/runs/{run_id}/history", params={"since": 7}).json()
    assert [p["step"] for p in history["points"]] == [8, 9, 10]
    assert history["points"] == body["points"][7:]

    assert client.post(f"/api/runs/{run_id}/reset").json()["step"] == 0
    assert step(client, run_id, 10).json()["points"] == body["points"]  # deterministic
    changed = client.post(f"/api/runs/{run_id}/reset", json={**SMALL, "seed": 6}).json()
    assert changed["config"]["seed"] == 6

    assert client.delete(f"/api/runs/{run_id}").status_code == 204
    assert client.get(f"/api/runs/{run_id}").status_code == 404
    assert client.delete(f"/api/runs/{run_id}").status_code == 404


def test_pause_blocks_stepping_until_resumed(client):
    run_id = create(client)
    assert client.post(f"/api/runs/{run_id}/pause").json()["status"] == "paused"
    response = step(client, run_id)
    assert (response.status_code, code(response)) == (409, "run_paused")
    assert client.post(f"/api/runs/{run_id}/resume").json()["status"] == "active"
    assert step(client, run_id).status_code == 200


def test_runs_stop_at_their_step_limit(client):
    run_id = create(client)
    body = step(client, run_id, 45).json()
    assert body["run"]["status"] == "active"
    body = step(client, run_id, 20).json()
    assert len(body["points"]) == 5
    assert body["run"]["status"] == "finished"
    assert code(step(client, run_id)) == "run_finished"


def test_runs_are_isolated(client):
    a, b = create(client), create(client)
    client.post(f"/api/runs/{a}/interventions", json={"kind": "tax", "rate": 0.1})
    points_a, points_b = step(client, a, 20).json(), step(client, b, 20).json()
    assert points_a["run"]["tax_collected"] > 0
    assert points_b["run"]["tax_collected"] == 0
    assert points_b["run"]["tax_rate"] == 0


def test_concurrent_requests_do_not_corrupt_runs(client):
    ids = [create(client) for _ in range(3)]
    with ThreadPoolExecutor(8) as pool:
        responses = list(pool.map(lambda i: step(client, ids[i % 3], 2), range(24)))
    assert all(r.status_code == 200 for r in responses)
    states = [client.get(f"/api/runs/{i}").json() for i in ids]
    assert [s["step"] for s in states] == [16, 16, 16]
    assert len({s["price"] for s in states}) == 1  # same seed, same result


@pytest.mark.parametrize(
    ("body", "check"),
    [
        ({"kind": "tax", "rate": 0.05, "redistribute": True}, lambda e: e["rate"] == 0.05),
        ({"kind": "stimulus", "amount": 25, "target": "bottom"}, lambda e: e["minted"] == 125),
        ({"kind": "supply_shock", "multiplier": 0.5}, lambda e: e["units_changed"] < 0),
        (
            {"kind": "price_shock", "multiplier": 0.5},
            lambda e: e["fundamental_after"] < e["fundamental_before"],
        ),
        ({"kind": "clearing_mode", "mode": "call_auction"}, lambda e: e["mode"] == "call_auction"),
    ],
)
def test_interventions(client, body, check):
    run_id = create(client)
    step(client, run_id, 5)
    response = client.post(f"/api/runs/{run_id}/interventions", json=body)
    assert response.status_code == 200, response.text
    record = response.json()["intervention"]
    assert record["step"] == 5
    assert check(record["effect"])
    assert client.get(f"/api/runs/{run_id}/snapshot").json()["interventions"] == [record]
    after = step(client, run_id, 10, include_snapshot=True).json()
    run, agents = after["run"], after["snapshot"]["agents"]
    cash = sum(a["cash"] for a in agents) + run["treasury"]
    assert cash == pytest.approx(10 * 1000 + run["money_minted"], abs=1e-6)
    assert sum(a["inventory"] for a in agents) == run["units_outstanding"]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"kind": "nope"},
        {"kind": "tax", "rate": 2},
        {"kind": "tax", "rate": 0.1, "extra": 1},
        {"kind": "stimulus", "amount": -5},
        {"kind": "supply_shock", "multiplier": 99},
        {"kind": "price_shock", "multiplier": 0},
    ],
)
def test_invalid_interventions(client, body):
    run_id = create(client)
    response = client.post(f"/api/runs/{run_id}/interventions", json=body)
    assert (response.status_code, code(response)) == (422, "invalid_request")


def test_cumulative_shock_limit_is_a_client_error(client):
    run_id = create(client)
    shock = {"kind": "price_shock", "multiplier": 3}
    responses = [client.post(f"/api/runs/{run_id}/interventions", json=shock) for _ in range(5)]
    assert [r.status_code for r in responses] == [200, 200, 200, 200, 422]
    assert code(responses[-1]) == "invalid_intervention"


@pytest.mark.parametrize(
    "config",
    [
        {"num_random": -1},
        {"num_random": 61},
        {"num_random": 60, "num_trend": 40, "num_contrarian": 40},
        {"num_random": 0, "num_trend": 0, "num_contrarian": 0},
        {"tax_rate": 0.9},
        {"seed": "abc"},
        {"unknown": 1},
        {"clearing_mode": "x"},
    ],
)
def test_invalid_configuration(client, config):
    response = client.post("/api/runs", json={**SMALL, **config})
    assert (response.status_code, code(response)) == (422, "invalid_request")
    assert response.json()["error"]["fields"]


@pytest.mark.parametrize("steps", [0, -1, 101, 1.5])
def test_step_size_is_bounded(client, steps):
    assert step(client, create(client), steps).status_code == 422


@pytest.mark.parametrize("run_id", ["x", "..%2F..%2Fetc%2Fpasswd", "0" * 32, "A" * 32])
def test_unknown_run_ids(client, run_id):
    assert client.get(f"/api/runs/{run_id}").status_code == 404


def test_static_files_cannot_escape_their_directory(client):
    for path in ("/static/../api/app.py", "/static/%2e%2e/api/app.py", "/static/..%2fcli.py"):
        assert client.get(path).status_code == 404


def test_a_market_without_trades(client):
    """Agents without cash or units can never trade; every endpoint must still work."""
    run_id = create(client, initial_cash=0, initial_inventory=0)
    body = step(client, run_id, 5, include_snapshot=True).json()
    assert body["run"]["total_trades"] == 0
    assert body["run"]["gini"] == 0
    assert body["snapshot"]["network"] == []
    assert body["snapshot"]["agents"][0]["trading_return"] == 0


def test_policy_driven_agents(client):
    assert client.get("/api/policy").json()["available"] is True
    run_id = create(client, num_ppo=2, num_market_maker=1)
    agents = step(client, run_id, 20, include_snapshot=True).json()["snapshot"]["agents"]
    assert [a["strategy"] for a in agents[:3]] == ["ppo", "ppo", "market_maker"]
    assert sum(a["fills"] for a in agents[:2]) > 0


def test_server_works_without_a_policy(make_client):
    client = make_client(with_policy=False)
    assert client.get("/readyz").json()["policy"] is False
    assert client.get("/api/policy").json()["available"] is False
    response = client.post("/api/runs", json={**SMALL, "num_ppo": 1})
    assert (response.status_code, code(response)) == (503, "policy_unavailable")
    assert step(client, create(client)).status_code == 200


def test_corrupt_policy_is_ignored(make_client, tmp_path):
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not a policy")
    status = make_client(policy_path=bad).get("/api/policy").json()
    assert status["available"] is False
    assert "not compatible" in status["detail"]


def test_recorded_evaluation(client, make_client, tmp_path):
    assert code(client.get("/api/evaluation")) == "no_evaluation"
    (tmp_path / "evaluation.json").write_text('{"design": {}}')
    assert make_client().get("/api/evaluation").json() == {"design": {}}


def test_admin_evaluation_is_disabled_by_default(client):
    response = client.post("/api/admin/evaluations", json={"strategy": "hold"})
    assert (response.status_code, code(response)) == (403, "admin_disabled")


def test_admin_evaluation_needs_the_token(make_client):
    client = make_client(admin_token=TOKEN)
    body = {"strategy": "ppo", "num_seeds": 2}
    url = "/api/admin/evaluations"
    assert client.post(url, json=body).status_code == 401
    wrong = {"Authorization": "Bearer wrong"}
    assert client.post(url, json=body, headers=wrong).status_code == 401
    ok = client.post(url, json=body, headers={"Authorization": f"Bearer {TOKEN}"})
    assert ok.status_code == 200
    assert len(ok.json()["returns"]) == 2


def test_body_limits(client):
    response = client.post("/api/runs", content=b"x" * 20_000)
    assert (response.status_code, code(response)) == (413, "body_too_large")
    response = client.post("/api/runs", content=iter([b"{}"]))
    assert (response.status_code, code(response)) == (411, "length_required")


def test_errors_and_headers(client):
    response = client.get("/nope")
    assert (response.status_code, code(response)) == (404, "not_found")
    assert code(client.put("/api/runs", json={})) == "method_not_allowed"
    page = client.get("/")
    assert "AXIOM" in page.text
    assert "script-src 'self'" in page.headers["content-security-policy"]
    assert page.headers["x-content-type-options"] == "nosniff"
    assert page.headers["x-request-id"]


def test_unexpected_errors_do_not_leak_details(make_client, monkeypatch):
    client = TestClient(make_client().app, raise_server_exceptions=False)
    run_id = create(client)
    monkeypatch.setattr(
        "axiom.core.simulation.Simulation.step",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("secret")),
    )
    response = step(client, run_id)
    assert (response.status_code, code(response)) == (500, "internal_error")
    assert "secret" not in response.text
    assert client.get("/readyz").status_code == 503


def test_capacity_expiry_and_eviction():
    now = [0.0]
    manager = RunManager(
        None, 2, ttl_seconds=1000, max_steps=10, lock_timeout=0.01, clock=lambda: now[0]
    )
    config = RunConfig(**SMALL)
    first, second = manager.create(config), manager.create(config)
    with pytest.raises(ApiError, match="in use"):
        manager.create(config)
    now[0] = 100
    with manager.use(second.run_id):
        pass
    now[0] = 130  # the first run is now idle long enough to be replaced
    third = manager.create(config)
    with pytest.raises(ApiError, match="expired"), manager.use(first.run_id):
        pass
    with (
        manager.use(third.run_id),
        pytest.raises(ApiError, match="still using"),
        manager.use(third.run_id),
    ):
        pass
    now[0] = 5000
    with pytest.raises(ApiError), manager.use(third.run_id):
        pass
    assert len(manager) == 0


def test_settings_from_environment():
    settings = Settings.from_env({"AXIOM_ENV": "production", "AXIOM_MAX_RUNS": "3"})
    assert settings.is_production
    assert settings.max_runs == 3
    for bad in (
        {"AXIOM_ENV": "x"},
        {"AXIOM_MAX_RUNS": "0"},
        {"AXIOM_MAX_RUNS": "many"},
        {"AXIOM_ADMIN_TOKEN": "short"},
    ):
        with pytest.raises(ValueError):
            Settings.from_env(bad)


def test_logs_are_json():
    record = logging.LogRecord("x", logging.INFO, "", 0, "request", None, None)
    record.fields = {"status": 200}
    entry = json.loads(JsonFormatter().format(record))
    assert entry["message"] == "request"
    assert entry["status"] == 200
