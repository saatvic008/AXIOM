import csv
import json

import pytest

from axiom.cli import main


def test_simulate_writes_files(tmp_path, capsys):
    out = tmp_path / "run"
    args = ["simulate", "--steps", "40", "--tax", "0.01", "--redistribute", "--output", str(out)]
    assert main(args) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["digest"] in capsys.readouterr().out
    accounting = summary["accounting"]
    assert accounting["tax_collected"] > 0
    assert accounting["treasury"] + accounting["tax_redistributed"] == pytest.approx(
        accounting["tax_collected"]
    )
    with open(out / "market.csv") as handle:
        assert len(list(csv.DictReader(handle))) == 40
    with open(out / "trades.csv") as handle:
        assert len(list(csv.DictReader(handle))) == summary["market"]["trades"]


def test_simulate_json_with_policy(tmp_path, capsys, policy):
    policy.save(tmp_path / "p.npz")
    args = [
        "simulate",
        "--steps",
        "10",
        "--ppo",
        "2",
        "--policy",
        str(tmp_path / "p.npz"),
        "--json",
    ]
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["wealth"]["by_strategy"]["rl"]["agents"] == 2


def test_errors_are_readable(tmp_path, capsys):
    assert main(["simulate", "--tax", "5"]) == 2
    assert "error:" in capsys.readouterr().err
    assert main(["simulate", "--ppo", "1", "--policy", str(tmp_path / "none.npz")]) == 2


def test_evaluate(tmp_path, capsys, policy):
    policy.save(tmp_path / "p.npz")
    out = tmp_path / "evaluation.json"
    args = ["evaluate", "--policy", str(tmp_path / "p.npz"), "--seeds", "2"]
    assert main([*args, "--scenarios", "normal", "--output", str(out)]) == 0
    assert "market_maker" in capsys.readouterr().out
    assert out.exists()


def test_serve_passes_production_options(monkeypatch):
    seen = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: seen.update(app=app, **kw))
    assert main(["serve", "--port", "9"]) == 0
    assert (seen["port"], seen["workers"]) == (9, 1)
