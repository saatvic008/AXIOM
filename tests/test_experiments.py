import json

import numpy as np
import pytest

from axiom.api.settings import ARTIFACTS
from axiom.experiments.evaluate import (
    BASELINES,
    METRICS,
    bootstrap_ci,
    compare,
    run_episode,
    validation_score,
)
from axiom.experiments.report import run_evaluation
from axiom.experiments.scenarios import SCENARIOS, TEST_SEEDS, TRAIN_SEEDS, VALIDATION_SEEDS
from axiom.rl.policy import NumpyPolicy


def test_seed_splits_are_disjoint():
    splits = [set(TRAIN_SEEDS), set(VALIDATION_SEEDS), set(TEST_SEEDS)]
    assert sum(map(len, splits)) == len(set.union(*splits))


def test_episodes_are_reproducible(policy):
    a = run_episode(policy, SCENARIOS["tax"], 1, steps=30)
    b = run_episode(policy, SCENARIOS["tax"], 1, steps=30)
    assert a == b
    assert len(a.signals) == 30
    assert set(a.metrics) == set(METRICS)


def test_hold_pays_nothing_and_trades_nothing():
    metrics = run_episode("hold", SCENARIOS["tax"], 1, steps=40).metrics
    assert metrics["fills"] == metrics["tax_paid"] == metrics["turnover"] == 0


def test_shocks_apply_halfway():
    normal = run_episode("hold", SCENARIOS["normal"], 3, steps=40).metrics
    shocked = run_episode("hold", SCENARIOS["supply_shock"], 3, steps=40).metrics
    # Each evaluated agent held 10 units worth half its wealth and lost 5 of them.
    assert shocked["trading_return"] < normal["trading_return"] - 0.15


def test_bootstrap_interval():
    data = np.random.default_rng(0).normal(1.0, 1.0, 400)
    low, high = bootstrap_ci(data)
    assert low < data.mean() < high
    assert high - low == pytest.approx(2 * 1.96 / 20, rel=0.15)
    assert bootstrap_ci(data) == (low, high)
    with pytest.raises(ValueError):
        bootstrap_ci([])


def test_comparison_with_itself_is_zero():
    result = compare(
        {"ppo": ["contrarian"], "contrarian": ["contrarian"]}, [1, 2, 3], ["normal"], steps=30
    )
    difference = result["scenarios"]["normal"]["paired_return_difference"]["contrarian"]
    assert difference["mean"] == difference["ci_low"] == difference["ci_high"] == 0


def test_parallel_evaluation_gives_the_same_results(policy):
    strategies = {"ppo": [policy, policy], "hold": ["hold"]}
    serial = compare(strategies, [1, 2, 3], ["tax"], steps=20)
    assert compare(strategies, [1, 2, 3], ["tax"], steps=20, workers=2) == serial


def test_validation_score_uses_only_scenarios_seen_in_training(policy):
    score = validation_score(policy, [1], steps=20)
    expected = [
        run_episode(policy, SCENARIOS[s], 1, steps=20).metrics["trading_return"]
        for s in ("normal", "tax")
    ]
    assert score == pytest.approx(np.mean(expected))


def test_full_report(policy, tmp_path):
    path = tmp_path / "p.npz"
    policy.save(path)
    out = tmp_path / "out" / "evaluation.json"
    result = run_evaluation([path, path], [path], 2, out, ["normal"])
    assert json.loads(out.read_text()) == json.loads(json.dumps(result))
    assert set(result["scenarios"]["normal"]["strategies"]) == {
        "ppo",
        "ppo_coalition",
        *BASELINES,
    }
    text = out.with_suffix(".md").read_text()
    assert "Coalition reward ablation" in text
    assert "| Market maker |" in text
    with pytest.raises(ValueError):
        run_evaluation([path], [], 1, out)


def test_packaged_results_match_the_packaged_policy():
    """The recorded numbers can be recomputed from the committed policy."""
    evaluation = json.loads((ARTIFACTS / "evaluation.json").read_text())
    assert min(evaluation["design"]["seeds"]) >= TEST_SEEDS.start
    recorded = evaluation["scenarios"]["normal"]["strategies"]["contrarian"]["per_seed_return"]
    for index in (0, 1):
        seed = evaluation["design"]["seeds"][index]
        value = run_episode("contrarian", SCENARIOS["normal"], seed).metrics["trading_return"]
        assert value == pytest.approx(recorded[index], abs=1e-5)
    packaged = NumpyPolicy.load(ARTIFACTS / "policy.npz")
    assert packaged.metadata in evaluation["design"]["policies"]


def test_readme_reports_the_recorded_results():
    readme = (ARTIFACTS.parent.parent / "README.md").read_text()
    evaluation = json.loads((ARTIFACTS / "evaluation.json").read_text())
    for scenario in evaluation["scenarios"].values():
        for name in ("ppo", *BASELINES):
            mean = scenario["strategies"][name]["trading_return"]["mean"]
            text = f"{'+' if mean >= 0 else '−'}{abs(mean):.1%}"  # noqa: RUF001
            assert text in readme, f"{name}: {text}"
