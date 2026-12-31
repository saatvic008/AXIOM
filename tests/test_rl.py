"""Environment contract, training, checkpoint reload and export. Needs the rl extra."""

import json

import numpy as np
import pytest

pytest.importorskip("ray")
pytestmark = pytest.mark.rl

from axiom.cli import main  # noqa: E402
from axiom.rl.env import AxiomEnv  # noqa: E402
from axiom.rl.policy import NumpyPolicy  # noqa: E402
from axiom.rl.spaces import OBSERVATION_SIZE  # noqa: E402


@pytest.fixture
def env():
    return AxiomEnv({"simulation": {"num_rl": 3, "num_random": 8}, "episode_steps": 12})


def rollout(env, seed):
    obs, infos = env.reset(seed=seed)
    rng = np.random.default_rng(0)
    trace = [obs]
    done = False
    while not done:
        actions = {a: np.array([rng.integers(13), rng.integers(4)]) for a in env.agents}
        obs, rewards, terminated, truncated, _ = env.step(actions)
        trace.append((obs, rewards))
        done = truncated["__all__"]
    return infos, trace, terminated, truncated


def test_spaces_and_observations(env):
    obs, infos = env.reset(seed=1)
    assert set(obs) == set(infos) == set(env.possible_agents) == {"slot-0", "slot-1", "slot-2"}
    for agent, value in obs.items():
        assert value.shape == (OBSERVATION_SIZE,)
        assert env.observation_spaces[agent].contains(value)
    for _ in range(10):
        obs, *_ = env.step({a: env.action_spaces[a].sample() for a in env.agents})
        assert all(env.observation_spaces[a].contains(o) for a, o in obs.items())


def test_reset_is_deterministic_and_independent(env):
    infos, first, *_ = rollout(env, 5)
    again_infos, second, *_ = rollout(env, 5)
    assert infos == again_infos
    np.testing.assert_equal(first, second)
    other_infos, *_ = rollout(env, 6)
    assert other_infos != infos


def test_episode_seeds_stay_in_the_training_range(env):
    env.reset(seed=123_456)
    for _ in range(20):
        _, infos = env.reset()
        assert 0 <= infos["slot-0"]["episode_seed"] < 10_000


def test_episodes_are_truncated_not_terminated(env):
    _, trace, terminated, truncated = rollout(env, 1)
    assert len(trace) == 13
    assert not any(terminated.values())
    assert all(truncated.values())
    with pytest.raises(RuntimeError, match="reset"):
        env.step({})


def test_rewards_match_portfolio_changes(env):
    env.reset(seed=2)
    for _ in range(12):
        accounts = env.sim.ledger.accounts
        before = {a: accounts[a].trading_value(env.sim.mark_price) for a in env.possible_agents}
        _, rewards, *_ = env.step({a: env.action_spaces[a].sample() for a in env.agents})
        for agent, reward in rewards.items():
            change = accounts[agent].trading_value(env.sim.mark_price) - before[agent]
            x = 100 * change / accounts[agent].initial_net_worth
            assert reward == pytest.approx(x - 0.05 * x * x)


def test_invalid_actions_are_refused(env):
    env.reset(seed=0)
    for bad in ([13, 0], [0, 4], [-1, 0]):
        with pytest.raises(ValueError, match="invalid action"):
            env.step({"slot-0": np.array(bad)})


def test_accounts_stay_valid_under_random_actions(env):
    rollout(env, 3)
    env.sim.ledger.check()
    assert all(a.cash >= 0 and a.inventory >= 0 for a in env.sim.ledger.accounts.values())


def test_environment_needs_a_learning_agent():
    with pytest.raises(ValueError):
        AxiomEnv({"simulation": {"num_rl": 0}})


def test_training_is_reproducible(tmp_path):
    curves = []
    for name in ("a", "b"):
        out = tmp_path / name
        args = ["train", "--iterations", "1", "--steps-per-iteration", "600", "--seed", "3"]
        assert main([*args, "--validation-episodes", "1", "--output", str(out)]) == 0
        curves.append(json.loads((out / "training.json").read_text())["curve"])
    assert curves[0] == curves[1]


def test_train_reload_export_and_evaluate(tmp_path):
    """Smoke test of the whole path, not evidence that training works."""
    out = tmp_path / "run"
    train = ["train", "--iterations", "2", "--steps-per-iteration", "400"]
    assert main([*train, "--validation-episodes", "1", "--output", str(out)]) == 0
    summary = json.loads((out / "training.json").read_text())
    assert summary["env_steps"] == 800
    assert "validation_return" in summary["curve"][-1]

    exported = tmp_path / "exported.npz"
    assert main(["export", "--checkpoint", str(out / "checkpoint"), "--output", str(exported)]) == 0
    reloaded = NumpyPolicy.load(exported)

    # The NumPy forward pass must equal RLlib's own on the restored module.
    import ray
    import torch
    from ray.rllib.algorithms.algorithm import Algorithm

    obs = np.random.default_rng(0).normal(size=(32, OBSERVATION_SIZE)).astype(np.float32)
    ray.init(num_cpus=1, include_dashboard=False, logging_level="ERROR")
    try:
        algorithm = Algorithm.from_checkpoint(str(out / "checkpoint"))
        module = algorithm.get_module("trader")
        logits = module.forward_inference({"obs": torch.from_numpy(obs)})["action_dist_inputs"]
        np.testing.assert_allclose(logits.numpy(), reloaded.logits(obs), rtol=1e-4, atol=1e-5)
        algorithm.stop()
    finally:
        ray.shutdown()

    result = tmp_path / "evaluation.json"
    evaluate = ["evaluate", "--policy", str(out / "policy.npz"), "--seeds", "2"]
    assert main([*evaluate, "--scenarios", "normal", "--output", str(result)]) == 0
    assert result.exists()
