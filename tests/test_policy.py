import numpy as np
import pytest

from axiom.core import Simulation, SimulationConfig
from axiom.core.agents import OrderIntent
from axiom.rl.controller import PolicyController
from axiom.rl.policy import NumpyPolicy, PolicyFormatError
from axiom.rl.rewards import RewardConfig, compute_rewards
from axiom.rl.spaces import (
    ACTION_DIMS,
    OBSERVATION_FIELDS,
    OBSERVATION_LIMIT,
    OBSERVATION_SIZE,
    TRADE_ACTIONS,
    decode_action,
    observe,
)


def test_save_and_load_round_trip(policy, tmp_path):
    path = tmp_path / "p.npz"
    policy.save(path)
    loaded = NumpyPolicy.load(path)
    obs = np.random.default_rng(1).normal(size=(5, OBSERVATION_SIZE)).astype(np.float32)
    assert np.array_equal(policy.logits(obs), loaded.logits(obs))
    assert loaded.metadata == {"note": "random"}
    actions = loaded.act(obs)
    assert actions.shape == (5, 2)
    assert (actions < ACTION_DIMS).all()


def test_bad_policies_are_refused(policy, tmp_path):
    w, b = policy.weights, policy.biases
    for weights, biases in [
        ([], []),
        (w[:1], b[:1]),
        (w[1:], b[1:]),
        ([w[0] * np.nan, w[1]], b),
    ]:
        with pytest.raises(PolicyFormatError):
            NumpyPolicy(weights, biases)
    with pytest.raises(PolicyFormatError):
        NumpyPolicy.load(tmp_path / "missing.npz")
    pickled = tmp_path / "pickled.npz"
    np.savez(pickled, header=np.array([{"a": 1}], dtype=object))
    with pytest.raises(PolicyFormatError):
        NumpyPolicy.load(pickled)


def test_observation_is_bounded_and_hides_the_fundamental():
    sim = Simulation(SimulationConfig(num_rl=2, seed=1))
    for _ in range(30):
        sim.step()
    first = observe(sim, "slot-0", {"slot-0": 1, "slot-1": 2})
    assert first.shape == (OBSERVATION_SIZE,) == (len(OBSERVATION_FIELDS),)
    assert first.dtype == np.float32
    assert np.abs(first).max() <= OBSERVATION_LIMIT
    # Only the other agent's signal is visible.
    assert list(first[-3:]) == [0, 1, 0]
    sim._log_fundamental += 1.0
    assert np.array_equal(first, observe(sim, "slot-0", {"slot-0": 1, "slot-1": 2}))


def test_every_action_decodes_to_an_affordable_order():
    sim = Simulation(
        SimulationConfig(num_rl=1, num_random=4, initial_cash=25_000, initial_inventory=2)
    )
    account = sim.ledger.accounts["slot-0"]
    assert decode_action(sim, "slot-0", 0) is None
    for action in range(1, len(TRADE_ACTIONS)):
        order = decode_action(sim, "slot-0", action)
        assert order.quantity <= 2
        if order.side == "buy":
            assert order.price * order.quantity <= account.cash
    account.cash = account.inventory = 0
    assert all(decode_action(sim, "slot-0", a) is None for a in range(len(TRADE_ACTIONS)))
    with pytest.raises(ValueError):
        decode_action(sim, "slot-0", len(TRADE_ACTIONS))


def test_controller_is_deterministic(policy):
    digests = []
    for _ in range(2):
        sim = Simulation(SimulationConfig(num_rl=3, seed=9))
        controller = PolicyController(sim, policy)
        for _ in range(40):
            sim.step(controller.orders())
        digests.append(sim.digest())
    assert digests[0] == digests[1]
    empty = Simulation(SimulationConfig())
    assert PolicyController(empty, policy).orders() == {}


def test_reward_is_portfolio_change_with_risk_penalty():
    config = RewardConfig(risk_aversion=0.1)
    rewards = compute_rewards({"a": 1000}, {"a": 1020}, {"a": 1000}, {}, config)
    assert rewards["a"] == pytest.approx(2 - 0.1 * 4)


def test_buying_at_the_mark_earns_nothing():
    """The original reward counted cash only, so any purchase looked like a loss."""
    sim = Simulation(SimulationConfig(num_random=0, num_trend=0, num_contrarian=0, num_rl=2))
    account = sim.ledger.accounts["slot-0"]
    before = account.trading_value(sim.mark_price)
    price = sim.mark_price
    for _ in range(5):
        sim.step({"slot-0": OrderIntent("buy", price, 1), "slot-1": OrderIntent("sell", price, 1)})
    assert account.inventory == 15
    assert account.trading_value(sim.mark_price) == before


def test_coalition_reward_blends_only_members():
    before = dict.fromkeys("abcd", 1000)
    after = {"a": 1010, "b": 1000, "c": 1030, "d": 1000}
    signals = {"a": 1, "b": 1, "c": 2, "d": 0}
    config = RewardConfig(risk_aversion=0, coalition_weight=0.5)
    rewards = compute_rewards(before, after, before, signals, config)
    assert rewards == pytest.approx({"a": 0.75, "b": 0.25, "c": 3.0, "d": 0.0})
    with pytest.raises(ValueError):
        RewardConfig(coalition_weight=2)
