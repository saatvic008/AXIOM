"""RLlib multi-agent environment around the simulator."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from ray.rllib.env.multi_agent_env import MultiAgentEnv

from axiom.core.config import SimulationConfig
from axiom.core.simulation import Simulation
from axiom.rl.rewards import RewardConfig, compute_rewards
from axiom.rl.spaces import ACTION_DIMS, OBSERVATION_LIMIT, OBSERVATION_SIZE, decode_action, observe

DEFAULT_EPISODE_STEPS = 200


class AxiomEnv(MultiAgentEnv):
    """Several learning traders in a market of rule-based agents.

    Config keys: ``simulation`` (:class:`SimulationConfig` fields), ``reward``
    (:class:`RewardConfig` fields), ``episode_steps``, ``tax_choices`` (a tax rate
    in basis points is drawn per episode), ``seed_range`` (``[low, high)``, from
    which episode seeds are drawn) and ``sampler_seed``.

    Episodes end by *truncation* at ``episode_steps``: the market itself has no
    terminal state, so value estimates should bootstrap past the horizon.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__()
        config = dict(config or {})
        self.sim_config = SimulationConfig(**{"num_rl": 4, **config.get("simulation", {})})
        if self.sim_config.num_rl < 1:
            raise ValueError("the environment needs at least one learning agent")
        self.reward_config = RewardConfig(**config.get("reward", {}))
        self.episode_steps = int(config.get("episode_steps", DEFAULT_EPISODE_STEPS))
        self.tax_choices = list(config.get("tax_choices", [self.sim_config.tax_bps]))
        self.seed_range = tuple(config.get("seed_range", (0, 10_000)))
        self._rng = np.random.default_rng(int(config.get("sampler_seed", 0)))

        self.possible_agents = [f"slot-{i}" for i in range(self.sim_config.num_rl)]
        self.agents: list[str] = []
        obs_space = gym.spaces.Box(
            -OBSERVATION_LIMIT, OBSERVATION_LIMIT, (OBSERVATION_SIZE,), np.float32
        )
        act_space = gym.spaces.MultiDiscrete(ACTION_DIMS)
        self.observation_spaces = dict.fromkeys(self.possible_agents, obs_space)
        self.action_spaces = dict.fromkeys(self.possible_agents, act_space)
        self.signals: dict[str, int] = {}
        self.sim: Simulation

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Start an episode.

        A ``seed`` restarts the episode sampler, so the same seed always gives
        the same episode and the same sequence of later unseeded episodes.
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        episode_seed = int(self._rng.integers(*self.seed_range))
        tax_bps = int(self._rng.choice(self.tax_choices))
        self.sim = Simulation(self.sim_config.with_changes(seed=episode_seed, tax_bps=tax_bps))
        self.signals = dict.fromkeys(self.possible_agents, 0)
        self.agents = list(self.possible_agents)
        infos = {a: {"episode_seed": episode_seed} for a in self.agents}
        return self._observations(), infos

    def step(self, action_dict: dict[str, Any]) -> tuple[dict, dict, dict, dict, dict]:
        if not self.agents:
            raise RuntimeError("no episode in progress; call reset()")
        orders = {}
        for agent_id, action in action_dict.items():
            if not self.action_spaces[agent_id].contains(np.asarray(action, dtype=np.int64)):
                raise ValueError(f"invalid action for {agent_id}: {action}")
            orders[agent_id] = decode_action(self.sim, agent_id, int(action[0]))
            self.signals[agent_id] = int(action[1])
        accounts = {a: self.sim.ledger.accounts[a] for a in self.agents}
        before = {a: acc.trading_value(self.sim.mark_price) for a, acc in accounts.items()}
        self.sim.step(orders)
        after = {a: acc.trading_value(self.sim.mark_price) for a, acc in accounts.items()}
        initial = {a: acc.initial_net_worth for a, acc in accounts.items()}
        rewards = compute_rewards(before, after, initial, self.signals, self.reward_config)

        done = self.sim.step_count >= self.episode_steps
        obs = self._observations()
        terminated = {**dict.fromkeys(self.agents, False), "__all__": False}
        truncated = {**dict.fromkeys(self.agents, done), "__all__": done}
        if done:
            self.agents = []
        return obs, rewards, terminated, truncated, {}

    def _observations(self) -> dict[str, np.ndarray]:
        return {a: observe(self.sim, a, self.signals) for a in self.possible_agents}
