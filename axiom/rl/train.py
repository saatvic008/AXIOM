"""PPO training, checkpointing and export with Ray RLlib."""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from axiom.experiments.scenarios import TRAIN_SEEDS, VALIDATION_SEEDS
from axiom.rl.policy import NumpyPolicy

POLICY_ID = "trader"


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 0
    iterations: int = 60
    steps_per_iteration: int = 2000  # environment steps; each holds num_rl decisions
    episode_steps: int = 200
    num_rl: int = 4
    coalition_weight: float = 0.0
    risk_aversion: float = 0.05
    lr: float = 5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    entropy_coeff: float = 0.005
    clip: float = 0.2
    epochs: int = 8
    minibatch_size: int = 1000
    hidden: tuple[int, ...] = (64, 64)
    tax_choices: tuple[int, ...] = (0, 50, 100)
    validate_every: int = 5
    validation_episodes: int = 20


def _set_seeds(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def build_algorithm(config: TrainConfig) -> Any:
    from ray.rllib.algorithms.ppo import PPOConfig
    from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig

    from axiom.rl.env import AxiomEnv

    ppo = (
        PPOConfig()
        .environment(
            AxiomEnv,
            env_config={
                "simulation": {"num_rl": config.num_rl},
                "reward": {
                    "coalition_weight": config.coalition_weight,
                    "risk_aversion": config.risk_aversion,
                },
                "episode_steps": config.episode_steps,
                "tax_choices": list(config.tax_choices),
                "seed_range": [TRAIN_SEEDS.start, TRAIN_SEEDS.stop],
                "sampler_seed": config.seed,
            },
        )
        .env_runners(num_env_runners=0)
        .multi_agent(policies={POLICY_ID}, policy_mapping_fn=_map_to_shared_policy)
        .rl_module(
            model_config=DefaultModelConfig(
                fcnet_hiddens=list(config.hidden), fcnet_activation="tanh", vf_share_layers=False
            )
        )
        .training(
            train_batch_size=config.steps_per_iteration,
            minibatch_size=config.minibatch_size,
            num_epochs=config.epochs,
            lr=config.lr,
            gamma=config.gamma,
            lambda_=config.gae_lambda,
            entropy_coeff=config.entropy_coeff,
            clip_param=config.clip,
            vf_clip_param=100.0,
            grad_clip=0.5,
        )
        .debugging(seed=config.seed, log_level="ERROR")
    )
    return ppo.build_algo()


def _map_to_shared_policy(agent_id: str, *args: Any, **kwargs: Any) -> str:
    return POLICY_ID


def export_policy(algorithm: Any, metadata: dict[str, Any] | None = None) -> NumpyPolicy:
    """Copy the actor network of an RLlib algorithm into a :class:`NumpyPolicy`."""
    state = {
        k: v.detach().cpu().numpy().astype(np.float32)
        for k, v in algorithm.get_module(POLICY_ID).state_dict().items()
    }
    layers = sorted(
        int(k.split(".")[-2])
        for k in state
        if k.startswith("encoder.")
        and ".net.mlp." in k
        and k.endswith(".weight")
        and "critic" not in k
    )
    prefix = next(
        k.split(".net.mlp.")[0]
        for k in state
        if k.startswith("encoder.") and ".net.mlp." in k and "critic" not in k
    )
    names = [f"{prefix}.net.mlp.{i}" for i in layers] + ["pi.net.mlp.0"]
    return NumpyPolicy(
        [state[f"{n}.weight"] for n in names], [state[f"{n}.bias"] for n in names], metadata
    )


def train(
    config: TrainConfig, output_dir: str | Path, log: Callable[[str], None] = print
) -> dict[str, Any]:
    """Train PPO and write everything needed to reproduce or resume the run.

    Writes ``checkpoint/`` (full RLlib state of the last iteration),
    ``policy.npz`` (actor with the best validation score) and ``training.json``.
    Model selection uses validation seeds only, never the held-out test seeds.
    """
    os.environ.setdefault("RAY_USAGE_STATS_ENABLED", "0")
    import ray

    from axiom.experiments.evaluate import validation_score

    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    _set_seeds(config.seed)
    ray.init(num_cpus=1, include_dashboard=False, ignore_reinit_error=True, logging_level="ERROR")
    seeds = VALIDATION_SEEDS[: config.validation_episodes]
    curve: list[dict[str, Any]] = []
    best_score = -np.inf
    started = time.perf_counter()
    try:
        algorithm = build_algorithm(config)
        for iteration in range(1, config.iterations + 1):
            result = algorithm.train()
            point: dict[str, Any] = {
                "iteration": iteration,
                "env_steps": iteration * config.steps_per_iteration,
                # Sum over the learning agents of the per-episode reward.
                "episode_reward": float(result["env_runners"]["episode_return_mean"]),
            }
            if iteration % config.validate_every == 0 or iteration == config.iterations:
                policy = export_policy(algorithm)
                score = validation_score(policy, seeds, config.num_rl, config.episode_steps)
                point["validation_return"] = score
                if score > best_score:
                    best_score = score
                    policy.metadata = {
                        "algorithm": "PPO (Ray RLlib)",
                        "ray_version": ray.__version__,
                        "selected_iteration": iteration,
                        "validation_return": score,
                        "train_config": asdict(config),
                    }
                    policy.save(output / "policy.npz")
                log(
                    f"[{iteration}/{config.iterations}] reward={point['episode_reward']:.2f} "
                    f"validation_return={score:+.4f} best={best_score:+.4f}"
                )
            curve.append(point)
        algorithm.save_to_path(str(output / "checkpoint"))
        algorithm.stop()
    finally:
        ray.shutdown()
    summary = {
        "config": asdict(config),
        "wall_clock_seconds": round(time.perf_counter() - started, 1),
        "env_steps": config.iterations * config.steps_per_iteration,
        "agent_decisions": config.iterations * config.steps_per_iteration * config.num_rl,
        "best_validation_return": best_score,
        "curve": curve,
    }
    (output / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def export_checkpoint(checkpoint_dir: str | Path, policy_path: str | Path) -> NumpyPolicy:
    """Restore a full RLlib checkpoint and export its actor."""
    os.environ.setdefault("RAY_USAGE_STATS_ENABLED", "0")
    import ray
    from ray.rllib.algorithms.algorithm import Algorithm

    source = Path(checkpoint_dir).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"checkpoint not found: {source}")
    ray.init(num_cpus=1, include_dashboard=False, ignore_reinit_error=True, logging_level="ERROR")
    try:
        algorithm = Algorithm.from_checkpoint(str(source))
        policy = export_policy(algorithm, {"algorithm": "PPO (Ray RLlib)", "source": source.name})
        algorithm.stop()
    finally:
        ray.shutdown()
    policy.save(policy_path)
    return policy
