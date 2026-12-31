"""Command line interface: ``axiom <command>``."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path


def _simulate(args: argparse.Namespace) -> int:
    from axiom.analysis.report import summarize_run, write_run
    from axiom.core import Simulation, SimulationConfig
    from axiom.rl.controller import PolicyController
    from axiom.rl.policy import NumpyPolicy

    config = SimulationConfig(
        num_random=args.random,
        num_trend=args.trend,
        num_contrarian=args.contrarian,
        num_rl=args.ppo,
        clearing_mode=args.clearing,
        tax_bps=round(args.tax * 10_000),
        redistribute_tax=args.redistribute,
        seed=args.seed,
    )
    sim = Simulation(config)
    controller = PolicyController(sim, NumpyPolicy.load(args.policy)) if args.ppo else None
    for _ in range(args.steps):
        sim.step(controller.orders() if controller else None)
    summary = write_run(sim, args.output) if args.output else summarize_run(sim)
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0
    market, wealth = summary["market"], summary["wealth"]
    print(f"steps {sim.step_count}   trades {market['trades']}   volume {market['volume']}")
    print(
        f"price {market['final_price']:.2f}   range {market['min_price']:.2f}"
        f" to {market['max_price']:.2f}"
    )
    print(f"gini  {wealth['final_gini']:.4f}")
    for kind, row in wealth["by_strategy"].items():
        print(f"  {kind:<12} n={row['agents']:<3} trading return {row['mean_trading_return']:+.2%}")
    print(f"digest {summary['digest']}")
    return 0


def _train(args: argparse.Namespace) -> int:
    # RLlib iterates over sets of agent names, so its results depend on Python's
    # string hashing. That can only be fixed before the interpreter starts.
    if os.environ.get("PYTHONHASHSEED") != "0":
        command = [sys.executable, "-m", "axiom", *args.argv]
        return subprocess.run(command, env={**os.environ, "PYTHONHASHSEED": "0"}).returncode

    from axiom.rl.train import TrainConfig, train

    summary = train(
        TrainConfig(
            seed=args.seed,
            iterations=args.iterations,
            steps_per_iteration=args.steps_per_iteration,
            minibatch_size=min(1000, args.steps_per_iteration),
            coalition_weight=args.coalition_weight,
            validation_episodes=args.validation_episodes,
        ),
        args.output,
    )
    print(
        f"trained {summary['env_steps']} environment steps in "
        f"{summary['wall_clock_seconds']}s; files in {args.output}"
    )
    return 0


def _export(args: argparse.Namespace) -> int:
    from axiom.rl.train import export_checkpoint

    export_checkpoint(args.checkpoint, args.output)
    print(f"wrote {args.output}")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from axiom.experiments.report import run_evaluation

    result = run_evaluation(
        args.policy, args.coalition, args.seeds, args.output, args.scenarios, args.workers
    )
    for name, scenario in result["scenarios"].items():
        print(name)
        for strategy, row in scenario["strategies"].items():
            r = row["trading_return"]
            print(f"  {strategy:<14} {r['mean']:+.2%}  [{r['ci_low']:+.2%}, {r['ci_high']:+.2%}]")
    print(f"wrote {args.output}")
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "axiom.api.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        workers=1,  # runs live in this process's memory
        log_level="warning",
        access_log=False,  # the app writes its own structured log
        limit_concurrency=100,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    from axiom.experiments.scenarios import SCENARIOS

    parser = argparse.ArgumentParser(prog="axiom", description="Multi-agent market simulator")
    commands = parser.add_subparsers(dest="command", required=True)
    default_policy = Path(__file__).parent / "artifacts" / "policy.npz"

    p = commands.add_parser("simulate", help="run a simulation")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--random", type=int, default=16)
    p.add_argument("--trend", type=int, default=10)
    p.add_argument("--contrarian", type=int, default=10)
    p.add_argument("--ppo", type=int, default=0, help="agents driven by the trained policy")
    p.add_argument("--policy", default=default_policy)
    p.add_argument(
        "--clearing", choices=["double_auction", "call_auction"], default="double_auction"
    )
    p.add_argument("--tax", type=float, default=0.0, help="for example 0.01 for 1%%")
    p.add_argument("--redistribute", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", help="directory for summary.json, market.csv and trades.csv")
    p.add_argument("--json", action="store_true", help="print the full summary as JSON")
    p.set_defaults(run=_simulate)

    p = commands.add_parser("train", help="train PPO (needs the rl extra)")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iterations", type=int, default=60)
    p.add_argument("--steps-per-iteration", type=int, default=2000)
    p.add_argument("--validation-episodes", type=int, default=20)
    p.add_argument("--coalition-weight", type=float, default=0.0)
    p.set_defaults(run=_train)

    p = commands.add_parser("export", help="reload an RLlib checkpoint and export its actor")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(run=_export)

    p = commands.add_parser("evaluate", help="compare policies with baselines on held-out seeds")
    p.add_argument(
        "--policy",
        nargs="+",
        default=[default_policy],
        help="policies from independent training seeds",
    )
    p.add_argument(
        "--coalition",
        nargs="*",
        default=[],
        help="policies trained with coalition rewards, for the ablation",
    )
    p.add_argument("--seeds", type=int, default=100)
    p.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS))
    p.add_argument("--output", default="results/evaluation.json")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.set_defaults(run=_evaluate)

    p = commands.add_parser("serve", help="start the API and dashboard")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(run=_serve)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    args.argv = argv
    try:
        return args.run(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] in ("ray", "torch", "gymnasium"):
            print("error: this command needs the rl extra: uv sync --extra rl", file=sys.stderr)
            return 2
        raise
