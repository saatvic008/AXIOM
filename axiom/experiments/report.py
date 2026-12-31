"""Runs the full evaluation and writes JSON and Markdown reports."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from axiom.experiments.evaluate import BASELINES, compare, run_episode
from axiom.experiments.scenarios import SCENARIOS, TEST_SEEDS, TRAIN_SEEDS, VALIDATION_SEEDS
from axiom.rl.policy import NumpyPolicy

LABELS = {
    "ppo": "PPO",
    "ppo_coalition": "PPO, coalition reward",
    "hold": "Hold",
    "random": "Random",
    "trend": "Trend",
    "contrarian": "Contrarian",
    "market_maker": "Market maker",
}


def signal_statistics(policies: Sequence[NumpyPolicy], seeds: Sequence[int]) -> dict[str, float]:
    """How the learned agents use the coalition signal in the normal scenario."""
    joined = shared = total = 0
    counts: Counter[int] = Counter()
    for policy in policies:
        for seed in seeds:
            for signals in run_episode(policy, SCENARIOS["normal"], seed).signals:
                groups = Counter(x for x in signals if x > 0)
                counts.update(signals)
                total += len(signals)
                joined += sum(groups.values())
                shared += sum(n for n in groups.values() if n > 1)
    return {
        "share_signalling_any_coalition": joined / total,
        "share_in_coalition_of_two_or_more": shared / total,
        "most_common_signal_share": counts.most_common(1)[0][1] / total,
    }


def run_evaluation(
    policy_paths: Sequence[str | Path],
    coalition_paths: Sequence[str | Path],
    num_seeds: int,
    output: str | Path,
    scenarios: Sequence[str] | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """Evaluate on the first ``num_seeds`` held-out seeds and write the reports."""
    if not 2 <= num_seeds <= len(TEST_SEEDS):
        raise ValueError(f"seeds must be between 2 and {len(TEST_SEEDS)}")
    policies = [NumpyPolicy.load(p) for p in policy_paths]
    coalition = [NumpyPolicy.load(p) for p in coalition_paths]
    strategies: dict[str, Sequence[str | NumpyPolicy]] = {"ppo": policies}
    if coalition:
        strategies["ppo_coalition"] = coalition
    strategies |= {name: [name] for name in BASELINES}
    seeds = TEST_SEEDS[:num_seeds]
    result = compare(strategies, seeds, scenarios or tuple(SCENARIOS), workers=workers)
    result["design"] |= {
        "ppo_training_seeds": len(policies),
        "coalition_training_seeds": len(coalition),
        "seed_ranges": {
            "training": [TRAIN_SEEDS.start, TRAIN_SEEDS.stop],
            "validation": [VALIDATION_SEEDS.start, VALIDATION_SEEDS.stop],
            "held_out_test": [TEST_SEEDS.start, TEST_SEEDS.stop],
        },
        "policies": [p.metadata for p in policies],
    }
    if coalition:
        result["coalition_ablation"] = {
            "independent_reward": signal_statistics(policies, seeds[:20]),
            "coalition_reward": signal_statistics(coalition, seeds[:20]),
        }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    path.with_suffix(".md").write_text(render_markdown(result))
    return result


def _interval(row: dict[str, float], percent: bool = True) -> str:
    if percent:
        return f"{row['mean']:+.1%} [{row['ci_low']:+.1%}, {row['ci_high']:+.1%}]"
    return f"{row['mean']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]"


def render_markdown(result: dict[str, Any]) -> str:
    design = result["design"]
    lines = [
        "# Held-out evaluation",
        "",
        f"{design['num_seeds']} market seeds, {design['steps']} steps, "
        f"{design['evaluated_agents']} evaluated agents among "
        f"{sum(design['background_agents'].values())} rule-based agents. PPO is the average of "
        f"{design['ppo_training_seeds']} independently trained policies. Brackets are 95% "
        "bootstrap intervals over market seeds. They are not corrected for multiple comparisons.",
        "",
    ]
    for name, scenario in result["scenarios"].items():
        seen = "seen in training" if scenario["seen_in_training"] else "not seen in training"
        lines += [
            f"## {name.replace('_', ' ').capitalize()}",
            "",
            f"{scenario['description']} ({seen}.)",
            "",
            "| Strategy | Trading return | At fundamental value | Max drawdown | Volatility "
            "| Tax paid | Turnover | Fills | Market Gini |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for strategy, m in scenario["strategies"].items():
            lines.append(
                f"| {LABELS[strategy]} | {_interval(m['trading_return'])} "
                f"| {_interval(m['return_at_fundamental'])} "
                f"| {m['max_drawdown']['mean']:.1%} | {m['volatility']['mean']:.2%} "
                f"| {m['tax_paid']['mean']:.1%} | {m['turnover']['mean']:.1f}x "
                f"| {m['fills']['mean']:.0f} | {_interval(m['market_gini'], percent=False)} |"
            )
        if scenario["paired_return_difference"]:
            lines += [
                "",
                "| PPO return minus | Paired difference | Seeds where PPO wins |",
                "|---|---|---:|",
            ]
            for strategy, d in scenario["paired_return_difference"].items():
                lines.append(f"| {LABELS[strategy]} | {_interval(d)} | {d['win_rate']:.0%} |")
        members = scenario["strategies"].get("ppo", {}).get("members")
        if members:
            text = ", ".join(f"{m:+.1%}" for m in members)
            lines += ["", f"Mean return of each PPO training seed: {text}."]
        lines.append("")
    if "coalition_ablation" in result:
        a = result["coalition_ablation"]
        lines += [
            "## Coalition reward ablation",
            "",
            "The environment assigns reward sharing to agents that send the same signal. "
            "These numbers describe how policies used that assigned mechanism.",
            "",
            "| | Independent reward | Coalition reward |",
            "|---|---:|---:|",
        ]
        for key in a["independent_reward"]:
            lines.append(
                f"| {key.replace('_', ' ').capitalize()} | {a['independent_reward'][key]:.0%} "
                f"| {a['coalition_reward'][key]:.0%} |"
            )
        lines.append("")
    return "\n".join(lines)
