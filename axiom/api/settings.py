"""Server settings, read from ``AXIOM_*`` environment variables."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = PACKAGE_ROOT / "artifacts"


@dataclass(frozen=True)
class Settings:
    environment: str = "development"
    policy_path: Path = ARTIFACTS / "policy.npz"
    evaluation_path: Path = ARTIFACTS / "evaluation.json"
    max_runs: int = 40
    run_ttl_seconds: int = 1800
    max_run_steps: int = 2000
    max_concurrent_jobs: int = 2
    lock_timeout_seconds: float = 10.0
    max_body_bytes: int = 16_384
    commit: str | None = None  # set by Render, reported by /healthz
    admin_token: str | None = None  # admin endpoints stay disabled without it

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env

        def integer(name: str, default: int, low: int, high: int) -> int:
            raw = env.get(f"AXIOM_{name}")
            if raw is None:
                return default
            value = int(raw)
            if not low <= value <= high:
                raise ValueError(f"AXIOM_{name} must be between {low} and {high}")
            return value

        environment = env.get("AXIOM_ENV", cls.environment)
        if environment not in ("development", "production"):
            raise ValueError("AXIOM_ENV must be 'development' or 'production'")
        token = env.get("AXIOM_ADMIN_TOKEN") or None
        if token is not None and len(token) < 24:
            raise ValueError("AXIOM_ADMIN_TOKEN must have at least 24 characters")
        return cls(
            environment=environment,
            policy_path=Path(env.get("AXIOM_POLICY_PATH", cls.policy_path)),
            evaluation_path=Path(env.get("AXIOM_EVALUATION_PATH", cls.evaluation_path)),
            max_runs=integer("MAX_RUNS", cls.max_runs, 1, 1000),
            run_ttl_seconds=integer("RUN_TTL_SECONDS", cls.run_ttl_seconds, 10, 86_400),
            max_run_steps=integer("MAX_RUN_STEPS", cls.max_run_steps, 10, 100_000),
            max_concurrent_jobs=integer("MAX_CONCURRENT_JOBS", cls.max_concurrent_jobs, 1, 64),
            commit=env.get("RENDER_GIT_COMMIT"),
            admin_token=token,
        )
