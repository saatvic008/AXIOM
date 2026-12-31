# Validation record

Commands and outcomes from the rebuild on 31 December 2026. Local runs used a 2-core Linux VM with 15 GB of memory and no GPU.

## State of the code before the rebuild

Measured on commit `276ab45` with 500 steps, seed 42 and its default population. Its seven tests passed.

| Check | Result |
|---|---|
| Lowest cash balance | −2,089.80; 15 agents were negative |
| Lowest inventory | −35 units; 10 agents held negative inventory |
| Gini coefficient | 9.69 without tax and −43.84 with a 2% tax; valid values are from 0 to 1 |
| Self-trades | 17 of 2,996 |
| Orders resting at the end | 6,825; orders never expired |
| RL reward | Change in cash only, so selling units that an agent did not own was rewarded |
| `AxiomGymEnv.reset(seed)` | Ignored the seed |

## Checks

| Check | Command | Outcome |
|---|---|---|
| Locked install in a new environment | `uv sync --frozen --all-extras` | Succeeded |
| Lint, format, types | `ruff check .`, `ruff format --check .`, `mypy` | No findings |
| Unit, property and API tests | `pytest --cov` | All passed, 97% coverage with branches |
| RL tests | `pytest -m rl` | All passed. Includes a 2-iteration training, checkpoint reload, export, and equality of the NumPy and RLlib networks |
| Dashboard tests | `pytest -m e2e` | All 7 passed in Chrome |
| Reproducible simulation | `axiom simulate` twice with the same arguments | Same SHA-256 digest |
| Reproducible training | Two trainings with one seed | Same curve. One full training was also interrupted at iteration 35 and restarted from the beginning; all seven validation scores up to that point matched |
| Container | CI job `container`, limited to 512 MB and half a CPU | Built, ready, ran a simulation with PPO agents and an intervention, runs as a non-root user |
| Public site | Workflow `Verify deployment` and a manual check in a browser | See the workflow badge in the README |

The container could not be built on the development machine because Docker Hub was not reachable from it. It is built and tested in CI and on Render.

Two defects were found by these checks and fixed:

- A property test compared the call auction with a brute-force search and found that the best price can lie strictly between two limit prices. The first implementation only considered limit prices.
- Training with a fixed seed gave different results in each process, because RLlib iterates over sets of agent names. `axiom train` now fixes Python's hash seed.

## Experiments

| Item | Value |
|---|---|
| Trainings | 6 (3 seeds, with and without coalition reward), 120,000 environment steps and 480,000 agent decisions each |
| Time per training | 361 to 395 seconds, two at a time |
| Model selection | Best of 12 checkpoints on 20 validation seeds in the normal and tax scenarios |
| Held-out evaluation | 100 seeds × 5 scenarios × 11 policies or rules = 5,500 episodes of 200 steps, in 4 minutes 26 seconds |
| Untrained networks | 12 random initializations returned −4.2% on average on 8 validation seeds |

Learning curves are in `results/training`, policies in `results/policies`, and results in `results/evaluation.md` and `axiom/artifacts/evaluation.json`.

### The experiment was run twice

The first set of six trainings could not be repeated exactly because of the hash seed defect. After the fix, all six were trained again with the same settings, and only the second set is published. No setting was changed in between. The no-trend-followers scenario was added after the second training, when validation runs suggested where the profit came from.

| PPO, 100 held-out seeds | First set | Published set |
|---|---:|---:|
| Normal | +7.3% | +7.1% |
| 1% tax | +4.3% | +4.2% |
| Price shock | −19.0% | −19.8% |
| Supply shock | −14.7% | −17.5% |

Two apparent effects did not repeat and are not claimed: an advantage over the market maker under a supply shock (+3.9 points at first, then +1.1 with an interval that includes zero) and a small advantage of independent over coalition rewards.

## Not verified

- Behaviour under heavy public traffic. Concurrent requests are tested, but there was no load test.
- Training on a GPU, or with more than one environment runner.
- Browsers other than Chrome.
