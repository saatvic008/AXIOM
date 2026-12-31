# AXIOM

**[Open the live demo](https://axiom-market.onrender.com)** (no sign-in; the free server may need about a minute to wake up)

[![CI](https://github.com/saatvic008/AXIOM/actions/workflows/ci.yml/badge.svg)](https://github.com/saatvic008/AXIOM/actions/workflows/ci.yml)
[![Live deployment](https://github.com/saatvic008/AXIOM/actions/workflows/verify-deployment.yml/badge.svg)](https://github.com/saatvic008/AXIOM/actions/workflows/verify-deployment.yml)

AXIOM is a multi-agent market simulator. Rule-based traders and PPO agents trade one asset through a real limit order book. You can tax them, pay stimulus, destroy supply or shock the asset's value while the market runs, and see who gains and who pays.

![The dashboard after a price shock](docs/dashboard.png)

- **Exact accounting.** Money is integer cents and settlement goes through one ledger. Money and units are checked for conservation after every step, and property-based tests try to break them.
- **A real order book.** Price-time priority, partial fills, expiry, cancellation, reserved funds and no self-trading. It clears as a continuous double auction or as a uniform-price call auction.
- **Trained agents.** PPO with a shared policy, trained in Ray RLlib. The trained network runs in the live demo with NumPy alone.
- **Controlled experiments.** Every strategy takes the same seats in the same markets on 100 held-out seeds, and results come with confidence intervals.

## Results

Mean trading return over 200 steps on 100 held-out market seeds, with 95% bootstrap intervals. PPO is the average of three independently trained policies.

| Strategy | Normal | 1% tax | Price shock* | Supply shock* | No trend followers* |
|---|---|---|---|---|---|
| **PPO** | +7.1% <sub>+6.6% to +7.7%</sub> | +4.2% <sub>+3.7% to +4.7%</sub> | −19.8% <sub>−21.0% to −18.6%</sub> | −17.5% <sub>−20.6% to −14.3%</sub> | +2.5% <sub>+2.2% to +2.8%</sub> |
| Market maker | +5.2% <sub>+4.6% to +5.8%</sub> | −1.4% <sub>−2.0% to −0.8%</sub> | −12.4% <sub>−13.5% to −11.4%</sub> | −18.6% <sub>−20.3% to −17.0%</sub> | +3.8% <sub>+3.4% to +4.2%</sub> |
| Random | +2.2% <sub>+1.6% to +2.8%</sub> | −5.3% <sub>−5.8% to −4.7%</sub> | −12.2% <sub>−13.1% to −11.4%</sub> | −23.5% <sub>−24.9% to −22.1%</sub> | +0.6% <sub>+0.2% to +1.0%</sub> |
| Contrarian | +1.6% <sub>+0.8% to +2.3%</sub> | −1.9% <sub>−2.5% to −1.2%</sub> | −20.5% <sub>−21.8% to −19.2%</sub> | −20.8% <sub>−24.1% to −17.7%</sub> | −0.2% <sub>−0.6% to +0.2%</sub> |
| Hold (never trades) | −0.1% <sub>−0.5% to +0.4%</sub> | −0.5% <sub>−0.9% to −0.0%</sub> | −14.3% <sub>−14.7% to −14.0%</sub> | −23.1% <sub>−23.4% to −22.7%</sub> | −0.1% <sub>−0.4% to +0.3%</sub> |
| Trend follower | −37.2% <sub>−39.5% to −34.9%</sub> | −42.2% <sub>−44.6% to −39.7%</sub> | −40.9% <sub>−43.4% to −38.3%</sub> | −42.8% <sub>−47.3% to −38.0%</sub> | −3.8% <sub>−4.5% to −3.1%</sub> |

\* never seen in training

What this shows, including where it fails:

1. **PPO beats every baseline in the conditions it was trained for.** In the normal market the strongest baseline is the hand-written market maker, and PPO's margin is 1.9 percentage points (1.3 to 2.6). With a tax the strongest baseline is not trading at all, and the margin is 4.7 percentage points (4.2 to 5.1). All differences are paired by market seed.
2. **It learned to make markets.** The policies almost always post passive orders and wait for others to cross the spread. They also earn the same return when their holdings are valued at the hidden fundamental value, so the gain does not come from moving the price they are marked at.
3. **Most of the profit comes from trend followers.** Without them PPO's return falls from +7.1% to +2.5%, and the simple market maker does better.
4. **It fails under a price shock.** It buys as the price falls, spends almost all its cash within about ten steps, and ends 5.5 percentage points (4.5 to 6.4) behind an agent that never trades. Under a supply shock its difference from the market maker, 1.1 percentage points (−2.4 to 4.7), is not distinguishable from zero.
5. **Coalition rewards made no clear difference.** An ablation trained three more policies with 30% of the reward shared among agents that send the same signal. In the normal market they do 0.2 percentage points (0.0 to 0.4) better, and an earlier set of trainings gave a difference of the opposite sign. Agents without any shared reward still sent matching signals 81% of the time, so matching signals are not evidence of cooperation.

[results/evaluation.md](results/evaluation.md) has every metric: drawdown, volatility, tax paid, turnover, fills, market Gini, paired differences and each training seed.

## Architecture

```mermaid
flowchart LR
  subgraph core [axiom.core, standard library only]
    A[Agents<br>random, trend, contrarian,<br>market maker] -->|limit orders| B[Order book<br>double or call auction]
    B -->|fills| L[Ledger<br>cash, units, reservations,<br>tax, treasury]
    S[Simulation loop<br>seeded streams, interventions] --> A
    L -->|invariants checked each step| S
  end
  P[NumPy policy] -->|orders| B
  subgraph rl [axiom.rl, optional extra]
    E[RLlib environment] --> T[PPO training] -->|export weights| P
  end
  S --> E
  S --> X[Paired evaluation] --> R[(Recorded results)]
  S --> F[FastAPI<br>isolated runs, limits]
  P --> F
  R --> F
  F --> W[Dashboard]
```

| Path | Contents |
|---|---|
| `axiom/core` | Ledger, order book, agents, simulation loop, interventions |
| `axiom/rl` | Observations, actions, rewards, RLlib environment, training, NumPy inference |
| `axiom/experiments` | Seed splits, scenarios, paired evaluation, reports |
| `axiom/api`, `axiom/web` | HTTP API and the dashboard (plain JavaScript, no build step) |
| `axiom/artifacts` | The policy and the recorded results that the server ships with |

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Python 3.11 or 3.12.

```bash
git clone https://github.com/saatvic008/AXIOM && cd AXIOM
uv sync
uv run axiom serve                 # dashboard on http://127.0.0.1:8000
uv run axiom simulate --steps 500 --ppo 4 --tax 0.01 --output data/run
```

`simulate` prints a SHA-256 digest of every trade and balance. The same command gives the same digest.

With Docker: `docker build -t axiom . && docker run -p 8000:8000 axiom`.

## API

Interactive reference: [axiom-market.onrender.com/docs](https://axiom-market.onrender.com/docs).

```bash
API=https://axiom-market.onrender.com/api
RUN=$(curl -s $API/runs -H 'Content-Type: application/json' \
  -d '{"num_ppo": 4, "seed": 7}' | python3 -c 'import json,sys; print(json.load(sys.stdin)["run_id"])')

curl -s $API/runs/$RUN/step -H 'Content-Type: application/json' -d '{"steps": 50}'
curl -s $API/runs/$RUN/interventions -H 'Content-Type: application/json' \
  -d '{"kind": "stimulus", "amount": 200, "target": "bottom"}'
curl -s "$API/runs/$RUN/history?since=40"
```

Runs live in memory under random 128-bit IDs. A run accepts one request at a time, stops after 2,000 steps and is deleted after 30 idle minutes. The number of runs, agents, steps per request, body size and parallel computations are capped. Training is not exposed over HTTP, and the one administrative endpoint answers 403 unless the server has a token. [.env.example](.env.example) lists the settings.

## Reproduce the experiments

```bash
uv sync --extra rl                 # adds Ray and PyTorch

# Six trainings of 120,000 market steps each; about 6 minutes each on one CPU core.
for seed in 0 1 2; do
  uv run axiom train --seed $seed --output runs/ppo-seed$seed
  uv run axiom train --seed $seed --coalition-weight 0.3 --output runs/coalition-seed$seed
done

# Held-out evaluation. Use results/policies/*.npz to skip the training.
uv run axiom evaluate --seeds 100 \
  --policy runs/ppo-seed*/policy.npz --coalition runs/coalition-seed*/policy.npz

# Reload a full RLlib checkpoint and export its network.
uv run axiom export --checkpoint runs/ppo-seed0/checkpoint --output policy.npz
```

Training is repeatable on the same machine and library versions. Another CPU can round differently and give slightly different policies. Evaluating the committed policies does not depend on Ray.

**Protocol.** Training draws market seeds from 0 to 9,999 and taxes of 0, 0.5 or 1%. The checkpoint with the best return on 20 validation seeds (from 10,000) is kept. Results use seeds from 20,000. The two shock scenarios never occur in training. Background agents keep their own random streams, so a difference between strategies is not caused by different random draws.

**Learning setup.** Four agents share one 64×64 tanh network. An agent observes 16 numbers: price against moving averages, volatility, spread, book imbalance, its cash and inventory shares, the tax rate and the others' signals. It chooses to hold, or a side, one of two prices and one of three sizes. Orders it cannot fund are cut to what it can. The reward is the percentage change in cash plus marked inventory, minus 0.05 times its square as a risk penalty.

## How the economy works

- One asset, one currency, no borrowing and no short selling. Every agent starts with 1,000 in cash and 10 units at a price of 100.
- A hidden fundamental value follows a mean-reverting random walk. **Random traders** quote noisy valuations that lean 30% toward it. This is an information advantage: neither the other rules nor PPO see the value.
- **Trend followers** and **contrarians** compare the price with a moving average and cross the spread. The **market maker** quotes 1% behind the last price.
- In the continuous double auction an order trades at the price of the order that was waiting. The call auction collects a step's orders and picks the price with the most volume, then the smallest imbalance, then the smallest move, then the lower price.
- Sellers pay the transaction tax. It goes to a treasury, which can share it equally. Stimulus is new money and is recorded as minted. A supply shock scales every holding and records the units destroyed or issued. A price shock moves the hidden value; the market price only moves when agents trade.
- Portfolios are valued at the volume-weighted price of the last five trading steps, so one small trade cannot revalue a whole portfolio. Trading returns leave out stimulus and tax dividends. For every account, the change in net worth equals realized plus unrealized profit plus transfers, to the cent.

## What this does not show

- It is a toy economy with invented agents. Nothing here is calibrated to real market data or says that PPO would make money in a real market.
- PPO is fitted to these particular opponents. Change the opponents or the regime and its advantage can disappear, as the last three columns show.
- Three training seeds show that the result repeats. They are too few to measure how much training varies.
- Coalitions are not emergent. The environment defines the signals and the reward sharing.
- The intervals are not corrected for multiple comparisons.
- Runs are kept in one server process. A restart deletes them, and the design does not scale past one instance.

## Tests

```bash
uv run pytest                      # unit, property-based and API tests
uv run pytest -m rl                # environment, training, checkpoint reload (needs --extra rl)
uv run pytest -m e2e               # dashboard in Chrome
uv run ruff check . && uv run mypy
```

CI runs all of them on every push, requires 85% coverage (currently 97%), checks that a simulation is reproducible, and tests the container within 512 MB of memory. A second workflow runs the browser tests against the public site. [docs/VALIDATION.md](docs/VALIDATION.md) records what was run and what came out.

## Deployment

The demo runs on Render's free plan from [Dockerfile](Dockerfile). [render.yaml](render.yaml) describes the service: create a Blueprint in Render, choose this repository and apply it. It needs no secrets. Pushes deploy automatically only if the repository is connected through Render's GitHub app; otherwise use *Manual Deploy*. `/healthz` reports the deployed commit, and `/readyz` reports whether the simulator, policy and recorded results are available.

## License

[MIT](LICENSE). The Archivo typeface is under the [SIL Open Font License](axiom/web/fonts/OFL.txt).
