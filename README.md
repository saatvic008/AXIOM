# AXIOM — Autonomous Multi-Agent RL Economy

**AXIOM** is a high-fidelity simulation platform where dozens of autonomous Reinforcement Learning (RL) and rule-based agents trade, form coalitions, and exhibit emergent market behaviors—without being programmed with the rules of economics.

> "You build the world; they invent the economy."

---

## 🚀 Vision
Most trading systems are reactive. AXIOM agents are **reasoning, negotiating, and self-organizing**. It is a living laboratory for emergent intelligence, designed for research in multi-agent systems and computational economics.

## 🧠 Key Features
- **Heterogeneous Agents:** Rule-based (`TrendFollower`, `Contrarian`), Zero-Intelligence (`NoiseTrader`), and `RLAgent`s with CRRA utility functions (`RiskAverse`, `RiskNeutral`, `RiskSeeking`).
- **Emergent Price Discovery:** Market prices emerge from Limit Order Book (LOB) interactions via **Double Auction** or **Walrasian** clearing.
- **Causal Policy Injection ("God Mode"):** Inject mid-simulation interventions—transaction taxes (with optional UBI redistribution), stimulus, supply shocks, price shocks, or clearing-mode switches—via `AxiomModel.inject_policy()` or the FastAPI endpoints.
- **Game-Theoretic Coalition Signaling:** Multi-agent RL policies blend individual and coalition utility through discrete signaling actions.
- **Research-Grade Analytics & Visualizations:** Interactive Plotly Dash dashboard, D3.js v7 force-directed trade network graphs, and automated JSON/Markdown statistical reports.

## 🛠️ Tech Stack
- **Engine:** Mesa (`<3.0`, Agent-Based Modeling)
- **Intelligence:** Ray RLlib, Gymnasium, PyTorch (PPO Multi-Agent)
- **Analytics:** NetworkX, Pandas, NumPy
- **Visualization:** Plotly Dash (Real-time), D3.js v7 (Interactive Network Graphs)
- **API:** FastAPI, Uvicorn

---

## 📈 Roadmap
- [x] **Phase 1: Simulation Foundation** — LOB, Double Auction, Walrasian clearing, and Zero-Intelligence/Rule-Based agents.
- [x] **Phase 2: RL Intelligence Layer** — Integration with Ray RLlib & Multi-Agent PPO training with CRRA utility.
- [x] **Phase 3: Emergent Complexity** — Coalition formation & Game Theoretic signaling.
- [x] **Phase 4: Research-Grade Polish** — FastAPI "God Mode" server, D3.js network visualizations, statistical reporting, and test suite.

---

## 🚦 Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Baseline Simulation
```bash
python run_sim.py --steps 500 --clearing double_auction --tax 0.0
```
Logs are saved to `data/logs/` (`trades_latest.csv`, `agents_latest.csv`, `market_latest.csv`, `interventions_latest.csv`).

### 3. Launch the Live Dashboard
```bash
python -m axiom.dashboard.app
```
View the live market dashboard at `http://127.0.0.1:8050`.

### 4. Launch the FastAPI & God Mode Server
```bash
python -m axiom.api.server
```
- Interactive API docs: `http://127.0.0.1:8000/docs`
- Live D3.js trade network: `http://127.0.0.1:8000/viz/network`
- Inject mid-simulation policies via `POST /simulation/intervene` (`tax`, `stimulus`, `supply_shock`, `price_shock`, `clearing_mode`).

### 5. Generate D3.js Network & Statistical Research Reports
```bash
python -m axiom.viz.network_d3 --run-id latest
python -m axiom.analysis.report --run-id latest
```
Outputs are written to `data/reports/network_latest.html`, `data/reports/report_latest.json`, and `data/reports/report_latest.md`.

### 6. Train the Multi-Agent RL Policies
```bash
$env:PYTHONPATH="."
python axiom/rl/train.py
```

### 7. Run the Test Suite
```bash
python -m unittest discover -s tests -v
```

---

## 📁 Project Structure
```text
axiom/
├── analysis/       # Statistical reporting & NetworkX topology metrics (report.py)
├── api/            # FastAPI server & God Mode intervention endpoints (server.py)
├── core/           # Mesa environment, LOB market, and agent classes
├── dashboard/      # Real-time Plotly Dash dashboard (app.py)
├── rl/             # Ray RLlib MultiAgentEnv wrapper & PPO training loop
├── utils/          # Gini coefficient & moving average helpers (metrics.py)
└── viz/            # D3.js force-directed network exporter & HTML renderer (network_d3.py)
tests/              # Unit & integration tests (test_axiom.py)
```

---

## 🔬 Research Focus
- Emergent price convergence in zero-intelligence vs. RL-based markets.
- Stability of coalitions under exogenous supply shocks.
- Impact of wealth redistribution policies on Gini coefficient dynamics.
