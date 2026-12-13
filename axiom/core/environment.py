from mesa import Model
from mesa.time import RandomActivation
from .agent import TrendFollower, Contrarian, NoiseTrader, RLAgent
from .market import Market
from axiom.utils.metrics import calculate_gini
import pandas as pd
import os

class AxiomModel(Model):
    """
    The AXIOM Simulation Model.
    Supports heterogeneous rule-based, zero-intelligence, and RL agents,
    configurable market clearing, and Causal Policy Injection (God Mode).
    """
    def __init__(
        self,
        num_trend_followers=10,
        num_contrarians=10,
        num_rl_agents=0,
        num_noise_traders=10,
        clearing_mode="double_auction",
        tax_rate=0.0,
        redistribute_tax=False,
        seed=None,
    ):
        super().__init__(seed=seed)
        self.num_agents = (
            num_trend_followers + num_contrarians + num_rl_agents + num_noise_traders
        )
        self.schedule = RandomActivation(self)
        self.market = Market(tax_rate=tax_rate)
        self.clearing_mode = clearing_mode
        self.redistribute_tax = redistribute_tax
        self.price_history = [100.0]
        self.trade_logs = []
        self.agent_logs = []
        self.market_logs = []
        self.intervention_logs = []
        self.coalitions = {}  # coalition_id -> list of member agent_ids

        # Create agents
        for i in range(num_rl_agents):
            a = RLAgent(f"RL_{i}", self, risk_type="RiskNeutral")
            self.schedule.add(a)

        for i in range(num_trend_followers):
            a = TrendFollower(f"TF_{i}", self)
            self.schedule.add(a)

        for i in range(num_contrarians):
            a = Contrarian(f"C_{i}", self)
            self.schedule.add(a)

        for i in range(num_noise_traders):
            a = NoiseTrader(f"NT_{i}", self)
            self.schedule.add(a)

    def step(self):
        """
        Advance the simulation by one step.
        """
        # 1. Agents act (submit orders to market)
        self.schedule.step()

        # 2. Market clears
        trades = self.market.clear(mode=self.clearing_mode)
        step_tax = 0.0
        
        # 3. Update agent balances based on trades
        for trade in trades:
            buyer = self.schedule.agents[self.get_agent_index(trade['buyer_id'])]
            seller = self.schedule.agents[self.get_agent_index(trade['seller_id'])]
            
            # Buyer pays, seller receives net of transaction tax
            cost = trade['price'] * trade['quantity']
            tax = trade.get('tax', 0.0)
            step_tax += tax
            buyer.wealth -= cost
            buyer.inventory += trade['quantity']
            
            seller.wealth += (cost - tax)
            seller.inventory -= trade['quantity']
            
            # Log the trade
            self.trade_logs.append({
                "step": self.schedule.steps,
                **trade
            })

        # Optional UBI-style redistribution of transaction tax
        if self.redistribute_tax and step_tax > 0 and self.schedule.agents:
            dividend = step_tax / len(self.schedule.agents)
            for agent in self.schedule.agents:
                agent.wealth += dividend

        # 4. Record current price and market metrics
        self.price_history.append(self.market.last_price)
        market_state = self.market.get_market_state()
        gini = calculate_gini([a.wealth for a in self.schedule.agents])
        self.market_logs.append({
            "step": self.schedule.steps,
            **market_state,
            "gini": gini,
            "tax_rate": self.market.tax_rate,
            "total_tax_collected": self.market.total_tax_collected,
            "clearing_mode": self.clearing_mode,
        })

        # 5. Log agent wealth for Gini calculation later
        for agent in self.schedule.agents:
            self.agent_logs.append({
                "step": self.schedule.steps,
                "agent_id": agent.unique_id,
                "type": agent.type,
                "wealth": agent.wealth,
                "inventory": agent.inventory,
                "coalition_id": agent.coalition_id,
                "last_signal": agent.last_signal
            })

    def inject_policy(self, policy_type, **params):
        """
        Causal Policy Injection ('God Mode') to test economic interventions mid-simulation.
        Supported policy_type values:
          - 'tax': rate (float), redistribute (bool)
          - 'stimulus': amount (float), target ('all' | 'bottom')
          - 'supply_shock': multiplier (float)
          - 'price_shock': multiplier (float)
          - 'clearing_mode': mode ('double_auction' | 'walrasian')
        """
        step = self.schedule.steps
        if policy_type == "tax":
            self.market.tax_rate = float(params.get("rate", 0.05))
            if "redistribute" in params:
                self.redistribute_tax = bool(params["redistribute"])
        elif policy_type == "stimulus":
            amount = float(params.get("amount", 20.0))
            target = params.get("target", "all")
            agents = list(self.schedule.agents)
            if target == "bottom" and agents:
                agents = sorted(agents, key=lambda a: a.wealth)[: max(1, len(agents) // 2)]
            for agent in agents:
                agent.wealth += amount
        elif policy_type == "supply_shock":
            multiplier = float(params.get("multiplier", 0.5))
            for agent in self.schedule.agents:
                agent.inventory = max(0, int(round(agent.inventory * multiplier)))
        elif policy_type == "price_shock":
            multiplier = float(params.get("multiplier", 1.2))
            self.market.last_price = max(1.0, round(self.market.last_price * multiplier, 2))
        elif policy_type == "clearing_mode":
            mode = params.get("mode", "double_auction")
            if mode in ("double_auction", "walrasian"):
                self.clearing_mode = mode
        else:
            raise ValueError(f"Unknown policy_type: {policy_type}")

        record = {"step": step, "policy_type": policy_type, "params": str(params)}
        self.intervention_logs.append(record)
        return record

    def get_agent_index(self, agent_id):
        """Helper to find agent by ID in the scheduler."""
        for i, agent in enumerate(self.schedule.agents):
            if agent.unique_id == agent_id:
                return i
        return None

    def save_logs(self, run_id="latest"):
        """Save simulation, market, and intervention logs to CSV files."""
        os.makedirs("data/logs", exist_ok=True)
        trade_cols = ["step", "price", "quantity", "buyer_id", "seller_id", "tax"]
        agent_cols = ["step", "agent_id", "type", "wealth", "inventory", "coalition_id", "last_signal"]
        market_cols = [
            "step", "last_price", "best_bid", "best_ask", "spread",
            "bid_depth", "ask_depth", "volume", "gini", "tax_rate",
            "total_tax_collected", "clearing_mode",
        ]
        intervention_cols = ["step", "policy_type", "params"]

        pd.DataFrame(self.trade_logs, columns=trade_cols).to_csv(
            f"data/logs/trades_{run_id}.csv", index=False
        )
        pd.DataFrame(self.agent_logs, columns=agent_cols).to_csv(
            f"data/logs/agents_{run_id}.csv", index=False
        )
        pd.DataFrame(self.market_logs, columns=market_cols).to_csv(
            f"data/logs/market_{run_id}.csv", index=False
        )
        pd.DataFrame(self.intervention_logs, columns=intervention_cols).to_csv(
            f"data/logs/interventions_{run_id}.csv", index=False
        )
        print(f"Logs saved to data/logs/")

if __name__ == "__main__":
    # Test run
    model = AxiomModel()
    for i in range(50):
        model.step()
    model.save_logs()
