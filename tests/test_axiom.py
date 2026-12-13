import os
import tempfile
import unittest

os.environ.setdefault("KERAS_HOME", tempfile.gettempdir())

from fastapi.testclient import TestClient

from axiom.analysis.report import generate_report
from axiom.api.server import app
from axiom.core.environment import AxiomModel
from axiom.core.market import Market
from axiom.rl.gym_wrapper import AxiomGymEnv
from axiom.utils.metrics import calculate_gini
from axiom.viz.network_d3 import export_network_json, render_d3_network_html


class TestAxiomCore(unittest.TestCase):
    def test_market_double_auction_and_tax(self):
        m = Market(tax_rate=0.1)
        m.submit_order("buy", 105.0, 2, "B1")
        m.submit_order("sell", 95.0, 2, "S1")
        trades = m.clear(mode="double_auction")
        self.assertEqual(len(trades), 1)
        self.assertAlmostEqual(trades[0]["price"], 100.0)
        self.assertAlmostEqual(trades[0]["tax"], 20.0)
        self.assertAlmostEqual(m.total_tax_collected, 20.0)

    def test_market_walrasian_clearing(self):
        m = Market()
        m.submit_order("buy", 110.0, 3, "B1")
        m.submit_order("sell", 90.0, 2, "S1")
        trades = m.clear(mode="walrasian")
        self.assertGreater(len(trades), 0)
        self.assertEqual(sum(t["quantity"] for t in trades), 2)

    def test_simulation_generates_trades_and_god_mode(self):
        model = AxiomModel(
            num_trend_followers=5,
            num_contrarians=5,
            num_noise_traders=6,
            seed=123,
        )
        for _ in range(25):
            model.step()
        self.assertGreater(len(model.trade_logs), 0)

        model.inject_policy("tax", rate=0.05, redistribute=True)
        model.inject_policy("stimulus", amount=25.0, target="bottom")
        model.inject_policy("supply_shock", multiplier=0.5)
        model.inject_policy("price_shock", multiplier=1.1)
        model.inject_policy("clearing_mode", mode="walrasian")
        self.assertEqual(model.clearing_mode, "walrasian")
        self.assertEqual(len(model.intervention_logs), 5)

    def test_gini_edge_cases(self):
        self.assertEqual(calculate_gini([]), 0.0)
        self.assertEqual(calculate_gini([0.0, 0.0]), 0.0)
        self.assertAlmostEqual(calculate_gini([100.0, 100.0, 100.0]), 0.0)


class TestAxiomAnalysisVizApiRL(unittest.TestCase):
    def test_report_and_d3_viz(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = os.path.join(tmpdir, "logs")
            report_dir = os.path.join(tmpdir, "reports")
            os.makedirs(log_dir, exist_ok=True)

            model = AxiomModel(num_trend_followers=4, num_contrarians=4, num_noise_traders=6, seed=7)
            for _ in range(15):
                model.step()

            import pandas as pd

            pd.DataFrame(model.trade_logs).to_csv(os.path.join(log_dir, "trades_test.csv"), index=False)
            pd.DataFrame(model.agent_logs).to_csv(os.path.join(log_dir, "agents_test.csv"), index=False)
            pd.DataFrame(model.market_logs).to_csv(os.path.join(log_dir, "market_test.csv"), index=False)

            out = generate_report(run_id="test", log_dir=log_dir, output_dir=report_dir)
            self.assertTrue(os.path.exists(out["json_path"]))
            self.assertTrue(os.path.exists(out["md_path"]))
            self.assertGreater(out["summary"]["total_trades"], 0)

            net = export_network_json(run_id="test", log_dir=log_dir)
            self.assertGreater(len(net["nodes"]), 0)
            html = render_d3_network_html(net)
            self.assertIn("d3.v7.min.js", html)

    def test_fastapi_endpoints(self):
        client = TestClient(app)
        res = client.post("/simulation/reset", json={"num_noise_traders": 6, "seed": 99})
        self.assertEqual(res.status_code, 200)
        res = client.post("/simulation/step", json={"steps": 10})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["step"], 10)
        res = client.post("/simulation/intervene", json={"policy_type": "tax", "params": {"rate": 0.03}})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(client.get("/metrics/summary").status_code, 200)
        self.assertEqual(client.get("/viz/network").status_code, 200)

    def test_rl_gym_env_step(self):
        env = AxiomGymEnv({"num_tf": 3, "num_c": 3, "num_rl": 2})
        obs, _ = env.reset()
        self.assertEqual(set(obs.keys()), {"RL_0", "RL_1"})
        actions = {"RL_0": [0, 1, 1], "RL_1": [2, 0, 1]}
        next_obs, rewards, terms, truncs, _ = env.step(actions)
        self.assertIn("RL_0", next_obs)
        self.assertIn("RL_1", rewards)
        self.assertFalse(terms["__all__"])
        self.assertFalse(truncs["__all__"])


if __name__ == "__main__":
    unittest.main()
