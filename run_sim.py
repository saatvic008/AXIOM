import argparse
import os
from axiom.core.environment import AxiomModel


def run_simulation(steps=500, save_every=50, clearing_mode="double_auction", tax_rate=0.0, seed=42):
    print(f"Starting AXIOM Simulation ({steps} steps, clearing={clearing_mode}, tax={tax_rate:.2%})...")
    model = AxiomModel(
        num_trend_followers=15,
        num_contrarians=15,
        num_noise_traders=10,
        clearing_mode=clearing_mode,
        tax_rate=tax_rate,
        seed=seed,
    )

    os.makedirs("data/logs", exist_ok=True)

    for i in range(steps):
        model.step()

        if i % save_every == 0:
            print(f"Step {i}: Price = {model.market.last_price:.2f} | Trades = {len(model.trade_logs)}")
            model.save_logs(run_id="latest")

    model.save_logs(run_id="latest")
    print(f"Simulation Complete. Total trades executed: {len(model.trade_logs)}")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run an AXIOM market simulation.")
    parser.add_argument("--steps", type=int, default=500, help="Number of simulation steps.")
    parser.add_argument("--clearing", choices=["double_auction", "walrasian"], default="double_auction")
    parser.add_argument("--tax", type=float, default=0.0, help="Transaction tax rate (e.g. 0.02).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    run_simulation(steps=args.steps, clearing_mode=args.clearing, tax_rate=args.tax, seed=args.seed)
