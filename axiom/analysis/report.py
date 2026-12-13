import argparse
import json
import os
import networkx as nx
import numpy as np
import pandas as pd
from axiom.utils.metrics import calculate_gini


def build_trade_network(trades_df, agents_df=None):
    """Construct a weighted NetworkX graph from executed trades."""
    G = nx.Graph()
    if trades_df is None or trades_df.empty:
        return G

    agent_meta = {}
    if agents_df is not None and not agents_df.empty:
        latest_step = agents_df["step"].max()
        latest = agents_df[agents_df["step"] == latest_step]
        for _, row in latest.iterrows():
            agent_meta[row["agent_id"]] = {
                "type": row["type"],
                "wealth": float(row["wealth"]),
                "inventory": int(row["inventory"]),
                "coalition_id": None if pd.isna(row["coalition_id"]) else str(row["coalition_id"]),
            }

    for _, row in trades_df.iterrows():
        buyer = row["buyer_id"]
        seller = row["seller_id"]
        qty = float(row.get("quantity", 1))
        if G.has_edge(buyer, seller):
            G[buyer][seller]["weight"] += qty
            G[buyer][seller]["trades"] += 1
        else:
            G.add_edge(buyer, seller, weight=qty, trades=1)

    for node in G.nodes():
        meta = agent_meta.get(node, {})
        G.nodes[node]["type"] = meta.get("type", "Unknown")
        G.nodes[node]["wealth"] = meta.get("wealth", 100.0)
        G.nodes[node]["coalition_id"] = meta.get("coalition_id")

    return G


def _price_statistics(trades_df, market_df):
    """Compute price discovery and volatility metrics."""
    if market_df is not None and not market_df.empty:
        prices = market_df["last_price"].astype(float).values
    elif trades_df is not None and not trades_df.empty:
        prices = trades_df["price"].astype(float).values
    else:
        return {
            "initial_price": 100.0,
            "final_price": 100.0,
            "mean_price": 100.0,
            "std_price": 0.0,
            "min_price": 100.0,
            "max_price": 100.0,
            "return_volatility": 0.0,
            "lag1_autocorr": 0.0,
        }

    returns = np.diff(prices) / np.where(prices[:-1] == 0, 1.0, prices[:-1]) if len(prices) > 1 else np.array([0.0])
    lag1 = float(np.corrcoef(returns[:-1], returns[1:])[0, 1]) if len(returns) > 2 and np.std(returns) > 0 else 0.0
    if np.isnan(lag1):
        lag1 = 0.0

    return {
        "initial_price": round(float(prices[0]), 4),
        "final_price": round(float(prices[-1]), 4),
        "mean_price": round(float(np.mean(prices)), 4),
        "std_price": round(float(np.std(prices)), 4),
        "min_price": round(float(np.min(prices)), 4),
        "max_price": round(float(np.max(prices)), 4),
        "return_volatility": round(float(np.std(returns)), 6),
        "lag1_autocorr": round(lag1, 4),
    }


def _wealth_statistics(agents_df):
    """Compute Gini trajectory, top-10% share, and per-type wealth breakdown."""
    if agents_df is None or agents_df.empty:
        return {"initial_gini": 0.0, "final_gini": 0.0, "mean_gini": 0.0, "top10_share": 0.0, "by_type": {}}

    gini_by_step = agents_df.groupby("step")["wealth"].apply(lambda s: calculate_gini(s.tolist()))
    latest_step = agents_df["step"].max()
    latest = agents_df[agents_df["step"] == latest_step]

    wealths = np.sort(latest["wealth"].astype(float).values)
    total_w = np.sum(wealths)
    k = max(1, int(np.ceil(0.1 * len(wealths))))
    top10_share = float(np.sum(wealths[-k:]) / total_w) if total_w > 0 else 0.0

    by_type = {}
    for agent_type, grp in latest.groupby("type"):
        by_type[str(agent_type)] = {
            "count": int(len(grp)),
            "mean_wealth": round(float(grp["wealth"].mean()), 2),
            "std_wealth": round(float(grp["wealth"].std(ddof=0)), 2),
            "mean_inventory": round(float(grp["inventory"].mean()), 2),
        }

    return {
        "initial_gini": round(float(gini_by_step.iloc[0]), 4),
        "final_gini": round(float(gini_by_step.iloc[-1]), 4),
        "mean_gini": round(float(gini_by_step.mean()), 4),
        "top10_share": round(top10_share, 4),
        "by_type": by_type,
    }


def _network_statistics(G):
    """Compute NetworkX topology metrics on the trade graph."""
    if G.number_of_nodes() == 0:
        return {
            "nodes": 0,
            "edges": 0,
            "density": 0.0,
            "avg_clustering": 0.0,
            "connected_components": 0,
            "top_hubs": [],
        }

    degrees = sorted(G.degree(weight="weight"), key=lambda x: x[1], reverse=True)
    return {
        "nodes": int(G.number_of_nodes()),
        "edges": int(G.number_of_edges()),
        "density": round(float(nx.density(G)), 4),
        "avg_clustering": round(float(nx.average_clustering(G)), 4),
        "connected_components": int(nx.number_connected_components(G)),
        "top_hubs": [{"agent_id": n, "weighted_degree": round(float(d), 2)} for n, d in degrees[:5]],
    }


def summarize_run(run_id="latest", log_dir="data/logs"):
    """Load logs for a run_id and return a structured statistical summary dict."""
    trades_path = os.path.join(log_dir, f"trades_{run_id}.csv")
    agents_path = os.path.join(log_dir, f"agents_{run_id}.csv")
    market_path = os.path.join(log_dir, f"market_{run_id}.csv")
    interventions_path = os.path.join(log_dir, f"interventions_{run_id}.csv")

    trades_df = pd.read_csv(trades_path) if os.path.exists(trades_path) else pd.DataFrame()
    agents_df = pd.read_csv(agents_path) if os.path.exists(agents_path) else pd.DataFrame()
    market_df = pd.read_csv(market_path) if os.path.exists(market_path) else pd.DataFrame()
    interventions_df = pd.read_csv(interventions_path) if os.path.exists(interventions_path) else pd.DataFrame()

    G = build_trade_network(trades_df, agents_df)

    total_trades = int(len(trades_df))
    total_volume = int(trades_df["quantity"].sum()) if not trades_df.empty and "quantity" in trades_df else 0
    total_tax = float(trades_df["tax"].sum()) if not trades_df.empty and "tax" in trades_df else 0.0
    steps = int(agents_df["step"].max()) if not agents_df.empty else 0

    coalitions = {}
    if not agents_df.empty and "coalition_id" in agents_df:
        latest = agents_df[agents_df["step"] == agents_df["step"].max()]
        coal_series = latest["coalition_id"].dropna()
        coalitions = {str(k): int(v) for k, v in coal_series.value_counts().items()}

    return {
        "run_id": run_id,
        "steps": steps,
        "total_trades": total_trades,
        "total_volume": total_volume,
        "total_tax_collected": round(total_tax, 4),
        "price": _price_statistics(trades_df, market_df),
        "wealth": _wealth_statistics(agents_df),
        "network": _network_statistics(G),
        "coalitions": coalitions,
        "interventions": interventions_df.to_dict(orient="records") if not interventions_df.empty else [],
    }


def generate_report(run_id="latest", log_dir="data/logs", output_dir="data/reports"):
    """Generate JSON and Markdown statistical research reports for a simulation run."""
    summary = summarize_run(run_id=run_id, log_dir=log_dir)
    os.makedirs(output_dir, exist_ok=True)

    json_path = os.path.join(output_dir, f"report_{run_id}.json")
    md_path = os.path.join(output_dir, f"report_{run_id}.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    p = summary["price"]
    w = summary["wealth"]
    n = summary["network"]

    lines = [
        f"# AXIOM Statistical Research Report (`{run_id}`)",
        "",
        "## Simulation Overview",
        f"- **Steps Simulated:** {summary['steps']}",
        f"- **Total Executed Trades:** {summary['total_trades']}",
        f"- **Total Asset Volume:** {summary['total_volume']}",
        f"- **Total Tax Collected:** {summary['total_tax_collected']:.2f}",
        "",
        "## Price Discovery & Microstructure",
        f"- **Initial -> Final Price:** {p['initial_price']:.2f} -> {p['final_price']:.2f}",
        f"- **Mean / Std Price:** {p['mean_price']:.2f} / {p['std_price']:.2f}",
        f"- **Range (Min - Max):** {p['min_price']:.2f} - {p['max_price']:.2f}",
        f"- **Return Volatility:** {p['return_volatility']:.6f}",
        f"- **Lag-1 Return Autocorrelation:** {p['lag1_autocorr']:.4f}",
        "",
        "## Wealth & Inequality Dynamics",
        f"- **Initial Gini:** {w['initial_gini']:.4f}",
        f"- **Final Gini:** {w['final_gini']:.4f}",
        f"- **Mean Gini:** {w['mean_gini']:.4f}",
        f"- **Top 10% Wealth Share:** {w['top10_share']:.2%}",
        "",
        "### Agent Type Breakdown (Final Step)",
        "| Agent Type | Count | Mean Wealth | Std Wealth | Mean Inventory |",
        "|---|---:|---:|---:|---:|",
    ]
    for atype, stats in w["by_type"].items():
        lines.append(
            f"| {atype} | {stats['count']} | {stats['mean_wealth']:.2f} | "
            f"{stats['std_wealth']:.2f} | {stats['mean_inventory']:.2f} |"
        )

    lines.extend([
        "",
        "## Trade Network Topology",
        f"- **Nodes / Edges:** {n['nodes']} / {n['edges']}",
        f"- **Graph Density:** {n['density']:.4f}",
        f"- **Average Clustering:** {n['avg_clustering']:.4f}",
        f"- **Connected Components:** {n['connected_components']}",
    ])

    if summary["interventions"]:
        lines.extend(["", "## God Mode Interventions"])
        for iv in summary["interventions"]:
            lines.append(f"- Step {iv['step']}: `{iv['policy_type']}` ({iv['params']})")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return {"summary": summary, "json_path": json_path, "md_path": md_path}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate AXIOM statistical research report.")
    parser.add_argument("--run-id", default="latest", help="Simulation run ID.")
    args = parser.parse_args()
    out = generate_report(run_id=args.run_id)
    print(f"Report generated: {out['md_path']} and {out['json_path']}")
