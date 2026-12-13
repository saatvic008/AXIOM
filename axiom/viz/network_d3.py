import argparse
import json
import os
import pandas as pd
from axiom.analysis.report import build_trade_network


def export_network_json(run_id="latest", log_dir="data/logs", max_trades=250):
    """Export the trade network as D3-compatible {nodes, links} JSON."""
    trades_path = os.path.join(log_dir, f"trades_{run_id}.csv")
    agents_path = os.path.join(log_dir, f"agents_{run_id}.csv")

    trades_df = pd.read_csv(trades_path) if os.path.exists(trades_path) else pd.DataFrame()
    agents_df = pd.read_csv(agents_path) if os.path.exists(agents_path) else pd.DataFrame()

    if not trades_df.empty and max_trades:
        trades_df = trades_df.tail(max_trades)

    G = build_trade_network(trades_df, agents_df)
    nodes = [
        {
            "id": node,
            "type": G.nodes[node].get("type", "Unknown"),
            "wealth": round(float(G.nodes[node].get("wealth", 100.0)), 2),
            "coalition_id": G.nodes[node].get("coalition_id"),
            "degree": int(G.degree(node)),
        }
        for node in G.nodes()
    ]
    links = [
        {
            "source": u,
            "target": v,
            "weight": round(float(data.get("weight", 1.0)), 2),
            "trades": int(data.get("trades", 1)),
        }
        for u, v, data in G.edges(data=True)
    ]
    return {"nodes": nodes, "links": links}


def render_d3_network_html(network_data, title="AXIOM — D3.js Trade & Coalition Network"):
    """Render an interactive D3.js v7 force-directed graph HTML string."""
    data_json = json.dumps(network_data)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>{title}</title>
  <script src="https://d3js.org/d3.v7.min.js"></script>
  <style>
    body {{ margin: 0; background: #0f111a; color: #e5e7eb; font-family: system-ui, -apple-system, sans-serif; overflow: hidden; }}
    #hud {{ position: fixed; top: 14px; left: 16px; background: rgba(17, 24, 39, 0.85); border: 1px solid #374151; border-radius: 8px; padding: 10px 14px; font-size: 13px; z-index: 10; }}
    #hud h2 {{ margin: 0 0 6px 0; font-size: 15px; color: #a78bfa; }}
    .legend-item {{ display: inline-flex; align-items: center; margin-right: 10px; }}
    .dot {{ width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; display: inline-block; }}
    #tooltip {{ position: fixed; pointer-events: none; background: rgba(17, 24, 39, 0.95); border: 1px solid #6366f1; border-radius: 6px; padding: 8px 10px; font-size: 12px; display: none; z-index: 20; }}
    svg {{ width: 100vw; height: 100vh; display: block; }}
  </style>
</head>
<body>
  <div id="hud">
    <h2>{title}</h2>
    <div>
      <span class="legend-item"><span class="dot" style="background:#38bdf8"></span>TrendFollower</span>
      <span class="legend-item"><span class="dot" style="background:#f472b6"></span>Contrarian</span>
      <span class="legend-item"><span class="dot" style="background:#fbbf24"></span>NoiseTrader</span>
      <span class="legend-item"><span class="dot" style="background:#34d399"></span>RLAgent</span>
    </div>
    <div style="margin-top:4px;color:#9ca3af;">Drag nodes or scroll to zoom. Hover for agent metrics.</div>
  </div>
  <div id="tooltip"></div>
  <svg></svg>
  <script>
    const graph = {data_json};
    const width = window.innerWidth, height = window.innerHeight;
    const colorMap = {{
      TrendFollower: "#38bdf8",
      Contrarian: "#f472b6",
      NoiseTrader: "#fbbf24",
      RLAgent: "#34d399",
      Unknown: "#9ca3af"
    }};

    const svg = d3.select("svg");
    const container = svg.append("g");
    svg.call(d3.zoom().scaleExtent([0.2, 5]).on("zoom", (e) => container.attr("transform", e.transform)));

    const simulation = d3.forceSimulation(graph.nodes)
      .force("link", d3.forceLink(graph.links).id(d => d.id).distance(80))
      .force("charge", d3.forceManyBody().strength(-180))
      .force("center", d3.forceCenter(width / 2, height / 2));

    const link = container.append("g")
      .attr("stroke", "#4b5563")
      .attr("stroke-opacity", 0.6)
      .selectAll("line")
      .data(graph.links)
      .join("line")
      .attr("stroke-width", d => Math.min(6, Math.max(1, Math.sqrt(d.weight))));

    const tooltip = d3.select("#tooltip");
    const node = container.append("g")
      .attr("stroke", "#111827")
      .attr("stroke-width", 1.5)
      .selectAll("circle")
      .data(graph.nodes)
      .join("circle")
      .attr("r", d => Math.min(18, Math.max(6, Math.sqrt(Math.max(1, d.wealth)) * 0.7)))
      .attr("fill", d => colorMap[d.type] || colorMap.Unknown)
      .call(d3.drag()
        .on("start", (event, d) => {{ if (!event.active) simulation.alphaTarget(0.3).restart(); d.fx = d.x; d.fy = d.y; }})
        .on("drag", (event, d) => {{ d.fx = event.x; d.fy = event.y; }})
        .on("end", (event, d) => {{ if (!event.active) simulation.alphaTarget(0); d.fx = null; d.fy = null; }}))
      .on("mouseover", (event, d) => {{
        tooltip.style("display", "block")
          .html(`<strong>${{d.id}}</strong><br/>Type: ${{d.type}}<br/>Wealth: $${{d.wealth}}<br/>Degree: ${{d.degree}}<br/>Coalition: ${{d.coalition_id || "None"}}`);
      }})
      .on("mousemove", (event) => {{
        tooltip.style("left", (event.pageX + 12) + "px").style("top", (event.pageY - 12) + "px");
      }})
      .on("mouseout", () => tooltip.style("display", "none"));

    simulation.on("tick", () => {{
      link
        .attr("x1", d => d.source.x).attr("y1", d => d.source.y)
        .attr("x2", d => d.target.x).attr("y2", d => d.target.y);
      node.attr("cx", d => d.x).attr("cy", d => d.y);
    }});
  </script>
</body>
</html>
"""


def generate_d3_network_html(run_id="latest", log_dir="data/logs", output_path="data/reports/network_latest.html"):
    """Build and write a standalone D3.js HTML visualization file."""
    data = export_network_json(run_id=run_id, log_dir=log_dir)
    html = render_d3_network_html(data)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate interactive D3.js trade network HTML.")
    parser.add_argument("--run-id", default="latest")
    parser.add_argument("--output", default="data/reports/network_latest.html")
    args = parser.parse_args()
    path = generate_d3_network_html(run_id=args.run_id, output_path=args.output)
    print(f"D3 network saved to {path}")
