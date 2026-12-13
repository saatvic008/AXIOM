import dash
from dash import dcc, html, Input, Output
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import networkx as nx

from axiom.utils.metrics import calculate_gini

app = dash.Dash(__name__)

DARK_LAYOUT = dict(
    template="plotly_dark",
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
)


def _empty_fig(title):
    fig = go.Figure()
    fig.update_layout(title=title, **DARK_LAYOUT)
    return fig


app.layout = html.Div(
    style={"backgroundColor": "#121212", "color": "white", "padding": "20px", "fontFamily": "system-ui, sans-serif"},
    children=[
        html.H1("AXIOM — Live Simulation Dashboard", style={"textAlign": "center", "color": "#7C4DFF"}),
        html.Div(
            id="kpi-banner",
            style={
                "textAlign": "center",
                "marginBottom": "16px",
                "padding": "10px",
                "backgroundColor": "#1E1E2E",
                "borderRadius": "8px",
                "color": "#C4B5FD",
            },
        ),
        html.Div(
            className="row",
            style={"display": "flex"},
            children=[
                html.Div(style={"width": "50%"}, children=[dcc.Graph(id="price-chart")]),
                html.Div(style={"width": "50%"}, children=[dcc.Graph(id="wealth-histogram")]),
            ],
        ),
        html.Div(
            className="row",
            style={"display": "flex", "marginTop": "20px"},
            children=[
                html.Div(style={"width": "50%"}, children=[dcc.Graph(id="gini-chart")]),
                html.Div(style={"width": "50%"}, children=[dcc.Graph(id="trade-network")]),
            ],
        ),
        dcc.Interval(id="interval-component", interval=2 * 1000, n_intervals=0),
    ],
)


@app.callback(
    [
        Output("kpi-banner", "children"),
        Output("price-chart", "figure"),
        Output("wealth-histogram", "figure"),
        Output("gini-chart", "figure"),
        Output("trade-network", "figure"),
    ],
    [Input("interval-component", "n_intervals")],
)
def update_metrics(_n):
    try:
        trades_df = pd.read_csv("data/logs/trades_latest.csv")
        agents_df = pd.read_csv("data/logs/agents_latest.csv")
    except Exception:
        empty = _empty_fig("Waiting for simulation logs...")
        return "Waiting for data/logs/trades_latest.csv...", empty, empty, empty, empty

    if agents_df.empty:
        empty = _empty_fig("No agent data yet")
        return "No agent data yet.", empty, empty, empty, empty

    # 1. Price Chart
    if trades_df.empty:
        price_fig = _empty_fig("Market Price Discovery (No trades yet)")
        latest_price = 100.0
    else:
        price_fig = px.line(trades_df, x="step", y="price", title="Market Price Discovery")
        price_fig.update_layout(**DARK_LAYOUT)
        latest_price = float(trades_df["price"].iloc[-1])

    # 2. Wealth Histogram
    latest_step = agents_df["step"].max()
    latest_agents = agents_df[agents_df["step"] == latest_step]
    wealth_fig = px.histogram(latest_agents, x="wealth", color="type", title="Wealth Distribution")
    wealth_fig.update_layout(**DARK_LAYOUT)

    # 3. Gini Chart
    gini_data = agents_df.groupby("step")["wealth"].apply(lambda s: calculate_gini(s.tolist())).reset_index()
    gini_fig = px.line(gini_data, x="step", y="wealth", title="Gini Coefficient (Inequality)")
    gini_fig.update_layout(**DARK_LAYOUT)
    latest_gini = float(gini_data["wealth"].iloc[-1]) if not gini_data.empty else 0.0

    # 4. Trade Network
    if trades_df.empty:
        network_fig = _empty_fig("Live Trade Network (No trades yet)")
    else:
        G = nx.Graph()
        for _, row in trades_df.tail(50).iterrows():
            buyer, seller = row["buyer_id"], row["seller_id"]
            if G.has_edge(buyer, seller):
                G[buyer][seller]["weight"] += 1
            else:
                G.add_edge(buyer, seller, weight=1)

        pos = nx.spring_layout(G, seed=42)
        edge_x, edge_y = [], []
        for u, v in G.edges():
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

        edge_trace = go.Scatter(
            x=edge_x, y=edge_y, line=dict(width=0.5, color="#888"), hoverinfo="none", mode="lines"
        )
        node_x = [pos[n][0] for n in G.nodes()]
        node_y = [pos[n][1] for n in G.nodes()]
        node_text = [f"{n} (deg={G.degree(n)})" for n in G.nodes()]
        node_trace = go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers",
            text=node_text,
            hoverinfo="text",
            marker=dict(showscale=True, colorscale="Viridis", size=10, color=[G.degree(n) for n in G.nodes()], line_width=2),
        )
        network_fig = go.Figure(
            data=[edge_trace, node_trace],
            layout=go.Layout(
                title="Live Trade Network",
                showlegend=False,
                hovermode="closest",
                margin=dict(b=20, l=5, r=5, t=40),
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                **DARK_LAYOUT,
            ),
        )

    kpi_text = (
        f"Step: {int(latest_step)}  |  Last Price: ${latest_price:.2f}  |  "
        f"Total Trades: {len(trades_df)}  |  Gini: {latest_gini:.4f}  |  "
        f"Agents: {len(latest_agents)}"
    )
    return kpi_text, price_fig, wealth_fig, gini_fig, network_fig


if __name__ == "__main__":
    app.run(debug=True, port=8050)
