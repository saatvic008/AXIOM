import { LABELS, ORDER, distribution, intervals, money, percent, ring, showEmpty, timeChart } from "/static/charts.js";

const $ = (id) => document.getElementById(id);
const TICK_MS = 450;
const INTERVENTION_NAMES = {
  tax: "Tax",
  stimulus: "Stimulus",
  supply_shock: "Supply",
  price_shock: "Value",
  clearing_mode: "Clearing",
};

const state = { run: null, points: [], snapshot: null, fresh: [], playing: false, busy: false, evaluation: null };

// API -----------------------------------------------------------------------

class ApiFailure extends Error {
  constructor(status, code, message) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

async function api(method, path, body) {
  let response;
  try {
    response = await fetch(path, {
      method,
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
      signal: AbortSignal.timeout(60_000),
    });
  } catch {
    throw new ApiFailure(0, "network", "The server did not answer. Check your connection and try again.");
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const error = data?.error ?? {};
    const detail = error.fields?.map((f) => f.message).join(". ");
    throw new ApiFailure(response.status, error.code, detail || error.message || "The request failed.");
  }
  return data;
}

function notify(message, action, onAction) {
  $("notice").hidden = false;
  $("notice-text").textContent = message;
  $("notice-action").hidden = !action;
  $("notice-action").textContent = action ?? "";
  $("notice-action").onclick = () => {
    clearNotice();
    onAction?.();
  };
}
function clearNotice() {
  $("notice").hidden = true;
}

function fail(error) {
  setPlaying(false);
  if (error.code === "run_not_found") {
    notify("This market has closed because it was idle or the server restarted.", "Open a new market", () => openMarket());
  } else {
    notify(error.message, state.run ? null : "Try again", () => openMarket());
  }
  render();
}

// Only one request that changes the run is in flight at a time.
async function exclusive(task) {
  while (state.busy) await new Promise((resolve) => setTimeout(resolve, 30));
  state.busy = true;
  try {
    return await task();
  } finally {
    state.busy = false;
  }
}

// Run -----------------------------------------------------------------------

function setupConfig() {
  const form = $("setup");
  const data = Object.fromEntries(new FormData(form));
  const config = { clearing_mode: data.clearing_mode };
  for (const key of ["num_random", "num_trend", "num_contrarian", "num_market_maker", "initial_cash", "initial_inventory", "seed"]) {
    config[key] = Number(data[key]);
  }
  config.num_ppo = Number(data.num_ppo ?? 0); // a disabled field is left out of FormData
  config.fundamental_volatility = Number(data.fundamental_volatility) / 100;
  return config;
}

async function openMarket({ play = true } = {}) {
  clearNotice();
  $("status").textContent = "Opening the market";
  try {
    await exclusive(async () => {
      const config = setupConfig();
      const previous = state.run?.run_id;
      state.run = await api("POST", "/api/runs", config);
      if (previous) api("DELETE", `/api/runs/${previous}`).catch(() => {});
      state.points = [];
      state.fresh = [];
      state.snapshot = await api("GET", `/api/runs/${state.run.run_id}/snapshot`);
    });
    setPlaying(play);
    render();
  } catch (error) {
    fail(error);
  }
}

async function advance(steps) {
  await exclusive(async () => {
    const before = new Map((state.snapshot?.network ?? []).map((e) => [`${e.buyer} ${e.seller}`, e.units]));
    const result = await api("POST", `/api/runs/${state.run.run_id}/step`, { steps, include_snapshot: true });
    state.run = result.run;
    state.points.push(...result.points);
    state.snapshot = result.snapshot;
    state.fresh = result.snapshot.network.filter((e) => e.units !== (before.get(`${e.buyer} ${e.seller}`) ?? 0));
  });
  if (state.run.status === "finished") setPlaying(false);
  render();
}

let timer;
function setPlaying(playing) {
  state.playing = playing;
  clearTimeout(timer);
  if (playing) timer = setTimeout(tick, 50);
}

async function tick() {
  if (!state.playing) return;
  if (!document.hidden) {
    try {
      await advance(Number($("speed").value));
    } catch (error) {
      fail(error);
      return;
    }
  }
  if (state.playing) timer = setTimeout(tick, TICK_MS);
}

async function togglePlay() {
  clearNotice();
  try {
    const resume = !state.playing;
    if (!resume) setPlaying(false);
    // The server enforces the pause too, so other clients of this run cannot step it.
    if (!resume || state.run.status === "paused") {
      await exclusive(async () => {
        state.run = await api("POST", `/api/runs/${state.run.run_id}/${resume ? "resume" : "pause"}`);
      });
    }
    if (resume) setPlaying(true);
    render();
  } catch (error) {
    fail(error);
  }
}

async function stepOnce() {
  clearNotice();
  try {
    if (state.run.status === "paused") {
      await exclusive(async () => {
        state.run = await api("POST", `/api/runs/${state.run.run_id}/resume`);
      });
    }
    await advance(1);
  } catch (error) {
    fail(error);
  }
}

async function resetRun() {
  clearNotice();
  setPlaying(false);
  try {
    await exclusive(async () => {
      state.run = await api("POST", `/api/runs/${state.run.run_id}/reset`);
      state.points = [];
      state.fresh = [];
      state.snapshot = await api("GET", `/api/runs/${state.run.run_id}/snapshot`);
    });
    render();
  } catch (error) {
    fail(error);
  }
}

async function intervene(event) {
  event.preventDefault();
  const form = event.target;
  const kind = form.dataset.kind;
  const data = Object.fromEntries(new FormData(form));
  const body = { kind };
  if (kind === "tax") Object.assign(body, { rate: Number(data.rate) / 100, redistribute: "redistribute" in data });
  if (kind === "stimulus") Object.assign(body, { amount: Number(data.amount), target: data.target });
  if (kind === "supply_shock" || kind === "price_shock") body.multiplier = Number(data.multiplier) / 100;
  if (kind === "clearing_mode") body.mode = data.mode;
  clearNotice();
  try {
    await exclusive(async () => {
      const result = await api("POST", `/api/runs/${state.run.run_id}/interventions`, body);
      state.run = result.run;
      state.snapshot = await api("GET", `/api/runs/${state.run.run_id}/snapshot`);
      state.fresh = [];
    });
    render();
  } catch (error) {
    fail(error);
  }
}

// Rendering -----------------------------------------------------------------

function describeIntervention({ step, kind, params, effect }) {
  const text = {
    tax: () => `Tax set to ${money(effect.rate * 100, 1)}%${effect.redistribute ? ", shared equally" : ", kept by the treasury"}`,
    stimulus: () => `${money(effect.minted)} of new money paid to ${effect.recipients} agents`,
    supply_shock: () =>
      `${money(Math.abs(effect.units_changed))} units ${effect.units_changed < 0 ? "destroyed" : "issued"}, ${effect.asks_cancelled} sell orders cancelled`,
    price_shock: () => `Hidden value moved from ${money(effect.fundamental_before, 2)} to ${money(effect.fundamental_after, 2)}`,
    clearing_mode: () => `Clearing switched to ${params.mode === "call_auction" ? "call auction" : "continuous double auction"}`,
  }[kind]();
  return `Step ${step}: ${text}`;
}

function render() {
  const { run, points, snapshot } = state;
  const ready = Boolean(run);
  for (const id of ["play", "step", "reset"]) $(id).disabled = !ready;
  document.querySelectorAll(".acts button").forEach((b) => (b.disabled = !ready));
  if (!ready) {
    $("status").textContent = "No market is open";
    for (const id of ["price", "volume", "worth", "gini", "distribution", "network"]) showEmpty($(id), "No market is open.");
    return;
  }
  const finished = run.status === "finished";
  $("play").textContent = state.playing ? "Pause" : run.step ? "Resume" : "Start";
  $("play").disabled = $("step").disabled = finished;
  $("status").textContent = finished
    ? `Finished after ${run.step} steps. Reset to run again.`
    : `${state.playing ? "Running" : "Paused"}, step ${run.step} of ${run.max_steps}`;
  $("r-price").textContent = money(run.price, 2);
  $("r-volume").textContent = money(run.total_volume);
  $("r-gini").textContent = run.gini.toFixed(3);
  $("r-tax").textContent = money(run.tax_collected);

  const steps = points.map((p) => p.step);
  const markers = snapshot.interventions.map((i) => ({ step: i.step, label: INTERVENTION_NAMES[i.kind] }));
  timeChart($("price"), {
    steps,
    markers,
    format: (v) => money(v, v < 1000 ? 1 : 0),
    series: [
      { key: "value", label: "Hidden fundamental value", values: points.map((p) => p.fundamental) },
      { key: "price", label: "Market price", values: points.map((p) => p.price) },
    ],
    describe: `Market price, now ${money(run.price, 2)}`,
  });
  timeChart($("volume"), {
    steps,
    bars: true,
    zero: true,
    format: (v) => money(v),
    series: [{ key: "volume", label: "Units", values: points.map((p) => p.volume) }],
    describe: `Units traded per step, ${run.total_volume} in total`,
  });
  const present = ORDER.filter((k) => points[0] && k in points[0].net_worth_by_strategy);
  timeChart($("worth"), {
    steps,
    markers,
    format: (v) => money(v),
    series: present.map((key) => ({ key, label: LABELS[key], values: points.map((p) => p.net_worth_by_strategy[key]) })),
    describe: "Average portfolio value by strategy",
  });
  timeChart($("gini"), {
    steps,
    markers,
    zero: true,
    format: (v) => v.toFixed(3),
    series: [{ key: "gini", label: "Gini", values: points.map((p) => p.gini) }],
    describe: `Gini coefficient, now ${run.gini.toFixed(3)}`,
  });

  const agents = snapshot.agents;
  const starting = run.config.initial_cash + run.config.initial_inventory * 100;
  ring($("network"), agents, snapshot.network, state.fresh);
  distribution($("distribution"), agents, starting);
  renderAccounts(agents);
  $("log").replaceChildren(
    ...snapshot.interventions.toReversed().map((i) => {
      const item = document.createElement("li");
      item.textContent = describeIntervention(i);
      return item;
    }),
  );

  const cash = agents.reduce((sum, a) => sum + a.cash, 0);
  const initial = run.config.initial_cash * agents.length;
  const units = agents.reduce((sum, a) => sum + a.inventory, 0);
  $("audit").textContent =
    `The books balance: ${money(cash, 2)} held by agents plus ${money(run.treasury, 2)} in the treasury equals ` +
    `${money(initial, 2)} at the start plus ${money(run.money_minted, 2)} created. ` +
    `Agents hold ${money(units)} of ${money(run.units_outstanding)} units.`;
}

function renderAccounts(agents) {
  if (!$("accounts").closest("details").open) return;
  const rows = [...agents].sort((a, b) => b.net_worth - a.net_worth);
  $("accounts").tBodies[0].replaceChildren(
    ...rows.map((a) => {
      const row = document.createElement("tr");
      const cells = [
        a.agent_id, LABELS[a.strategy], money(a.cash, 2), a.inventory, money(a.net_worth, 2), percent(a.trading_return),
        money(a.realized_pnl, 2), money(a.unrealized_pnl, 2), money(a.transfers, 2), money(a.tax_paid, 2),
      ];
      row.append(...cells.map((text) => Object.assign(document.createElement("td"), { textContent: text })));
      return row;
    }),
  );
}

// Recorded evaluation -------------------------------------------------------

const SCENARIO_NAMES = { normal: "Normal market", tax: "1% tax", price_shock: "Price shock", supply_shock: "Supply shock", no_trend_followers: "No trend followers" };

function renderEvaluation() {
  const { evaluation } = state;
  if (!evaluation) return;
  const { design, scenarios } = evaluation;
  $("eval-intro").textContent =
    `Trading return over ${design.steps} steps, averaged over ${design.num_seeds} market seeds that were never used in training. ` +
    `Each strategy took the same ${design.evaluated_agents} seats in the same markets. PPO is the average of ${design.ppo_training_seeds} separately trained networks. ` +
    `Lines are 95% intervals. These results are recorded, not computed live.`;
  const all = Object.values(scenarios).flatMap((s) => Object.values(s.strategies).map((m) => m.trading_return));
  const domain = [Math.min(...all.map((r) => r.ci_low)) - 0.02, Math.max(...all.map((r) => r.ci_high)) + 0.02];
  const host = $("eval-charts");
  if (!host.children.length) {
    for (const [name, scenario] of Object.entries(scenarios)) {
      const block = document.createElement("div");
      const title = Object.assign(document.createElement("h3"), { textContent: SCENARIO_NAMES[name] ?? name });
      const note = Object.assign(document.createElement("p"), {
        className: "hint",
        textContent: `${scenario.description}${scenario.seen_in_training ? "" : " PPO never saw this in training."}`,
      });
      const chart = Object.assign(document.createElement("div"), { className: "chart dist" });
      block.append(title, note, chart);
      host.append(block);
    }
  }
  Object.entries(scenarios).forEach(([name, scenario], i) => {
    const rows = Object.entries(scenario.strategies).map(([key, m]) => ({ key, ...m.trading_return }));
    intervals(host.children[i].querySelector(".chart"), rows, domain, `Trading returns, ${SCENARIO_NAMES[name] ?? name}`);
  });

  const table = $("eval-table");
  if (!table.rows.length) {
    const head = table.createTHead().insertRow();
    for (const text of ["Scenario", "Strategy", "Return", "95% interval", "Max drawdown", "Volatility", "Tax paid", "Turnover", "Market Gini"]) {
      head.append(Object.assign(document.createElement("th"), { textContent: text, scope: "col" }));
    }
    const body = table.createTBody();
    for (const [name, scenario] of Object.entries(scenarios)) {
      for (const [key, m] of Object.entries(scenario.strategies)) {
        const r = m.trading_return;
        const cells = [
          SCENARIO_NAMES[name] ?? name, LABELS[key], percent(r.mean), `${percent(r.ci_low)} to ${percent(r.ci_high)}`,
          `${(m.max_drawdown.mean * 100).toFixed(1)}%`, `${(m.volatility.mean * 100).toFixed(2)}%`,
          `${(m.tax_paid.mean * 100).toFixed(1)}%`, `${m.turnover.mean.toFixed(1)}×`, m.market_gini.mean.toFixed(3),
        ];
        const row = body.insertRow();
        for (const text of cells) row.insertCell().textContent = text;
      }
    }
    $("eval-details").hidden = false;
  }
}

async function loadEvaluation() {
  try {
    state.evaluation = await api("GET", "/api/evaluation");
    renderEvaluation();
  } catch (error) {
    $("eval-intro").textContent =
      error.code === "no_evaluation" ? "No recorded results are installed on this server." : "The recorded results could not be loaded. Reload the page to try again.";
  }
}

async function loadPolicy() {
  const field = $("setup").elements.num_ppo;
  try {
    const policy = await api("GET", "/api/policy");
    if (policy.available) {
      $("ppo-note").textContent = "PPO traders run the trained network live.";
      return;
    }
    $("ppo-note").textContent = `PPO traders are unavailable. ${policy.detail}`;
  } catch {
    $("ppo-note").textContent = "PPO traders are unavailable because the server did not answer.";
  }
  field.value = 0;
  field.disabled = true;
}

// Start ---------------------------------------------------------------------

$("play").addEventListener("click", togglePlay);
$("step").addEventListener("click", stepOnce);
$("reset").addEventListener("click", resetRun);
document.querySelectorAll(".acts form").forEach((form) => form.addEventListener("submit", intervene));
$("setup").addEventListener("submit", (event) => {
  event.preventDefault();
  setPlaying(false);
  openMarket();
  $("main").scrollIntoView();
});
$("accounts").closest("details").addEventListener("toggle", () => state.snapshot && renderAccounts(state.snapshot.agents));

let resizing;
window.addEventListener("resize", () => {
  clearTimeout(resizing);
  resizing = setTimeout(() => {
    if (state.run) render();
    renderEvaluation();
  }, 150);
});

await loadPolicy();
loadEvaluation();
openMarket();
