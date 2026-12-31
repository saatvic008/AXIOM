// Small SVG charts. No dependencies, no inline styles (the page has a strict CSP).

const NS = "http://www.w3.org/2000/svg";

export const LABELS = {
  random: "Random",
  trend: "Trend followers",
  contrarian: "Contrarians",
  market_maker: "Market makers",
  ppo: "PPO traders",
  ppo_coalition: "PPO, coalition reward",
  hold: "Hold, never trades",
};
export const ORDER = ["ppo", "market_maker", "contrarian", "trend", "random"];

export const money = (value, digits = 0) =>
  value.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
export const percent = (value, digits = 1) =>
{
  const digitsOnly = Math.abs(value * 100).toFixed(digits);
  const sign = Number(digitsOnly) === 0 ? "" : value > 0 ? "+" : "−";
  return `${sign}${digitsOnly}%`;
};

function el(name, attributes = {}, text) {
  const node = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

function niceTicks(low, high, count = 4) {
  const raw = (high - low) / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw);
  const ticks = [];
  for (let t = Math.ceil(low / step) * step; t <= high + step * 1e-6; t += step) ticks.push(t);
  return ticks;
}

function tooltip(host) {
  let node = host.querySelector(".tip");
  if (!node) {
    node = document.createElement("div");
    node.className = "tip";
    node.hidden = true;
    host.append(node);
  }
  return {
    show(text, x, y) {
      node.textContent = text;
      node.hidden = false;
      const left = x + 14 + node.offsetWidth > host.clientWidth ? x - 14 - node.offsetWidth : x + 14;
      node.style.left = `${Math.max(0, left)}px`;
      node.style.top = `${Math.max(0, y)}px`;
    },
    hide() {
      node.hidden = true;
    },
  };
}

function replaceSvg(host, svg) {
  host.querySelectorAll(":scope > svg, :scope > .empty").forEach((node) => node.remove());
  host.prepend(svg);
}

export function showEmpty(host, message) {
  const node = document.createElement("p");
  node.className = "empty";
  node.textContent = message;
  replaceSvg(host, node);
}

/** Lines or bars over simulation steps, with a crosshair readout. */
export function timeChart(host, { steps, series, markers = [], format, bars = false, zero = false, describe }) {
  if (steps.length < 2) {
    showEmpty(host, "Nothing to show yet. Start the market.");
    return;
  }
  const width = host.clientWidth;
  const height = host.clientHeight;
  const pad = { left: 46, right: 10, top: markers.length ? 22 : 8, bottom: 22 };
  const values = series.flatMap((s) => s.values).filter(Number.isFinite);
  let low = zero ? 0 : Math.min(...values);
  let high = Math.max(...values);
  const margin = (high - low) * 0.08 || Math.max(Math.abs(high) * 0.02, 0.01);
  if (!zero) low -= margin;
  high += margin;
  const first = steps[0];
  const last = steps[steps.length - 1];
  const x = (s) => pad.left + ((s - first) / (last - first)) * (width - pad.left - pad.right);
  const y = (v) => pad.top + (1 - (v - low) / (high - low)) * (height - pad.top - pad.bottom);

  const svg = el("svg", { width, height, role: "img", "aria-label": describe });
  for (const tick of niceTicks(low, high, height < 120 ? 2 : 4)) {
    svg.append(
      el("line", { class: "grid", x1: pad.left, x2: width - pad.right, y1: y(tick), y2: y(tick) }),
      el("text", { x: pad.left - 6, y: y(tick) + 4, "text-anchor": "end" }, format(tick)),
    );
  }
  for (const tick of niceTicks(first, last, 5).filter(Number.isInteger)) {
    svg.append(el("text", { x: x(tick), y: height - 5, "text-anchor": "middle" }, tick));
  }
  let labelEnd = -Infinity;
  for (const marker of markers) {
    if (marker.step < first) continue;
    const at = x(marker.step);
    svg.append(el("line", { class: "marker", x1: at, x2: at, y1: pad.top - 4, y2: height - pad.bottom }));
    const end = at > width - 90;
    if (at > labelEnd) {
      svg.append(el("text", { x: at, y: 12, "text-anchor": end ? "end" : "start" }, marker.label));
      labelEnd = at + marker.label.length * 6.5;
    }
  }
  for (const { key, values: line } of series) {
    if (bars) {
      const thickness = Math.max(1, (width - pad.left - pad.right) / steps.length - 1);
      const path = steps
        .map((s, i) => `M${x(s)} ${y(0)}V${y(line[i])}`)
        .join("");
      const node = el("path", { d: path, "stroke-width": Math.min(thickness, 10), class: `s-price` });
      node.setAttribute("opacity", "0.7");
      svg.append(node);
    } else {
      let drawing = false;
      let path = "";
      steps.forEach((s, i) => {
        if (!Number.isFinite(line[i])) {
          drawing = false;
          return;
        }
        path += `${drawing ? "L" : "M"}${x(s).toFixed(1)} ${y(line[i]).toFixed(1)}`;
        drawing = true;
      });
      svg.append(el("path", { d: path, class: `line s-${key}` }));
    }
  }
  const cursor = el("line", { class: "cursor", y1: pad.top, y2: height - pad.bottom, visibility: "hidden" });
  svg.append(cursor);
  const tip = tooltip(host);
  svg.addEventListener("pointermove", (event) => {
    const position = event.clientX - svg.getBoundingClientRect().left;
    const ratio = (position - pad.left) / (width - pad.left - pad.right);
    const index = Math.max(0, Math.min(steps.length - 1, Math.round(ratio * (steps.length - 1))));
    cursor.setAttribute("x1", x(steps[index]));
    cursor.setAttribute("x2", x(steps[index]));
    cursor.setAttribute("visibility", "visible");
    const rows = series.map((s) => `${s.label}  ${format(s.values[index])}`);
    tip.show([`Step ${steps[index]}`, ...rows].join("\n"), x(steps[index]), pad.top);
  });
  svg.addEventListener("pointerleave", () => {
    cursor.setAttribute("visibility", "hidden");
    tip.hide();
  });
  replaceSvg(host, svg);
  if (series.length > 1) legend(host, series);
}

function legend(host, series, dots = false) {
  let node = host.nextElementSibling;
  if (!node?.classList.contains("legend")) {
    node = document.createElement("div");
    node.className = "legend";
    host.after(node);
  }
  const signature = series.map((s) => s.key).join();
  if (node.dataset.keys === signature) return;
  node.dataset.keys = signature;
  node.replaceChildren(
    ...series.map(({ key, label }) => {
      const item = document.createElement("span");
      const swatch = el("svg", { viewBox: "0 0 18 10", "aria-hidden": "true" });
      swatch.append(
        dots
          ? el("circle", { cx: 9, cy: 5, r: 5, class: `f-${key}` })
          : el("path", { d: "M1 5H17", class: `line s-${key}` }),
      );
      item.append(swatch, label);
      return item;
    }),
  );
}

/** One row per strategy, one dot per agent, spread vertically where dots overlap. */
export function distribution(host, agents, reference) {
  const groups = ORDER.map((key) => [key, agents.filter((a) => a.strategy === key)]).filter(
    ([, members]) => members.length,
  );
  const width = host.clientWidth;
  const labelWidth = width < 520 ? 0 : 130;
  const rowHeight = width < 520 ? 66 : 52;
  const pad = { left: labelWidth + 10, right: 16, top: 8, bottom: 26 };
  const height = pad.top + rowHeight * groups.length + pad.bottom;
  const values = agents.map((a) => a.net_worth);
  let low = Math.min(...values, reference);
  let high = Math.max(...values, reference);
  const margin = (high - low) * 0.05 || Math.max(high * 0.05, 1);
  low = Math.max(0, low - margin);
  high += margin;
  const x = (v) => pad.left + ((v - low) / (high - low)) * (width - pad.left - pad.right);
  const bottom = height - pad.bottom;
  const svg = el("svg", { width, height, role: "img", "aria-label": `Net worth of ${agents.length} agents by strategy` });
  for (const tick of niceTicks(low, high, width < 520 ? 3 : 6)) {
    svg.append(
      el("line", { class: "grid", x1: x(tick), x2: x(tick), y1: pad.top, y2: bottom }),
      el("text", { x: x(tick), y: height - 8, "text-anchor": "middle" }, money(tick)),
    );
  }
  svg.append(el("line", { class: "marker", x1: x(reference), x2: x(reference), y1: pad.top, y2: bottom }));
  const tip = tooltip(host);
  groups.forEach(([key, members], row) => {
    const middle = pad.top + rowHeight * (row + (labelWidth ? 0.5 : 0.65));
    svg.append(
      el("text", { class: "name", x: labelWidth ? 0 : pad.left, y: labelWidth ? middle + 4 : middle - 24 }, LABELS[key]),
    );
    const placed = [];
    for (const agent of [...members].sort((a, b) => a.net_worth - b.net_worth)) {
      const cx = x(agent.net_worth);
      const near = placed.filter((p) => cx - p.cx < 10).map((p) => p.lane);
      const lane = [0, 1, -1, 2, -2].find((l) => !near.includes(l)) ?? 0;
      placed.push({ cx, lane });
      const dot = el("circle", { cx, cy: middle + lane * 8, r: 5, class: `dot f-${key}` });
      dot.addEventListener("pointerenter", () =>
        tip.show(`${agent.agent_id}\nNet worth  ${money(agent.net_worth)}\nTrading return  ${percent(agent.trading_return)}`, cx, middle - 10),
      );
      dot.addEventListener("pointerleave", () => tip.hide());
      svg.append(dot);
    }
  });
  replaceSvg(host, svg);
}

function groupLabel(text, angle, center, radius, fontSize) {
  const x = center + (radius + 26) * Math.cos(angle);
  const y = center + (radius + 26) * Math.sin(angle);
  const side = Math.cos(angle);
  const vertical = Math.abs(side) < 0.35;
  const label = el("text", {
    class: "name",
    x,
    y: y + (Math.sin(angle) > 0.7 ? 12 : 4),
    "text-anchor": vertical ? "middle" : side > 0 ? "start" : "end",
  });
  label.style.fontSize = `${fontSize}px`;
  // Two-word labels wrap at the sides.
  (vertical ? [text] : text.split(" ")).forEach((word, i) =>
    label.append(el("tspan", { x, dy: i ? fontSize * 1.15 : 0 }, word)),
  );
  return label;
}

/** Agents on a circle, grouped by strategy. Trades are chords. */
export function ring(host, agents, edges, fresh) {
  const size = 600;
  const center = size / 2;
  // Text is sized for the screen, so it needs more room when the drawing is small.
  // Below 480 pixels the labels move to a legend.
  const scale = Math.min(host.clientWidth, 620) / (size - 20);
  const fontSize = 13 / scale;
  const labelled = host.clientWidth >= 480;
  const radius = labelled ? center - 40 - 7 * fontSize : 225;
  const groups = ORDER.map((key) => [key, agents.filter((a) => a.strategy === key)]).filter(
    ([, members]) => members.length,
  );
  const gap = groups.length > 1 ? 0.14 : 0;
  const slot = (2 * Math.PI - gap * groups.length) / agents.length;
  const total = edges.reduce((sum, e) => sum + e.units, 0);
  const svg = el("svg", {
    viewBox: `10 60 ${size - 20} ${size - 120}`,
    role: "img",
    "aria-label": `Trade network: ${agents.length} agents, ${total} units traded between ${edges.length} pairs`,
  });
  const places = new Map();
  const dots = [];
  const tip = tooltip(host);
  const largest = Math.max(...agents.map((a) => a.net_worth), 1);
  let angle = -Math.PI / 2;
  for (const [key, members] of groups) {
    const start = angle;
    for (const agent of members) {
      const at = angle + slot / 2;
      const px = center + radius * Math.cos(at);
      const py = center + radius * Math.sin(at);
      places.set(agent.agent_id, [px, py]);
      const limit = Math.min(15, (slot * radius) / 2.1);
      const r = Math.max(2.5, limit * Math.sqrt(agent.net_worth / largest));
      const dot = el("circle", { cx: px, cy: py, r, class: `dot f-${key}` });
      dot.addEventListener("pointerenter", () => {
        tip.show(
          `${agent.agent_id}\nCash  ${money(agent.cash)}\nUnits  ${agent.inventory}\nNet worth  ${money(agent.net_worth)}`,
          (px - 10) * scale,
          (py - 60) * scale - 20,
        );
      });
      dot.addEventListener("pointerleave", () => tip.hide());
      dots.push(dot);
      angle += slot;
    }
    if (labelled) dots.push(groupLabel(LABELS[key], (start + angle) / 2, center, radius, fontSize));
    angle += gap;
  }
  const heaviest = Math.max(...edges.map((e) => e.units), 1);
  const chord = (e) => {
    const [a, b] = [places.get(e.buyer), places.get(e.seller)];
    return a && b ? `M${a[0].toFixed(1)} ${a[1].toFixed(1)}Q${center} ${center} ${b[0].toFixed(1)} ${b[1].toFixed(1)}` : "";
  };
  // Faint history in three weight classes, then the latest trades on top.
  [0.06, 0.16, 0.34].forEach((opacity, level) => {
    const d = edges
      .filter((e) => Math.min(2, Math.floor((3 * e.units) / heaviest)) === level)
      .map(chord)
      .join("");
    svg.append(el("path", { d, class: "past", opacity }));
  });
  svg.append(el("path", { d: fresh.map(chord).join(""), class: "fresh" }), ...dots);
  replaceSvg(host, svg);
  legend(host, labelled ? [] : groups.map(([key]) => ({ key, label: LABELS[key] })), true);
}

/** Mean and 95% interval per strategy on one shared scale. */
export function intervals(host, rows, domain, describe) {
  const width = host.clientWidth;
  const labelWidth = 150;
  const rowHeight = 26;
  const pad = { left: labelWidth, right: 58, top: 4, bottom: 24 };
  const height = pad.top + rows.length * rowHeight + pad.bottom;
  const [low, high] = domain;
  const x = (v) => pad.left + ((v - low) / (high - low)) * (width - pad.left - pad.right);
  const svg = el("svg", { width, height, role: "img", "aria-label": describe });
  for (const tick of niceTicks(low, high, width < 480 ? 2 : 4)) {
    const zero = Math.abs(tick) < 1e-9;
    svg.append(
      el("line", { class: zero ? "axis" : "grid", x1: x(tick), x2: x(tick), y1: pad.top, y2: height - pad.bottom }),
      el("text", { x: x(tick), y: height - 7, "text-anchor": "middle" }, percent(tick, 0)),
    );
  }
  const tip = tooltip(host);
  rows.forEach(({ key, mean, ci_low, ci_high }, i) => {
    const cy = pad.top + rowHeight * (i + 0.5);
    svg.append(
      el("text", { class: "name", x: 0, y: cy + 4 }, LABELS[key]),
      el("line", { class: `line s-${key}`, x1: x(ci_low), x2: x(ci_high), y1: cy, y2: cy }),
      el("circle", { cx: x(mean), cy, r: 5, class: `f-${key} s-${key}`, "stroke-width": 2 }),
      el("text", { x: width - pad.right + 8, y: cy + 4 }, percent(mean)),
    );
    const hit = el("rect", { x: 0, y: cy - rowHeight / 2, width, height: rowHeight, fill: "transparent" });
    hit.addEventListener("pointermove", () =>
      tip.show(`${LABELS[key]}\nMean  ${percent(mean)}\n95% interval  ${percent(ci_low)} to ${percent(ci_high)}`, x(mean), cy - 10),
    );
    hit.addEventListener("pointerleave", () => tip.hide());
    svg.append(hit);
  });
  replaceSvg(host, svg);
}
