const FORMAT_COLORS = { h5: "#3b82f6", netcdf: "#e8833a", zarr: "#22a06b" };
const cssToken = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const MODE_COLORS = { ST: cssToken("--st") || "#71717a", par: cssToken("--brand") || "#0f766e" };
const OP_COLORS = ["#3b82f6", "#e8833a", "#22a06b", "#d6457a", "#8b5cf6", "#0ea5b7", "#b08900", "#ef4444", "#64748b", "#84a51c", "#a16207", "#c026d3"];
const UNIT_MS = { ns: 1e-6, "µs": 1e-3, us: 1e-3, ms: 1, s: 1000 };
const MODES = ["ST", "par"];

const data = window.BENCHMARK_DATA || { entries: {} };
const entries = Object.values(data.entries || {}).flat().sort((a, b) => a.date - b.date);

const formats = [], ops = [];
const add = (list, v) => { if (!list.includes(v)) list.push(v); };

// "<format>/<tier> convert" | "<format>/<tier> <op> ST|par" | "<format>/<tier> source <op> ST|par"
// Older names without ST/par land in the parallel bucket.
const NAME = /^([^/\s]+)\/\S+ (?:(source) )?(\S+)(?: (ST|par))?$/;
const runs = entries.map((e) => {
  const run = { commit: e.commit, date: e.date, extra: "", convert: {}, tet: {}, source: {} };
  for (const b of e.benches) {
    const m = NAME.exec(b.name);
    if (!m || !(b.unit in UNIT_MS)) continue;
    const [, fmt, isSource, key, mode] = m;
    const ms = b.value * UNIT_MS[b.unit];
    add(formats, fmt);
    run.extra = run.extra || b.extra || "";
    if (key === "convert" && !isSource) { run.convert[fmt] = ms; continue; }
    add(ops, key);
    const bucket = isSource ? run.source : run.tet;
    const slot = ((bucket[key] ||= {})[mode || "par"] ||= {});
    slot[fmt] = ms;
  }
  return run;
});

const median = (xs) => {
  const s = xs.filter((x) => x != null).sort((a, b) => a - b);
  if (!s.length) return null;
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
};
const timeAt = (run, side, op, mode, fmt) => run[side][op]?.[mode]?.[fmt] ?? null;
const opTime = (run, op, mode) => median(formats.map((f) => timeAt(run, "tet", op, mode, f)));
const speedup = (run, op, mode, fmt) => {
  const t = timeAt(run, "tet", op, mode, fmt), s = timeAt(run, "source", op, mode, fmt);
  return t > 0 && s > 0 ? s / t : null;
};
const medianConvert = (run) => median(formats.map((f) => run.convert[f] ?? null));
const medianQuery = (run, mode) => median(ops.map((o) => opTime(run, o, mode)));
const medianSpeedup = (run, mode) => median(ops.map((o) => median(formats.map((f) => speedup(run, o, mode, f)))));
const num = (v) => v == null ? "–" : v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2);
const fmtMs = (v) => v == null ? "–" : `${num(v)} ms`;
const fmtS = (v) => v == null ? "–" : `${num(v / 1000)} s`;
const fmtX = (v) => v == null ? "–" : `${num(v)}×`;
const fmtSpeedup = (run, op, mode, f) => {
  const x = speedup(run, op, mode, f);
  return x == null ? "–" : `${fmtX(x)} (${fmtMs(timeAt(run, "source", op, mode, f))} → ${fmtMs(timeAt(run, "tet", op, mode, f))})`;
};
const color = (fmt) => FORMAT_COLORS[fmt] || "#8b5cf6";
const day = (d) => new Date(d).toLocaleDateString(undefined, { month: "short", day: "numeric" });
const changeInfo = (now, before, lowerBetter) => {
  if (now == null || !(before > 0)) return { text: "–", cls: "" };
  const pct = ((now - before) / before) * 100;
  const worse = lowerBetter ? pct >= 10 : pct <= -10;
  const better = lowerBetter ? pct <= -10 : pct >= 10;
  return { text: `${pct > 0 ? "+" : ""}${pct.toFixed(1)}%`, cls: worse ? "worse" : better ? "better" : "" };
};
const changeCell = (now, before) => {
  const { text, cls } = changeInfo(now, before, true);
  const td = el("td");
  if (text === "–") { td.textContent = "–"; return td; }
  td.append(el("span", text, `pill${cls ? ` ${cls}` : ""}`));
  return td;
};

function el(tag, text, cls) {
  const n = document.createElement(tag);
  if (text != null) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}

function spark(canvas, values, stroke) {
  new Chart(canvas, {
    type: "line",
    data: {
      labels: values.map((_, i) => i),
      datasets: [{ data: values, borderColor: stroke, backgroundColor: stroke, borderWidth: 1.5, pointRadius: 0, tension: 0.35, spanGaps: true }],
    },
    options: {
      plugins: { legend: { display: false }, tooltip: { enabled: false } },
      scales: { x: { display: false }, y: { display: false } },
      elements: { line: { borderJoinStyle: "round" } },
    },
  });
}

function renderKpis(last, prev) {
  const host = document.getElementById("kpis");
  const items = [
    { label: "Convert", value: fmtS(medianConvert(last)), series: runs.map(medianConvert), lowerBetter: true, now: medianConvert(last), before: prev && medianConvert(prev) },
    { label: "Query ST", value: fmtMs(medianQuery(last, "ST")), series: runs.map((r) => medianQuery(r, "ST")), lowerBetter: true, now: medianQuery(last, "ST"), before: prev && medianQuery(prev, "ST") },
    { label: "Query parallel", value: fmtMs(medianQuery(last, "par")), series: runs.map((r) => medianQuery(r, "par")), lowerBetter: true, now: medianQuery(last, "par"), before: prev && medianQuery(prev, "par") },
    { label: "Speedup ST", value: fmtX(medianSpeedup(last, "ST")), series: runs.map((r) => medianSpeedup(r, "ST")), lowerBetter: false, now: medianSpeedup(last, "ST"), before: prev && medianSpeedup(prev, "ST") },
    { label: "Speedup parallel", value: fmtX(medianSpeedup(last, "par")), series: runs.map((r) => medianSpeedup(r, "par")), lowerBetter: false, now: medianSpeedup(last, "par"), before: prev && medianSpeedup(prev, "par") },
  ];
  items.forEach((item, i) => {
    const card = el("div", null, "kpi");
    card.append(el("div", item.label, "label"), el("div", item.value, "value"));
    const meta = el("div", null, "meta");
    const { text, cls } = changeInfo(item.now, item.before, item.lowerBetter);
    meta.append(el("span", prev ? `${text} vs previous` : "First run", `delta${cls ? ` ${cls}` : ""}`));
    const canvas = document.createElement("canvas");
    canvas.className = "spark";
    canvas.setAttribute("aria-hidden", "true");
    meta.append(canvas);
    card.append(meta);
    host.append(card);
    spark(canvas, item.series, cls === "worse" ? cssToken("--worse") : cssToken("--brand"));
  });
}

function colorTag(label, tint, tag = "span") {
  const wrap = el(tag, null, "fmt");
  wrap.style.setProperty("--fmt", tint);
  wrap.append(el("span", null, "swatch"), document.createTextNode(label));
  return wrap;
}

function formatTag(fmt) {
  return colorTag(fmt, color(fmt));
}

function fillTags(id, tags) {
  document.getElementById(id).replaceChildren(...tags);
}

function formatCell(fmt) {
  const td = el("td");
  td.append(formatTag(fmt));
  return td;
}

function fillFormatTags(id) {
  fillTags(id, formats.map(formatTag));
}

function render() {
  const summary = document.getElementById("summary");
  if (!runs.length) { summary.textContent = "No benchmark runs recorded yet."; return; }
  if (!window.Chart) { summary.textContent = "Could not load the charting library."; return; }
  document.getElementById("content").hidden = false;

  const css = getComputedStyle(document.documentElement);
  Chart.defaults.color = css.getPropertyValue("--muted").trim();
  Chart.defaults.borderColor = css.getPropertyValue("--line").trim();
  Chart.defaults.maintainAspectRatio = false;
  Chart.defaults.animation = false;
  Chart.defaults.font.family = "Geist, ui-sans-serif, system-ui, sans-serif";
  Chart.defaults.font.size = 11;
  Chart.defaults.plugins.legend.display = false;
  Chart.defaults.plugins.tooltip.boxPadding = 6;

  const last = runs[runs.length - 1], prev = runs[runs.length - 2];
  const link = el("a", last.commit.id.slice(0, 7));
  if (/^https:\/\//.test(last.commit.url || "")) link.href = last.commit.url;
  summary.append(`${runs.length} run${runs.length > 1 ? "s" : ""}. Latest: ${new Date(last.date).toLocaleString()} at `, link, last.extra ? ` · ${last.extra}` : "");
  document.getElementById("single").hidden = runs.length > 1;
  renderKpis(last, prev);

  const chart = (id, cfg) => new Chart(document.getElementById(id), cfg);
  const tip = (f) => ({ callbacks: { label: (c) => `${c.dataset.label}: ${f(c.raw)}` } });
  const axis = { grid: { color: css.getPropertyValue("--line").trim() }, border: { display: false } };

  chart("convert-bars", {
    type: "bar",
    data: { labels: formats, datasets: [{ label: "Convert", data: formats.map((f) => last.convert[f] ?? null), backgroundColor: formats.map(color), borderRadius: 4, barThickness: 14 }] },
    options: { indexAxis: "y", plugins: { legend: { display: false }, tooltip: tip(fmtS) }, scales: { x: { beginAtZero: true, ticks: { callback: (v) => `${v / 1000} s` }, ...axis }, y: { grid: { display: false }, border: { display: false } } } },
  });
  const sorted = [...ops].sort((a, b) => (opTime(last, b, "par") ?? opTime(last, b, "ST") ?? 0) - (opTime(last, a, "par") ?? opTime(last, a, "ST") ?? 0));
  chart("query-bars", {
    type: "bar",
    data: {
      labels: sorted,
      datasets: MODES.map((mode) => ({
        label: mode === "ST" ? "tet ST" : "tet par",
        data: sorted.map((o) => opTime(last, o, mode)),
        backgroundColor: MODE_COLORS[mode],
        borderRadius: 3,
      })),
    },
    options: { indexAxis: "y", plugins: { legend: { display: false }, tooltip: tip(fmtMs) }, scales: { x: { beginAtZero: true, ticks: { callback: (v) => `${v} ms` }, ...axis }, y: { ticks: { autoSkip: false }, grid: { display: false }, border: { display: false } } } },
  });
  chart("speedup-bars", {
    type: "bar",
    data: {
      labels: ops,
      datasets: MODES.map((mode) => ({
        label: mode === "ST" ? "ST" : "Parallel",
        data: ops.map((o) => median(formats.map((f) => speedup(last, o, mode, f)))),
        backgroundColor: MODE_COLORS[mode],
        borderRadius: 3,
      })),
    },
    options: {
      indexAxis: "y",
      interaction: { mode: "index", axis: "y", intersect: false },
      plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => {
        const mode = MODES[c.datasetIndex], op = ops[c.dataIndex];
        return [
          `${c.dataset.label}: ${fmtX(c.raw)}`,
          ...formats.map((f) => `  ${f} ${fmtSpeedup(last, op, mode, f)}`),
        ];
      } } } },
      scales: { x: { beginAtZero: true, ticks: { callback: (v) => `${v}×` }, ...axis }, y: { ticks: { autoSkip: false }, grid: { display: false }, border: { display: false } } },
    },
  });

  const labels = runs.map((r) => [day(r.date), r.commit.id.slice(0, 7)]);
  const line = (label, values, c) => ({ label, data: values, borderColor: c, backgroundColor: c, borderWidth: 2, pointRadius: 2.5, spanGaps: true, tension: 0.2 });
  const history = (id, datasets, f, axisFmt, y = {}, detail, legend = true) => chart(id, {
    type: "line",
    data: { labels, datasets },
    options: {
      interaction: { mode: "index", intersect: false },
      plugins: { legend: { display: legend }, tooltip: { itemSort: (a, b) => b.raw - a.raw, callbacks: {
        title: (items) => { const r = runs[items[0].dataIndex]; return `${r.commit.id.slice(0, 7)} ${(r.commit.message || "").split("\n")[0]}`; },
        label: (c) => `${c.dataset.label}: ${detail ? detail(c) : f(c.raw)}`,
        footer: (items) => runs[items[0].dataIndex].extra,
      } } },
      scales: {
        x: { grid: { display: false }, border: { display: false } },
        y: { beginAtZero: true, ticks: { callback: axisFmt }, ...axis, ...y },
      },
    },
  });

  fillFormatTags("convert-bar-tags");
  fillFormatTags("convert-line-tags");
  fillFormatTags("speedup-line-tags");
  fillTags("query-bar-tags", [colorTag("tet ST", MODE_COLORS.ST), colorTag("tet par", MODE_COLORS.par)]);
  fillTags("speedup-bar-tags", [colorTag("ST", MODE_COLORS.ST), colorTag("Parallel", MODE_COLORS.par)]);
  history("convert-lines", formats.map((f) => line(f, runs.map((r) => r.convert[f] ?? null), color(f))), fmtS, (v) => `${v / 1000} s`, {}, undefined, false);

  const speedMode = document.getElementById("speedup-mode");
  const select = document.getElementById("speedup-op");
  select.append(new Option("Median of all ops", ""), ...ops.map((o) => new Option(o, o)));
  const speedupSeries = (f) => runs.map((r) => select.value ? speedup(r, select.value, speedMode.value, f) : median(ops.map((o) => speedup(r, o, speedMode.value, f))));
  const speedChart = history("speedup-lines", formats.map((f) => line(f, speedupSeries(f), color(f))), fmtX, (v) => `${v}×`, {}, (c) => select.value ? fmtSpeedup(runs[c.dataIndex], select.value, speedMode.value, c.dataset.label) : fmtX(c.raw), false);
  const refreshSpeed = () => {
    speedChart.data.datasets.forEach((d) => { d.data = speedupSeries(d.label); });
    speedChart.update();
  };
  select.addEventListener("change", refreshSpeed);
  speedMode.addEventListener("change", refreshSpeed);

  const queryMode = document.getElementById("query-mode");
  const querySeries = (o) => runs.map((r) => opTime(r, o, queryMode.value));
  const queryChart = history("query-lines", ops.map((o, i) => line(o, querySeries(o), OP_COLORS[i % OP_COLORS.length])), fmtMs, (v) => `${v} ms`, {
    type: "logarithmic", beginAtZero: false,
    ticks: { callback(v) { return this.type !== "logarithmic" || /^[125]0*$/.test(String(v)) ? `${v} ms` : ""; } },
  }, undefined, false);
  fillTags("query-line-tags", ops.map((o, i) => {
    const tag = colorTag(o, OP_COLORS[i % OP_COLORS.length], "button");
    tag.type = "button";
    tag.addEventListener("click", () => {
      queryChart.setDatasetVisibility(i, !queryChart.isDatasetVisible(i));
      tag.classList.toggle("off", !queryChart.isDatasetVisible(i));
      queryChart.update();
    });
    return tag;
  }));
  queryMode.addEventListener("change", () => {
    queryChart.data.datasets.forEach((d, i) => { d.data = querySeries(ops[i]); });
    queryChart.update();
  });
  document.getElementById("log-scale").addEventListener("change", (e) => {
    const log = e.target.checked;
    queryChart.options.scales.y.type = log ? "logarithmic" : "linear";
    queryChart.options.scales.y.beginAtZero = !log;
    queryChart.update();
  });

  const convertBody = document.getElementById("convert-rows");
  for (const f of formats) {
    const tr = el("tr");
    const time = el("td", fmtS(last.convert[f]));
    time.title = "tet convert --jobs 0";
    tr.append(formatCell(f), time, changeCell(last.convert[f], prev?.convert[f]));
    convertBody.append(tr);
  }
  const body = document.getElementById("rows");
  for (const o of ops) for (const f of formats) {
    if (MODES.every((mode) => timeAt(last, "tet", o, mode, f) == null)) continue;
    const tr = el("tr");
    tr.append(
      el("td", o), formatCell(f),
      el("td", fmtMs(timeAt(last, "tet", o, "ST", f))),
      el("td", fmtMs(timeAt(last, "tet", o, "par", f))),
      changeCell(timeAt(last, "tet", o, "ST", f), prev && timeAt(prev, "tet", o, "ST", f)),
      changeCell(timeAt(last, "tet", o, "par", f), prev && timeAt(prev, "tet", o, "par", f)),
      el("td", fmtMs(timeAt(last, "source", o, "ST", f))),
      el("td", fmtMs(timeAt(last, "source", o, "par", f))),
      el("td", fmtX(speedup(last, o, "ST", f))),
      el("td", fmtX(speedup(last, o, "par", f))),
    );
    body.append(tr);
  }
}
render();

const APPEARANCE_KEY = "tetration-bench-appearance";
const themeButton = document.getElementById("theme");
const syncThemeButton = () => {
  const dark = document.documentElement.classList.contains("dark");
  const next = dark ? "light" : "dark";
  themeButton.setAttribute("aria-checked", dark ? "true" : "false");
  themeButton.title = `Switch to ${next} theme`;
  themeButton.setAttribute("aria-label", `Switch to ${next} theme`);
};
syncThemeButton();
themeButton.addEventListener("click", () => {
  const next = document.documentElement.classList.contains("dark") ? "light" : "dark";
  localStorage.setItem(APPEARANCE_KEY, next);
  location.reload();
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
  const stored = localStorage.getItem(APPEARANCE_KEY);
  if (stored !== "light" && stored !== "dark") location.reload();
});
