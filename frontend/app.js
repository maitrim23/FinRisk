"use strict";

const $ = (sel) => document.querySelector(sel);
let META = null;
let FIELDS = [];
const TOP_DRIVERS = 10;

const pct = (p, d = 1) => `${(p * 100).toFixed(d)}%`;
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function fmtProb(p) {
  if (p < 0.001) return "<0.1%";
  return pct(p, p < 0.1 ? 1 : 0);
}

const TREND = new Set(["sales_growth", "asset_growth", "delta_roa", "delta_liabilities_to_assets",
  "delta_current_ratio", "delta_ebit_to_assets"]);

function fmtFeature(c, hasHistory) {
  const v = c.value;
  if (TREND.has(c.feature) && !hasHistory) return "n/a";
  switch (c.format) {
    case "x": return `${v.toFixed(2)}×`;
    case "pct": return pct(v);
    case "pp": return `${v >= 0 ? "+" : ""}${(v * 100).toFixed(1)} pp`;
    case "flag": return v >= 0.5 ? "Yes" : "No";
    case "money": {   // features store sign(x)·log(1+|x|); turn it back into $ millions
      const m = Math.sign(v) * Math.expm1(Math.abs(v));
      return `$${m.toLocaleString(undefined, { maximumFractionDigits: Math.abs(m) < 10 ? 1 : 0 })}M`;
    }
    default: return `${v >= 0 && c.feature.startsWith("delta") ? "+" : ""}${v.toFixed(2)}`;
  }
}

function fmtShap(s, scale) {
  const sign = s >= 0 ? "+" : "−";
  return scale === "probability" ? `${sign}${Math.abs(s * 100).toFixed(2)} pp` : `${sign}${Math.abs(s).toFixed(2)}`;
}

async function api(path, options) {
  const res = await fetch(path, options);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = Array.isArray(body.detail)
      ? body.detail.map((d) => `${d.loc.slice(-1)[0]}: ${d.msg}`).join("; ")
      : body.detail || res.statusText;
    throw new Error(detail);
  }
  return body;
}

document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((t) => {
    t.classList.toggle("active", t === tab);
    t.setAttribute("aria-selected", t === tab);
  });
  $("#tab-demo").classList.toggle("hidden", tab.dataset.tab !== "demo");
  $("#tab-input").classList.toggle("hidden", tab.dataset.tab !== "input");
}));

async function loadDemo() {
  const rows = await api("/api/demo");
  $("#demo-rows").innerHTML = rows.map((r) => `
    <tr tabindex="0" data-company="${esc(r.company_name)}">
      <td>${esc(r.company_name)}</td>
      <td>${r.year}</td>
      <td class="${r.true_label === "failed" ? "outcome-failed" : ""}">${r.true_label === "failed" ? "Failed" : "Survived"}</td>
      <td class="num"><span class="pill ${r.band}">${fmtProb(r.probability)}</span></td>
    </tr>`).join("");
  $("#demo-rows").querySelectorAll("tr").forEach((tr) => {
    const open = () => scoreDemo(tr.dataset.company, tr);
    tr.addEventListener("click", open);
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } });
  });
}

async function scoreDemo(company, tr) {
  document.querySelectorAll("#demo-rows tr").forEach((r) => r.classList.toggle("selected", r === tr));
  await withLoading(async () => {
    const result = await api(`/api/demo/${encodeURIComponent(company)}`);
    renderResult(result, { title: company, subtitle: `Statements for ${result.company.year}` });
    fillForm(result.inputs.current, result.inputs.previous);   // so it can be edited in "Your statements"
  });
}

function buildForm() {
  const groups = Object.entries(META.statements).map(([name, fields]) => `
    <fieldset>
      <legend>${esc(name)}</legend>
      <div class="field-row head"><span></span><span class="num">This year</span><span class="num prev-col">Previous year</span></div>
      ${fields.map((f) => `
        <div class="field-row">
          <label for="cur-${f.field}">${esc(f.label)}</label>
          <input id="cur-${f.field}" name="cur-${f.field}" inputmode="decimal" autocomplete="off" aria-label="${esc(f.label)} this year">
          <input id="prev-${f.field}" name="prev-${f.field}" class="prev-col" inputmode="decimal" autocomplete="off" aria-label="${esc(f.label)} previous year">
        </div>`).join("")}
    </fieldset>`).join("");
  $("#form-groups").innerHTML = groups;
  FIELDS = Object.values(META.statements).flat().map((f) => f.field);
}

function togglePrevious() {
  $("#statements-form").classList.toggle("no-prev", !$("#use-previous").checked);
}
$("#use-previous").addEventListener("change", togglePrevious);

function fillForm(current, previous) {
  for (const f of FIELDS) {
    $(`#cur-${f}`).value = current?.[f] ?? "";
    $(`#prev-${f}`).value = previous?.[f] ?? "";
  }
  $("#use-previous").checked = Boolean(previous);
  togglePrevious();
  clearErrors();
}

function clearErrors() {
  document.querySelectorAll("#statements-form input.invalid").forEach((i) => i.classList.remove("invalid"));
  $("#form-error").classList.add("hidden");
}

function showFormError(msg) {
  $("#form-error").textContent = msg;
  $("#form-error").classList.remove("hidden");
}

function readYear(prefix) {
  const out = {}, bad = [];
  for (const f of FIELDS) {
    const input = $(`#${prefix}-${f}`);
    const text = input.value.trim().replace(/,/g, "");
    const v = Number(text);
    if (text === "" || !Number.isFinite(v)) { bad.push(input); continue; }
    out[f] = v;
  }
  return { values: out, bad };
}

$("#statements-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  clearErrors();
  const usePrev = $("#use-previous").checked;
  const cur = readYear("cur");
  const prev = usePrev ? readYear("prev") : { values: null, bad: [] };
  const bad = [...cur.bad, ...prev.bad];
  bad.forEach((i) => i.classList.add("invalid"));
  if (bad.length) return showFormError(`${bad.length} value${bad.length > 1 ? "s are" : " is"} missing or not a number. Use 0 if an item doesn't apply.`);
  if (cur.values.total_assets <= 0 || (usePrev && prev.values.total_assets <= 0)) {
    return showFormError("Total assets must be greater than 0.");
  }
  await withLoading(async () => {
    const result = await api("/api/score", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ current: cur.values, previous: prev.values }),
    });
    document.querySelectorAll("#demo-rows tr").forEach((r) => r.classList.remove("selected"));
    renderResult(result, { title: "Your company", subtitle: usePrev ? "This year, with previous-year trends" : "This year only (no trends)" });
  }, showFormError);
});

$("#clear-form").addEventListener("click", () => {
  document.querySelectorAll("#statements-form input:not([type=checkbox])").forEach((i) => { i.value = ""; });
  clearErrors();
});

// Accepts columns named like the API fields (total_assets), their labels (Total Assets) or Kaggle's X1..X18.
// One row = this year. Two or more rows = the last two (sorted by a "year" column if there is one).
const KAGGLE = ["current_assets", "cost_of_goods_sold", "depreciation_amortization", "ebitda", "inventory", "net_income",
  "total_receivables", "market_value", "net_sales", "total_assets", "total_long_term_debt", "ebit", "gross_profit",
  "total_current_liabilities", "retained_earnings", "total_revenue", "total_liabilities", "total_operating_expenses"];
const normalise = (h) => h.trim().toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");

function parseCsv(text) {
  const lines = text.split(/\r?\n/).filter((l) => l.trim() !== "");
  if (lines.length < 2) throw new Error("The CSV needs a header row and at least one row of values.");
  const header = lines[0].split(",").map((h) => {
    const n = normalise(h.replace(/^"|"$/g, ""));
    const k = /^x(\d{1,2})$/.exec(n);
    return k ? KAGGLE[Number(k[1]) - 1] ?? n : n;
  });
  const missing = FIELDS.filter((f) => !header.includes(f));
  if (missing.length) throw new Error(`Missing columns: ${missing.join(", ")}`);
  let rows = lines.slice(1).map((l) => {
    const cells = l.split(",").map((c) => c.trim().replace(/^"|"$/g, ""));
    return Object.fromEntries(header.map((h, i) => [h, cells[i]]));
  });
  if (header.includes("year")) rows.sort((a, b) => Number(a.year) - Number(b.year));
  rows = rows.slice(-2);
  const pick = (r) => Object.fromEntries(FIELDS.map((f) => [f, r[f]]));
  return rows.length === 2 ? { current: pick(rows[1]), previous: pick(rows[0]) } : { current: pick(rows[0]), previous: null };
}

$("#csv-file").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  clearErrors();
  try {
    const { current, previous } = parseCsv(await file.text());
    fillForm(current, previous);
  } catch (err) {
    showFormError(err.message);
  }
});

$("#csv-template").addEventListener("click", () => {
  const csv = `year,${FIELDS.join(",")}\n2023${",".repeat(FIELDS.length)}\n2024${",".repeat(FIELDS.length)}\n`;
  const a = Object.assign(document.createElement("a"), {
    href: URL.createObjectURL(new Blob([csv], { type: "text/csv" })), download: "finrisk_template.csv",
  });
  a.click();
  URL.revokeObjectURL(a.href);
});

async function withLoading(fn, onError) {
  const panel = $("#result");
  panel.classList.add("loading");
  try { await fn(); }
  catch (err) { (onError || renderError)(err.message); }
  finally { panel.classList.remove("loading"); }
}

function renderError(msg) {
  $("#result").innerHTML = `<div class="empty"><h2>Something went wrong</h2><p>${esc(msg)}</p></div>`;
}

// Risk scale is logarithmic (0.1% … 100%) so the low and medium bands stay readable.
const scalePos = (p) => Math.min(100, Math.max(0, (Math.log10(Math.max(p, 0.001)) + 3) / 3 * 100));

function renderResult(r, { title, subtitle }) {
  const bandText = { low: "Low risk", medium: "Medium risk", high: "High risk" }[r.band];
  const med = META.bands.medium[0], high = META.bands.high[0];
  const ex = r.explanation;
  const contribs = ex.contributions;
  const shown = contribs.slice(0, TOP_DRIVERS);
  const rest = contribs.slice(TOP_DRIVERS).reduce((s, c) => s + c.shap, 0);
  const maxAbs = Math.max(...shown.map((c) => Math.abs(c.shap)), 1e-9);

  let verdict = "";
  if (r.company) {
    const failed = r.company.true_label === "failed";
    const right = failed === r.flagged;
    const what = failed ? (r.flagged ? "Caught: the model flagged it" : "Missed: not flagged")
                        : (r.flagged ? "False alarm: flagged but survived" : "Correct: not flagged");
    verdict = `<div class="card ${right ? "verdict-right" : "verdict-wrong"}">
      <div class="k">Actual outcome</div><div class="v">${failed ? "Failed" : "Survived"}</div><div class="s">${what}</div></div>`;
  }

  const zoneText = { distress: "Distress zone (Z < 1.81)", grey: "Grey zone (1.81–2.99)", safe: "Safe zone (Z > 2.99)" }[r.altman_zone];

  $("#result").innerHTML = `
    <div class="result-head"><h2>${esc(title)}</h2><span class="muted">${esc(subtitle)}</span></div>

    <div class="score">
      <div class="score-big ${r.band}">${fmtProb(r.probability)}</div>
      <div class="score-side">
        <div><span class="pill ${r.band}">${bandText}</span></div>
        <div class="muted">chance of failing within about 2 years ·
          ${r.relative_risk >= 1 ? `${r.relative_risk.toFixed(1)}× the average company` : `below the ${pct(META.base_rate)} average`}</div>
      </div>
    </div>

    <div class="scale" aria-hidden="true">
      <div class="scale-bar">
        <span class="z-low" style="width:${scalePos(med)}%"></span>
        <span class="z-medium" style="width:${scalePos(high) - scalePos(med)}%"></span>
        <span class="z-high" style="width:${100 - scalePos(high)}%"></span>
        <i class="scale-marker" style="left:${scalePos(r.probability)}%"></i>
      </div>
      <div class="scale-labels">
        <span style="left:0;transform:none">0.1%</span>
        <span style="left:${scalePos(med)}%">${pct(med)}</span>
        <span style="left:${scalePos(high)}%">${pct(high)} flag</span>
        <span style="right:0;left:auto;transform:none">100%</span>
      </div>
    </div>

    <div class="cards">
      ${verdict}
      <div class="card"><div class="k">Altman Z-score</div><div class="v">${r.altman_z.toFixed(2)}</div><div class="s">${zoneText}</div></div>
      <div class="card"><div class="k">Flag threshold</div><div class="v">${pct(META.threshold)}</div><div class="s">${r.flagged ? "Above: flagged as at risk" : "Below: not flagged"}</div></div>
    </div>

    <div class="drivers">
      <h3>What drove this score</h3>
      <p class="hint">Each bar shows how much one number moved the model's raw score, from the average company
        (${ex.scale === "probability" ? pct(ex.base_value) : ex.base_value.toFixed(2)}) to this company
        (${ex.scale === "probability" ? pct(ex.raw_score) : ex.raw_score.toFixed(2)}).</p>
      <div class="legend"><span><i style="background:var(--up)"></i>raises risk</span><span><i style="background:var(--down)"></i>lowers risk</span></div>
      ${shown.map((c) => {
        const w = Math.abs(c.shap) / maxAbs * 50;
        const dir = c.shap >= 0 ? "up" : "down";
        return `<div class="driver" title="${esc(c.feature)}">
          <span class="name">${esc(c.label)}</span>
          <span class="val">${esc(fmtFeature(c, r.has_history))}</span>
          <span class="bar-track"><span class="bar ${dir}" style="width:${w}%"></span></span>
          <span class="shap-num ${dir}">${fmtShap(c.shap, ex.scale)}</span>
        </div>`;
      }).join("")}
      <div class="driver"><span class="name muted">${contribs.length - shown.length} other features</span><span class="val"></span>
        <span class="bar-track"></span><span class="shap-num">${fmtShap(rest, ex.scale)}</span></div>
      <p class="note">The raw score is then calibrated into the probability above, which keeps the order but makes
        the number honest (a calibrated 10% means about 1 in 10 such companies really fail).
        SHAP explains the model, not the economy: these are associations, not causes.</p>
    </div>`;
}

(async function init() {
  try {
    META = await api("/api/meta");
    const t = META.test;
    $("#model-chip").textContent = `Model: ${META.model.replace("_", " ")} · test PR-AUC ${t["PR-AUC"].toFixed(3)}`;
    $("#foot-metrics").textContent =
      `On unseen test companies the model caught ${pct(t.recall, 0)} of failures while flagging ${pct(t["flagged share"])} of companies ` +
      `(1 in ${Math.round(1 / t.precision)} flagged companies really failed). Altman Z < 1.81 would flag ${pct(META.test_baselines["altman_z (Z<1.81)"]["flagged share"], 0)}.`;
    buildForm();
    togglePrevious();
    await loadDemo();
    // a link like /?demo=C_7770 opens that company straight away
    const pre = new URLSearchParams(location.search).get("demo");
    const row = pre && [...document.querySelectorAll("#demo-rows tr")].find((tr) => tr.dataset.company === pre);
    if (row) await scoreDemo(pre, row);
  } catch (err) {
    $("#model-chip").textContent = "Backend not reachable";
    renderError(`Could not reach the API (${err.message}). Is the server running?`);
  }
})();
