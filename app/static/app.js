"use strict";

const ORDER = ["random", "response", "s_learner", "t_learner", "class_transformation", "x_learner", "s_ensemble"];
const SEGMENT_ORDER = ["persuadable", "sure_thing", "lost_cause", "sleeping_dog"];

const state = { overview: null, models: null, curves: null, segments: null, binsModel: null };

const nf = (digits = 0) => new Intl.NumberFormat("ru-RU", { maximumFractionDigits: digits, minimumFractionDigits: digits });
const fmt = (x, d = 0) => (x == null || Number.isNaN(x) ? "-" : nf(d).format(x));
const pp = (x, d = 1) => `${x > 0 ? "+" : ""}${fmt(x * 100, d)} п.п.`;
const pct = (x, d = 0) => `${fmt(x * 100, d)}%`;
const rub = (x) => `${fmt(x)} ₽`;
const signedRub = (x) => `${x > 0 ? "+" : ""}${fmt(x)} ₽`;

const $ = (id) => document.getElementById(id);

function featValue(name, v) {
  if (v == null || Number.isNaN(v)) return "-";
  if (typeof v === "boolean") return v ? "да" : "нет";
  if (typeof v !== "number") return esc(v);
  if (name.endsWith("_share")) return pct(v, 1);
  return fmt(v, Number.isInteger(v) || Math.abs(v) >= 10 ? 0 : 2);
}
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const SANS = "Onest, system-ui, -apple-system, Segoe UI, Roboto, sans-serif";
const MONO = "JetBrains Mono, ui-monospace, Consolas, monospace";

// монохром: основная модель белая, модель отклика светло-серая пунктиром,
// остальные uplift-модели темно-серые (контекст), случайный выбор точками
function lineStyle(model, focus = state.overview.best_model) {
  if (model === focus) return { color: css("--main"), width: 2.5 };
  if (model === "response") return { color: css("--ref"), width: 1.5, dash: "dash" };
  if (model === "random") return { color: css("--ctx"), width: 1, dash: "dot" };
  return { color: css("--ctx"), width: 1.2 };
}
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

async function api(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
}

// общий вид графиков

function layout(extra = {}) {
  const fg2 = css("--fg-2");
  const axis = (more = {}) => ({
    gridcolor: css("--line"),
    linecolor: css("--line-2"),
    zerolinecolor: css("--line-2"),
    tickfont: { family: MONO, color: css("--muted"), size: 11 },
    automargin: true,
    ...more,
    title: { font: { family: MONO, color: css("--muted"), size: 11 }, standoff: 14, ...(more.title || {}) },
  });
  return {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: SANS, color: fg2, size: 13 },
    margin: { l: 8, r: 8, t: 8, b: 8 },
    hoverlabel: { bgcolor: "#0b0b0b", bordercolor: css("--line-2"), font: { family: MONO, color: css("--fg"), size: 12 } },
    legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom", font: { size: 12, color: fg2 } },
    separators: ", ",
    ...extra,
    xaxis: axis(extra.xaxis),
    yaxis: axis(extra.yaxis),
  };
}

const plotConfig = { displayModeBar: false, responsive: true, locale: "ru" };
const draw = (id, data, lay) => Plotly.react(id, data, layout(lay), plotConfig);

function metric(model, name) {
  return state.models.models.find((m) => m.model === model).metrics[name];
}
const title = (k) => state.overview.titles[k];

// первый экран и данные

function renderHero() {
  const d = state.overview.dataset;
  const best = state.overview.best_model;
  const u10 = metric(best, "uplift@10").value;
  const resp = metric("response", "qini_auc").value;
  const tiles = [
    { label: "Средний эффект SMS", value: pp(d.ate), sub: `95% интервал: ${pp(d.ate_low)} ... ${pp(d.ate_high)}` },
    { label: "Эффект в топ-10% по основной модели", value: pp(u10), sub: `в ${fmt(u10 / d.ate, 1)} раза выше среднего` },
    { label: "Qini модели отклика", value: fmt(resp, 4), sub: resp < 0 ? "хуже случайного выбора" : "близко к случайному выбору" },
    { label: "Qini основной модели", value: fmt(metric(best, "qini_auc").value, 4), sub: `${title(best)}, выбрана кросс-валидацией` },
  ];
  $("hero-tiles").innerHTML = tiles.map(stat).join("");
}

function stat(t) {
  return `<div class="stat"><div class="label">${esc(t.label)}</div><div class="value ${t.cls || ""}">${t.value}</div>${t.sub ? `<div class="sub">${t.sub}</div>` : ""}</div>`;
}

function renderData() {
  const d = state.overview.dataset;
  const s = state.overview.split;
  const facts = [
    ["Клиентов в эксперименте", fmt(d.n_clients)],
    ["Строк истории покупок", fmt(d.n_purchase_rows)],
    ["Период истории", `${d.history_start} ... ${d.history_end}`],
    ["Доля получивших SMS", pct(d.treatment_share, 1)],
    ["Конверсия с SMS / без", `${pct(d.rate_treatment, 1)} / ${pct(d.rate_control, 1)}`],
    ["Признаков", fmt(d.n_features)],
    ["Train / valid / test", `${fmt(s.train)} / ${fmt(s.valid)} / ${fmt(s.test)}`],
  ];
  $("data-facts").innerHTML = facts.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");

  const rows = d.balance.slice().reverse();
  draw(
    "chart-balance",
    [{
      type: "bar", orientation: "h",
      x: rows.map((r) => r.smd), y: rows.map((r) => r.label),
      marker: { color: css("--ref") }, width: 0.45,
      hovertemplate: "%{y}<br>SMD %{x:.4f}<extra></extra>",
    }],
    {
      xaxis: { range: [-0.1, 0.1], title: { text: "SMD (граница хорошего баланса: ±0.1)" }, zeroline: true },
      yaxis: { tickfont: { size: 11 } },
      margin: { l: 8, r: 8, t: 4, b: 8 },
      bargap: 0.3,
    },
  );
}

// модели

function renderModelsTable() {
  const best = state.overview.best_model;
  const head = ["Модель", "Qini AUC", "Uplift AUC", "Uplift@10%", "Uplift@20%", "Uplift@30%", "Лучше отклика*"];
  const cell = (m, k, f) => {
    const v = m.metrics[k];
    return `<td>${f(v.value)}<br><span class="ci">${f(v.low)} ... ${f(v.high)}</span></td>`;
  };
  const ordered = ORDER.map((k) => state.models.models.find((m) => m.model === k)).filter(Boolean);
  const rows = ordered.map((m) => {
    const p = m.metrics.qini_auc.p_better;
    return `<tr class="${m.model === best ? "best" : ""}">
      <td>${esc(m.title)}${m.model === best ? '<span class="tag">основная</span>' : ""}</td>
      ${cell(m, "qini_auc", (x) => fmt(x, 4))}
      ${cell(m, "uplift_auc", (x) => fmt(x, 4))}
      ${cell(m, "uplift@10", (x) => pp(x))}
      ${cell(m, "uplift@20", (x) => pp(x))}
      ${cell(m, "uplift@30", (x) => pp(x))}
      <td>${p == null ? "-" : pct(p)}</td></tr>`;
  });
  $("models-table").innerHTML = `<thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody>`;

  const pw = state.models.pairwise_qini;
  const names = Object.keys(pw);
  const strong = [];
  for (const a of names) for (const b of names) if (a !== b && pw[a][b] >= 0.95) strong.push(`${title(a)} лучше ${title(b)} (${pct(pw[a][b])} выборок)`);
  $("models-note").innerHTML =
    "* Доля бутстрэп-выборок, в которых Qini модели выше, чем у модели отклика. " +
    `Основная модель (${esc(title(best))}) выбрана 5-fold кросс-валидацией на train+valid, test в выборе не участвовал. ` +
    "Все uplift-модели надежно лучше модели отклика, а различия между ними на test в основном в пределах шума" +
    (strong.length ? `; устойчиво различаются только: ${esc(strong.join("; "))}.` : ".");
  const cv = state.models.cv;
  if (cv) {
    const parts = Object.entries(cv.summary)
      .sort((a, b) => b[1].qini_auc.mean - a[1].qini_auc.mean)
      .map(([k, v]) => `${title(k)} ${fmt(v.qini_auc.mean, 4)} ± ${fmt(v.qini_auc.std, 4)}`);
    $("models-note").innerHTML += ` Кросс-валидация на ${cv.folds} фолдах (Qini, среднее ± std): ${esc(parts.join(", "))}.`;
  }
}

function renderQini() {
  const c = state.curves;
  const x = c.share.value;
  const best = state.overview.best_model;
  // контекстные модели идут первыми, чтобы основная рисовалась поверх
  const others = ORDER.filter((k) => c[k] && !["random", "response", best].includes(k));
  const traces = [...others, "response", best].map((k, i) => {
    const other = others.includes(k);
    return {
      type: "scatter", mode: "lines", x, y: c[k].qini, line: lineStyle(k),
      name: other ? "Другие uplift-модели" : title(k),
      legendgroup: other ? "other" : k, showlegend: !other || i === 0,
      hovertemplate: `${title(k)}: %{y:.2%}<extra></extra>`,
    };
  });
  const end = c.random.qini.at(-1);
  traces.unshift({
    type: "scatter", mode: "lines", name: "Случайный выбор", x: [0, 1], y: [0, end],
    line: lineStyle("random"), hoverinfo: "skip",
  });
  draw("chart-qini", traces, {
    hovermode: "x unified",
    xaxis: { tickformat: ".0%", title: { text: "Доля базы по убыванию прогноза" } },
    yaxis: { tickformat: ".1%", title: { text: "Доп. покупки, % базы" } },
  });
}

async function renderBins(model) {
  state.binsModel = model;
  const kinds = ORDER.filter((k) => k !== "random");
  $("bins-model").innerHTML = kinds
    .map((k) => `<button type="button" data-k="${k}" aria-pressed="${k === model}">${esc(title(k))}</button>`)
    .join("");
  const bins = await api(`/api/bins?model=${model}`);
  if (state.binsModel !== model) return;
  draw(
    "chart-bins",
    [{
      type: "bar", x: bins.map((b) => b.bin), y: bins.map((b) => b.uplift),
      error_y: { type: "data", array: bins.map((b) => 1.96 * b.se), color: css("--muted"), thickness: 1, width: 3 },
      marker: { color: css("--main") }, width: 0.5,
      customdata: bins.map((b) => [b.rate_t, b.rate_c, b.n_t + b.n_c]),
      hovertemplate: "Дециль %{x}<br>Эффект %{y:.1%}<br>С SMS %{customdata[0]:.1%}, без %{customdata[1]:.1%}<br>Клиентов %{customdata[2]}<extra></extra>",
    }],
    {
      xaxis: { dtick: 1, showgrid: false, title: { text: "Дециль прогноза (1 = самый высокий)" } },
      yaxis: { tickformat: ".0%", title: { text: "Фактический эффект" } },
      showlegend: false,
    },
  );
}

// кампания

const campaignInputs = ["c-model", "c-share", "c-cost", "c-value", "c-base"];
let campaignSeq = 0;

async function renderCampaign() {
  const seq = ++campaignSeq;
  const model = $("c-model").value;
  const share = +$("c-share").value;
  $("c-share-out").textContent = pct(share);
  const q = new URLSearchParams({
    model, share, sms_cost: $("c-cost").value || 0, buyer_value: $("c-value").value || 0, base_size: $("c-base").value || 100000,
  });
  let c;
  try {
    c = await api(`/api/campaign?${q}`);
  } catch {
    if (seq === campaignSeq) $("campaign-note").textContent = "Проверьте параметры: цена SMS от 0 до 100 руб., маржа до 10 000 руб., база от 1 000 до 10 млн клиентов.";
    return;
  }
  // ответ на устаревший запрос (ползунок уже сдвинули дальше) не рисуем
  if (seq !== campaignSeq) return;
  const s = c.selected.at_share;
  const r = c.response.at_share;
  const all = c.send_all;
  const opt = c.selected.optimum;
  const tiles = [
    { label: "SMS отправлено", value: fmt(s.n_sms), sub: `стоимость ${rub(s.cost)}` },
    { label: "Дополнительных покупателей", value: fmt(s.extra_buyers), sub: `модель отклика при той же доле: ${fmt(r.extra_buyers)}` },
    { label: "Прибыль кампании", value: signedRub(s.profit), cls: s.profit >= 0 ? "up" : "down", sub: `модель отклика: ${signedRub(r.profit)}` },
    { label: "Рассылка всем", value: signedRub(all.profit), cls: all.profit >= 0 ? "up" : "down", sub: `${fmt(all.n_sms)} SMS, ${fmt(all.extra_buyers)} доп. покупателей` },
  ];
  $("campaign-tiles").innerHTML = tiles.map(stat).join("");

  const x = c.share_grid;
  draw(
    "chart-profit",
    [
      { type: "scatter", mode: "lines", name: c.response.title, x, y: c.response.profit_curve, line: lineStyle("response"), hovertemplate: `${c.response.title}: %{y:,.0f} ₽<extra></extra>` },
      { type: "scatter", mode: "lines", name: c.selected.title, x, y: c.selected.profit_curve, line: lineStyle(model, model), hovertemplate: `${c.selected.title}: %{y:,.0f} ₽<extra></extra>` },
      { type: "scatter", mode: "markers", name: "Оптимум", x: [opt.share], y: [opt.profit], marker: { color: css("--bg"), size: 11, symbol: "square", line: { color: css("--main"), width: 2 } }, hovertemplate: "Оптимум: %{x:.0%}, %{y:,.0f} ₽<extra></extra>" },
    ],
    {
      hovermode: "x unified",
      xaxis: { tickformat: ".0%", title: { text: "Доля базы для рассылки" } },
      yaxis: { title: { text: "Прибыль, ₽" }, tickformat: ",.0f" },
      shapes: [{ type: "line", x0: share, x1: share, yref: "paper", y0: 0, y1: 1, line: { color: css("--muted"), width: 1, dash: "dot" } }],
    },
  );
  const alt = Math.max(all.profit, 0);
  const diff = opt.profit - alt;
  const versus = all.profit > 0 ? "рассылка всем" : "отказ от рассылки";
  $("campaign-note").textContent =
    (opt.share > 0
      ? `Оптимум: разослать ${pct(opt.share, 1)} базы (${fmt(opt.n_sms)} SMS), прибыль ${signedRub(opt.profit)}, ` +
        (diff >= 0 ? `на ${rub(diff)} больше, чем ${versus}.` : `на ${rub(-diff)} меньше, чем ${versus}: при таких ценах выгоднее не отбирать клиентов.`)
      : "При таких ценах рассылка не окупается ни для какой доли базы.") +
    " Оптимальная доля подобрана на validation, прибыль посчитана на отложенной выборке, поэтому оценка не завышена.";
}

// кому слать

function renderSegments() {
  const seg = state.segments.segments.slice().sort((a, b) => SEGMENT_ORDER.indexOf(a.segment) - SEGMENT_ORDER.indexOf(b.segment));
  const head = ["Тип", "Клиентов", "Доля", "Прогноз эффекта", "Факт: с SMS", "Факт: без SMS", "Факт: эффект"];
  const rows = seg.map((s) => `<tr>
    <td>${esc(s.title)}</td><td>${fmt(s.n)}</td><td>${pct(s.share, s.share < 0.001 ? 2 : s.share < 0.01 ? 1 : 0)}</td><td>${pp(s.pred_uplift)}</td>
    <td>${pct(s.rate_t, 1)}</td><td>${pct(s.rate_c, 1)}</td>
    <td class="${s.uplift > 0 ? "up" : "down"}">${pp(s.uplift)}<br><span class="ci">±${fmt(1.96 * s.se * 100, 1)}</span></td></tr>`);
  $("segments-table").innerHTML = `<thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody>`;

  const imp = state.segments.importance.slice().reverse();
  draw(
    "chart-importance",
    [{
      type: "bar", orientation: "h", x: imp.map((r) => r.mean_abs_shap), y: imp.map((r) => r.label),
      marker: { color: imp.map((r) => (r.direction == null ? css("--ctx") : r.direction >= 0 ? css("--main") : css("--neg"))) },
      width: 0.45,
      customdata: imp.map((r) => (r.direction == null ? "направление не определено" : r.direction >= 0 ? "больше значение, выше эффект" : "больше значение, ниже эффект")),
      hovertemplate: "%{y}<br>Средний |вклад| %{x:.2%}<br>%{customdata}<extra></extra>",
    }],
    {
      xaxis: { tickformat: ".1%", title: { text: "Средний модуль вклада в uplift" } },
      yaxis: { tickfont: { size: 11 } },
      showlegend: false,
    },
  );

  const rules = state.segments.rules;
  const maxEff = Math.max(...rules.map((r) => Math.abs(r.uplift)));
  $("rules").innerHTML = rules.map((r) => `<div class="rule">
      <div class="conds">${r.rules.map((c) => `<span>${esc(c)}</span>`).join("")}</div>
      <div class="eff ${r.uplift > 0 ? "up" : "down"}">${pp(r.uplift)}</div>
      <div class="bar"><i style="width:${Math.max(0, (r.uplift / maxEff) * 100)}%"></i></div>
      <div class="meta">${pct(r.share)} базы · прогноз ${pp(r.pred_uplift)} · факт ${pp(r.uplift)} ± ${fmt(1.96 * r.se * 100, 1)} п.п.</div>
    </div>`).join("");

  const portrait = state.segments.portrait;
  const feats = state.segments.importance.filter((f) => f.feature in portrait[0]).slice(0, 6);
  const head2 = ["Дециль", "Прогноз", "Факт", ...feats.map((f) => f.label)];
  const rows2 = portrait.map((p) => `<tr><td>${p.decile}</td><td>${pp(p.pred_uplift)}</td><td>${pp(p.uplift)}</td>${feats.map((f) => `<td>${featValue(f.feature, p[f.feature])}</td>`).join("")}</tr>`);
  $("portrait-table").innerHTML = `<thead><tr>${head2.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${rows2.join("")}</tbody>`;
}

// клиент

let clientSegment = "";
let clientSeq = 0;

async function renderClient(refetch = true) {
  const seq = ++clientSeq;
  const segTitles = Object.fromEntries(state.segments.segments.map((s) => [s.segment, s.title]));
  $("client-seg").innerHTML = [["", "Любой"], ...SEGMENT_ORDER.map((k) => [k, segTitles[k]])]
    .map(([k, t]) => `<button type="button" data-seg="${k}" aria-pressed="${k === clientSegment}">${esc(t)}</button>`)
    .join("") + '<button type="button" data-seg="next">Другой клиент +</button>';
  // при смене темы перерисовываем того же клиента, а не берем нового
  const c = refetch || !state.client
    ? await api(`/api/clients/random${clientSegment ? `?segment=${clientSegment}` : ""}`)
    : state.client;
  if (seq !== clientSeq) return;
  state.client = c;
  const contrib = c.contributions.slice().reverse();

  $("client-card").innerHTML = `<div class="card-grid">
    <div class="decision">
      <p class="verdict ${c.send ? "up" : "down"}">${c.send ? "Отправить SMS" : "Не отправлять"}</p>
      <p class="why">Прогноз эффекта ${pp(c.uplift, 2)}: выше, чем у ${pct(c.percentile)} клиентов.
        Тип: ${esc(segTitles[c.segment])}.</p>
      <dl class="probs">
        <dt>P(покупка | SMS)</dt><dd>${pct(c.p_treated, 1)}</dd>
        <dt>P(покупка | без SMS)</dt><dd>${pct(c.p_control, 1)}</dd>
        <dt>Эффект SMS</dt><dd>${pp(c.uplift, 2)}</dd>
      </dl>
      <p class="fact-line">Оценки: ${esc(title(c.outcome_model))}. В эксперименте: ${c.treatment ? "получил SMS" : "не получил SMS"}, ${c.target ? "купил" : "не купил"}. Клиент ${esc(c.client_id)}.</p>
    </div>
    <div class="explain">
      <h3>Почему такой прогноз</h3>
      <p class="muted">Вклад признаков в прогноз эффекта по X-learner (его прогноз для клиента ${pp(c.explainer_uplift, 2)}): белые увеличивают эффект SMS, серые уменьшают. SHAP точно раскладывает прогноз X-learner, поэтому объяснение строится по нему.</p>
      <div class="chart" id="chart-client" style="height:260px"></div>
      <details><summary>Все признаки клиента</summary>
        <div class="feature-list">${Object.entries(c.features).map(([k, v]) => `<div><span>${esc(state.labels[k] || k)}</span><span>${featValue(k, v)}</span></div>`).join("")}</div>
      </details>
    </div>
  </div>`;

  draw(
    "chart-client",
    [{
      type: "bar", orientation: "h",
      x: contrib.map((r) => r.shap),
      y: contrib.map((r) => `${r.label}: ${featValue(r.feature, r.value)}`),
      marker: { color: contrib.map((r) => (r.shap >= 0 ? css("--main") : css("--neg"))) },
      width: 0.45,
      hovertemplate: "%{y}<br>Вклад %{x:+.2%}<extra></extra>",
    }],
    { xaxis: { tickformat: "+.1%", zeroline: true }, yaxis: { tickfont: { size: 11 } }, showlegend: false },
  );
}

// запуск

async function renderAll() {
  renderHero();
  renderData();
  renderModelsTable();
  renderQini();
  await renderBins(state.binsModel || state.overview.best_model);
  await renderCampaign();
  renderSegments();
  await renderClient(false);
}

function bind() {
  $("bins-model").addEventListener("click", (e) => {
    const k = e.target.closest("button")?.dataset.k;
    if (k) renderBins(k);
  });
  $("client-seg").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    if (b.dataset.seg !== "next") clientSegment = b.dataset.seg;
    renderClient();
  });
  let timer;
  for (const id of campaignInputs) {
    $(id).addEventListener("input", () => {
      clearTimeout(timer);
      timer = setTimeout(renderCampaign, 60);
    });
  }
}

async function main() {
  const [overview, models, curves, segments, report] = await Promise.all([
    api("/api/overview"), api("/api/models"), api("/api/curves"), api("/api/segments"), api("/api/labels"),
  ]);
  Object.assign(state, { overview, models, curves, segments, labels: report });

  const sel = $("c-model");
  sel.innerHTML = ORDER.filter((k) => k !== "random" && k !== "response")
    .map((k) => `<option value="${k}" ${k === overview.best_model ? "selected" : ""}>${esc(title(k))}</option>`)
    .join("");
  const d = overview.campaign_defaults;
  $("c-cost").value = d.sms_cost;
  $("c-value").value = d.buyer_value;
  $("c-base").value = d.base_size;

  bind();
  // графики меряют подписи шрифтом, поэтому ждем веб-шрифты, но не дольше секунды
  await Promise.race([document.fonts?.ready, new Promise((r) => setTimeout(r, 1000))]);
  await renderAll();
}

document.addEventListener("DOMContentLoaded", main);
