/* ==========================================================================
   AeroSense DL - dashboard logic
   All data comes from the FastAPI backend (src/server.py).
   ========================================================================== */
'use strict';

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

const MODEL_VAR = {
  ensemble: '--m-ensemble', lstm: '--m-lstm', bilstm_attn: '--m-bilstm', transformer: '--m-transformer',
  lightgbm: '--m-lightgbm', ridge: '--m-ridge', persistence: '--m-persistence', seasonal_naive: '--m-snaive',
  lstm_standard: '--m-lstm-std', lstm_no_winter: '--m-lstm-nw',
};
const MAIN_MODELS = ['persistence', 'seasonal_naive', 'ridge', 'lightgbm', 'lstm', 'bilstm_attn', 'transformer', 'ensemble'];
const mc = (k) => css(MODEL_VAR[k] || '--text-3');
const PAGES = {
  live: ['Live monitor', 'Five-station campus sensor network · replay of the unseen 2025 test year'],
  forecast: ['Forecast lab', 'Compare every model on any hour of 2025 - and see what really happened next'],
  benchmarks: ['Model benchmarks', 'MAE, RMSE, R², category accuracy and calibrated uncertainty on 43,680 unseen test windows'],
  failure: ['Failure modes', 'Sensor noise, missing data, seasonal variation, extremes - quantified and explained'],
  robustness: ['Robustness lab', 'Inject sensor faults into a live forecast and watch the pipeline respond'],
  data: ['Data & pipeline', 'Campus IoT dataset, quality control, preprocessing and model architectures'],
  gallery: ['Report figures', 'Publication-ready figures for the report, paper and slides'],
};

const S = {
  meta: null, time: null, station: 'ACAD', page: 'live', charts: {}, cache: {},
  net: null, fc: null, fcModels: new Set(['ensemble', 'lstm', 'bilstm_attn', 'transformer', 'lightgbm', 'persistence']),
  playing: null, busy: false, bmScope: 'overall', bmMetric: 'MAE', bmCm: 'h1', fmMiss: 'models', fmSeason: 'season',
  stModel: 'ensemble', stress: null, wiValues: {}, wiBase: {},
};

/* ------------------------------------------------------------------ utils */
async function api(path, body) {
  const opt = body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {};
  const r = await fetch(path, opt);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch (e) { /* ignore */ }
    throw new Error(msg);
  }
  return r.json();
}
const f1 = (v) => (v == null || isNaN(v) ? '--' : (+v).toFixed(1));
const f2 = (v) => (v == null || isNaN(v) ? '--' : (+v).toFixed(2));
const f3 = (v) => (v == null || isNaN(v) ? '--' : (+v).toFixed(3));
const f0 = (v) => (v == null || isNaN(v) ? '--' : Math.round(+v).toString());
const pct = (v, d = 1) => (v == null ? '--' : (+v).toFixed(d) + '%');
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
function tlabel(s, withDay = true) {
  const d = new Date(s.replace(' ', 'T'));
  const hh = String(d.getHours()).padStart(2, '0') + ':00';
  return withDay ? `${d.getDate()} ${MONTHS[d.getMonth()]} ${hh}` : hh;
}
function toLocalInput(s) { return s.replace(' ', 'T').slice(0, 16); }
function fromLocalInput(v) { return v.replace('T', ' ') + ':00'; }
function addHours(s, h) {
  const d = new Date(s.replace(' ', 'T'));
  d.setHours(d.getHours() + h);
  const p = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:00:00`;
}
function catOf(aqi) {
  if (aqi == null || !S.meta) return { name: '--', color: '#888' };
  for (const c of S.meta.categories) if (c.max == null || aqi <= c.max) return c;
  return S.meta.categories[S.meta.categories.length - 1];
}
function alpha(hex, a) {
  const h = hex.replace('#', '');
  const n = parseInt(h.length === 3 ? h.split('').map((x) => x + x).join('') : h, 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}
function toast(msg, ms = 3200) {
  const t = $('#toast');
  t.textContent = msg; t.hidden = false;
  clearTimeout(t._h); t._h = setTimeout(() => { t.hidden = true; }, ms);
}
const mname = (k) => (S.meta?.models.find((m) => m.id === k)?.name) || k;
const stName = (id) => S.meta?.stations.find((s) => s.id === id)?.name || id;

/* ------------------------------------------------------------- charts */
function applyChartTheme() {
  Chart.defaults.font.family = css('--font') || 'Inter, sans-serif';
  Chart.defaults.font.size = 12;
  Chart.defaults.color = css('--text-2');
  Chart.defaults.borderColor = css('--grid');
  Chart.defaults.plugins.legend.labels.boxWidth = 12;
  Chart.defaults.plugins.legend.labels.boxHeight = 12;
  Chart.defaults.plugins.legend.labels.usePointStyle = false;
  Chart.defaults.plugins.tooltip.backgroundColor = css('--surface');
  Chart.defaults.plugins.tooltip.titleColor = css('--text');
  Chart.defaults.plugins.tooltip.bodyColor = css('--text');
  Chart.defaults.plugins.tooltip.borderColor = css('--border-strong');
  Chart.defaults.plugins.tooltip.borderWidth = 1;
  Chart.defaults.plugins.tooltip.padding = 10;
  Chart.defaults.plugins.tooltip.boxPadding = 4;
  Chart.defaults.elements.line.borderWidth = 2;
  Chart.defaults.elements.point.radius = 0;
  Chart.defaults.elements.point.hoverRadius = 4;
  Chart.defaults.elements.bar.borderRadius = 4;
  Chart.defaults.maintainAspectRatio = false;
  Chart.defaults.animation.duration = 350;
}

/* AQI category background bands */
const aqiBandsPlugin = {
  id: 'aqiBands',
  beforeDatasetsDraw(chart, _a, opts) {
    if (!opts || !opts.enabled || !S.meta) return;
    const { ctx, chartArea: a, scales: { y } } = chart;
    let lo = 0;
    ctx.save();
    for (const c of S.meta.categories) {
      const hi = c.max == null ? 500 : c.max;
      const yTop = y.getPixelForValue(Math.min(hi, y.max)); const yBot = y.getPixelForValue(Math.max(lo, y.min));
      if (hi > y.min && lo < y.max) {
        ctx.fillStyle = alpha(c.color, opts.alpha || 0.07);
        ctx.fillRect(a.left, yTop, a.right - a.left, yBot - yTop);
      }
      lo = hi;
    }
    ctx.restore();
  },
};
/* vertical "now" marker */
const nowLinePlugin = {
  id: 'nowLine',
  afterDatasetsDraw(chart, _a, opts) {
    if (!opts || opts.index == null) return;
    const { ctx, chartArea: a, scales: { x } } = chart;
    const px = x.getPixelForValue(opts.index);
    ctx.save();
    ctx.strokeStyle = css('--text-3'); ctx.setLineDash([4, 4]); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(px, a.top); ctx.lineTo(px, a.bottom); ctx.stroke();
    ctx.setLineDash([]); ctx.fillStyle = css('--text-2'); ctx.font = '600 11px ' + css('--font');
    ctx.fillText(opts.label || 'forecast issued', px + 6, a.top + 12);
    ctx.restore();
  },
};
Chart.register(aqiBandsPlugin, nowLinePlugin);

function chart(id, cfg) {
  if (S.charts[id]) S.charts[id].destroy();
  const el = document.getElementById(id);
  if (!el) return null;
  S.charts[id] = new Chart(el, cfg);
  return S.charts[id];
}
function lineDs(label, data, color, extra = {}) {
  return { label, data, borderColor: color, backgroundColor: color, borderWidth: 2, pointRadius: 0, tension: 0.25, spanGaps: true, ...extra };
}
function bandDs(lo, hi, color, label = '90% interval') {
  return [
    { label: '_lo', data: lo, borderWidth: 0, pointRadius: 0, fill: false, borderColor: 'transparent', tension: 0.25 },
    { label, data: hi, borderWidth: 0, pointRadius: 0, fill: '-1', backgroundColor: alpha(color, 0.16), borderColor: 'transparent', tension: 0.25 },
  ];
}
const legendNoHidden = { labels: { filter: (i) => !i.text.startsWith('_') } };
const tooltipNoHidden = { filter: (i) => !i.dataset.label.startsWith('_') && i.raw != null };
function yAxis(title, extra = {}) { return { title: { display: !!title, text: title }, grid: { color: css('--grid') }, ...extra }; }
function xAxis(extra = {}) { return { grid: { display: false }, ticks: { maxRotation: 0, autoSkip: true, autoSkipPadding: 14 }, ...extra }; }

/* ------------------------------------------------------------- shell */
function setPage(p) {
  if (!PAGES[p]) p = 'live';
  S.page = p;
  $$('.nav a').forEach((a) => a.classList.toggle('active', a.dataset.page === p));
  $$('.page').forEach((el) => el.classList.toggle('active', el.id === 'page-' + p));
  $('#page-title').textContent = PAGES[p][0];
  $('#page-sub').textContent = PAGES[p][1];
  $('#clock').style.visibility = ['live', 'forecast', 'robustness'].includes(p) ? 'visible' : 'hidden';
  $('#sidebar').classList.remove('open'); $('#scrim').classList.remove('show');
  renderPage(true);
}
async function renderPage(first = false) {
  try {
    if (S.page === 'live') await renderLive();
    else if (S.page === 'forecast') await renderForecastLab();
    else if (S.page === 'benchmarks') await renderBenchmarks();
    else if (S.page === 'failure') await renderFailure();
    else if (S.page === 'robustness') { if (first && !S.stress) await runStress(); else if (S.stress) drawStress(); }
    else if (S.page === 'data') await renderData();
    else if (S.page === 'gallery') renderGallery();
  } catch (e) {
    console.error(e);
    toast('Error: ' + e.message);
  }
}
function setTime(t, refresh = true) {
  S.time = t;
  $('#clock-input').value = toLocalInput(t);
  if (refresh && ['live', 'forecast'].includes(S.page)) renderPage();
  if (refresh && S.page === 'robustness') runStress();
}
function setStation(id) {
  S.station = id;
  ['#hero-station', '#fc-station', '#st-station'].forEach((s) => { const el = $(s); if (el) el.value = id; });
}

/* =================================================================== LIVE */
async function renderLive() {
  const [net, fc] = await Promise.all([api(`/api/network?time=${encodeURIComponent(S.time)}`),
    api(`/api/forecast?station=${S.station}&time=${encodeURIComponent(S.time)}&history_h=48`)]);
  S.net = net; S.fc = fc;
  const st = net.stations.find((s) => s.id === S.station);
  drawHero(st);
  drawMap(net.stations);
  drawStationGrid(net.stations);
  drawSubIndices(st);
  drawReadings(st);
  drawLiveForecast(fc, st);
}

function drawGauge(aqi, color) {
  const g = $('#gauge');
  const R = 80, cx = 100, cy = 105;
  const frac = Math.min(Math.max((aqi || 0) / 500, 0), 1);
  const pt = (f) => [cx - R * Math.cos(Math.PI * f), cy - R * Math.sin(Math.PI * f)];
  let segs = '';
  let lo = 0;
  for (const c of S.meta.categories) {
    const hi = c.max == null ? 500 : c.max;
    const [x1, y1] = pt(lo / 500); const [x2, y2] = pt(hi / 500);
    segs += `<path d="M${x1} ${y1} A${R} ${R} 0 0 1 ${x2} ${y2}" stroke="${c.color}" stroke-width="14" opacity=".28" fill="none" stroke-linecap="butt"/>`;
    lo = hi;
  }
  const [ex, ey] = pt(frac);
  const [sx, sy] = pt(0);
  const arc = frac > 0 ? `<path d="M${sx} ${sy} A${R} ${R} 0 0 1 ${ex} ${ey}" stroke="${color}" stroke-width="14" fill="none" stroke-linecap="round"/>` : '';
  g.innerHTML = segs + arc + `<circle cx="${ex}" cy="${ey}" r="9" fill="${css('--surface')}" stroke="${color}" stroke-width="4"/>`;
}

function drawHero(st) {
  const sel = $('#hero-station');
  const meta = S.meta.stations.find((s) => s.id === st.id);
  $('#hero-station-role').textContent = meta.role;
  $('#hero').style.setProperty('--hero-color', st.color);
  drawGauge(st.aqi_reference, st.color);
  $('#hero-aqi').textContent = f0(st.aqi_reference);
  $('#hero-cat').textContent = st.category;
  $('#hero-cat').style.color = st.color;
  $('#hero-dom').textContent = st.dominant;
  $('#hero-sensor').textContent = `${f0(st.aqi_sensor)} (raw, before calibration)`;
  $('#hero-peak').innerHTML = `${f0(st.peak_24h.aqi)} <span class="muted">in ${st.peak_24h.hours_ahead} h · ${st.peak_24h.category}</span>`;
  $('#hero-dq').textContent = pct(st.data_quality_24h, 0) + ' valid';
  $('#hero-adv').innerHTML = `<b>${st.category}:</b> ${st.advisory}`;
  const ev = $('#hero-event');
  ev.hidden = !st.event; ev.textContent = st.event ? '⚑ ' + st.event : '';
  if (sel.value !== st.id) sel.value = st.id;
}

function drawMap(stations) {
  const svg = $('#campus-map');
  const grass = css('--surface-3'), road = css('--border-strong'), bld = css('--surface-2'), stroke = css('--border-strong'), txt = css('--text-2');
  const green = document.documentElement.dataset.theme === 'dark' ? '#16301f' : '#e3f1e6';
  let s = `<rect x="0" y="0" width="1000" height="600" rx="14" fill="${grass}"/>`;
  // green belt, roads, buildings (schematic)
  s += `<rect x="40" y="30" width="300" height="190" rx="18" fill="${green}"/>`;
  s += `<ellipse cx="190" cy="125" rx="95" ry="58" fill="none" stroke="${stroke}" stroke-dasharray="6 6"/>`;
  s += `<path d="M0 540 L1000 540" stroke="${road}" stroke-width="26"/><path d="M160 600 L160 260 Q160 230 190 230 L900 230" stroke="${road}" stroke-width="16" fill="none"/>`;
  s += `<path d="M500 230 L500 540" stroke="${road}" stroke-width="12"/><path d="M820 230 L820 540" stroke="${road}" stroke-width="12"/>`;
  s += `<text x="20" y="530" font-size="13" fill="${txt}" font-weight="600">Highway</text>`;
  const blocks = [[400, 260, 200, 110, 'Academic block'], [380, 390, 110, 100, 'Library'], [520, 390, 120, 100, 'Labs'],
    [700, 40, 230, 150, 'Hostels & mess'], [700, 290, 100, 120, 'Workshops'], [860, 290, 110, 160, 'Construction site'],
    [380, 40, 230, 120, 'Admin & auditorium'], [210, 290, 140, 120, 'Canteen']];
  for (const [x, y, w, h, n] of blocks) {
    s += `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="10" fill="${bld}" stroke="${stroke}"/>`;
    s += `<text x="${x + 10}" y="${y + 22}" font-size="12.5" fill="${txt}">${n}</text>`;
  }
  s += `<text x="58" y="56" font-size="12.5" fill="${txt}">Sports complex &amp; green belt</text>`;
  s += `<rect x="60" y="560" width="200" height="0" />`;
  for (const st of stations) {
    const x = st.x * 10, y = st.y * 6;
    const selc = st.id === S.station ? ' sel' : '';
    s += `<g class="station${selc}" data-id="${st.id}" tabindex="0" role="button" aria-label="${st.name}: AQI ${f0(st.aqi_reference)} ${st.category}">
      <title>${st.name} - AQI ${f0(st.aqi_reference)} (${st.category}) · forecast peak ${f0(st.peak_24h.aqi)} in ${st.peak_24h.hours_ahead} h</title>
      ${st.id === S.station ? `<circle cx="${x}" cy="${y}" r="44" fill="${alpha(st.color, 0.18)}"/>` : ''}
      <circle class="ring" cx="${x}" cy="${y}" r="30" fill="${st.color}" stroke="${css('--surface')}" stroke-width="3"/>
      <text x="${x}" y="${y + 6}" text-anchor="middle" font-size="17" font-weight="800" fill="#fff">${f0(st.aqi_reference)}</text>
      <rect x="${x - 70}" y="${y + 36}" width="140" height="24" rx="12" fill="${css('--surface')}" stroke="${stroke}"/>
      <text x="${x}" y="${y + 52}" text-anchor="middle" font-size="12" font-weight="700" fill="${css('--text')}">${st.id}</text></g>`;
  }
  svg.innerHTML = s;
  $$('.station', svg).forEach((g) => {
    const go = () => { setStation(g.dataset.id); renderLive(); };
    g.addEventListener('click', go);
    g.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } });
  });
}

function sparkline(vals, color) {
  const v = vals.filter((x) => x != null);
  if (!v.length) return '';
  const mn = Math.min(...v), mx = Math.max(...v), w = 200, h = 36;
  const pts = vals.map((x, i) => `${(i / (vals.length - 1)) * w},${h - 3 - ((x - mn) / (mx - mn || 1)) * (h - 6)}`).join(' ');
  return `<svg class="spark" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none"><polyline points="${pts}" stroke="${color}" stroke-width="2" fill="none" vector-effect="non-scaling-stroke"/></svg>`;
}
function drawStationGrid(stations) {
  $('#station-grid').innerHTML = stations.map((st) => `
    <div class="st-card${st.id === S.station ? ' sel' : ''}" data-id="${st.id}" tabindex="0" role="button">
      <div class="top"><div><div class="nm">${st.name}</div><div class="rl">${st.role}</div></div>
        <span class="cat" style="background:${st.color}">${st.category}</span></div>
      <div class="aqi">${f0(st.aqi_reference)}</div>
      ${sparkline(st.trend_24h, st.color)}
      <div class="fc">${['h1', 'h6', 'h24'].map((h) => `<span>+${h.slice(1)} h<b style="color:${st.forecast[h].color}">${f0(st.forecast[h].aqi)}</b></span>`).join('')}</div>
    </div>`).join('');
  $$('.st-card').forEach((c) => {
    const go = () => { setStation(c.dataset.id); renderLive(); };
    c.addEventListener('click', go);
    c.addEventListener('keydown', (e) => { if (e.key === 'Enter') go(); });
  });
}
function drawSubIndices(st) {
  const order = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3'];
  const max = Math.max(200, ...Object.values(st.sub_indices).filter((v) => v != null));
  const domName = Object.entries(st.sub_indices).sort((a, b) => b[1] - a[1])[0][0];
  $('#subindex-bars').innerHTML = order.map((p) => {
    const v = st.sub_indices[p];
    const c = catOf(v);
    return `<div class="sib${p === domName ? ' dom' : ''}"><span class="name">${p.replace('2', '₂').replace('3', '₃').replace('PM₂.5', 'PM2.5')}</span>
      <div class="bar"><div class="fill" style="width:${Math.min(100, (v / max) * 100)}%;background:${c.color}"></div></div><b>${f0(v)}</b></div>`;
  }).join('') + `<p class="muted small" style="margin:4px 0 0">Sub-indices from the cleaned low-cost sensor readings. ● marks the dominant pollutant.</p>`;
}
const FLAG = { 0: 'ok', 1: 'missing', 2: 'out_of_range', 3: 'spike', 4: 'stuck' };
const FLAG_TXT = { ok: 'valid', missing: 'missing', out_of_range: 'out of range', spike: 'spike', stuck: 'stuck' };
function drawReadings(st) {
  $('#readings').innerHTML = S.meta.channels.map((ch) => {
    const raw = st.readings[ch.id];
    const fl = FLAG[st.flags[ch.id]];
    const shown = raw == null ? `<span class="muted">-</span> → ${f1(st.cleaned[ch.id])}` : (ch.id === 'co' ? f2(raw) : f1(raw));
    return `<div class="rd"><span>${ch.label}</span><span class="v">${shown} <span class="muted small">${ch.unit}</span></span><span class="badge ${fl}">${FLAG_TXT[fl]}</span></div>`;
  }).join('');
}
function drawLiveForecast(fc, st) {
  const H = fc.history, n = H.time.length;
  const labels = [...H.time, ...fc.future_time].map((t) => tlabel(t));
  const pad = (arr) => [...Array(n).fill(null), ...arr];
  const ens = fc.models.ensemble.forecast;
  const color = mc('ensemble');
  const join = (arr) => { const a = pad(arr); a[n - 1] = H.aqi_reference[n - 1]; return a; };
  chart('live-forecast-chart', {
    type: 'line',
    data: {
      labels,
      datasets: [
        ...bandDs(pad(fc.interval.lo), pad(fc.interval.hi), color),
        lineDs('Reference AQI (observed)', [...H.aqi_reference, ...Array(fc.future_time.length).fill(null)], css('--text')),
        lineDs('Actual outcome (replay)', join(fc.actual), css('--text-3'), { borderDash: [5, 4], borderWidth: 1.6 }),
        lineDs('Hybrid Ensemble forecast', join(ens), color, { borderWidth: 2.8 }),
      ],
    },
    options: {
      interaction: { mode: 'index', intersect: false },
      plugins: { legend: { display: false }, tooltip: { ...tooltipNoHidden, callbacks: { label: (c) => ` ${c.dataset.label}: ${f0(c.raw)}` } },
        aqiBands: { enabled: true }, nowLine: { index: n - 1, label: 'now' } },
      scales: { x: xAxis(), y: yAxis('AQI', { beginAtZero: true }) },
    },
  });
  $('#live-fc-station').textContent = st.name;
  $('#live-fc-legend').innerHTML = `<span><i style="background:${css('--text')}"></i>Observed</span><span><i style="background:${color}"></i>Forecast</span><span><i class="band" style="background:${color}"></i>90% interval</span><span><i style="background:${css('--text-3')}"></i>Actual (replay)</span>`;
  $('#live-horizons').innerHTML = ['h1', 'h6', 'h12', 'h24'].map((h) => {
    const f = st.forecast[h];
    return `<div class="hchip"><span class="sw" style="background:${f.color}"></span><div><div class="hl">+${h.slice(1)} hour${h === 'h1' ? '' : 's'}</div><div class="hv">${f0(f.aqi)}</div><div class="hc">${f.category} · ${f0(f.lo)}–${f0(f.hi)}</div></div></div>`;
  }).join('');
}

/* ========================================================== FORECAST LAB */
function buildModelToggles() {
  $('#fc-models').innerHTML = S.meta.models.map((m) => `<span class="chip${S.fcModels.has(m.id) ? ' on' : ''}" data-id="${m.id}" role="button" tabindex="0"><span class="sw" style="background:${mc(m.id)}"></span>${m.name}</span>`).join('');
  $$('#fc-models .chip').forEach((c) => c.addEventListener('click', () => {
    const id = c.dataset.id;
    S.fcModels.has(id) ? S.fcModels.delete(id) : S.fcModels.add(id);
    c.classList.toggle('on');
    if (S.fcLab) drawForecastLab(S.fcLab);
  }));
}
async function renderForecastLab() {
  const fc = await api(`/api/forecast?station=${S.station}&time=${encodeURIComponent(S.time)}&history_h=72`);
  S.fcLab = fc;
  drawForecastLab(fc);
  renderTimeline();
  initWhatIf(fc);
}
function drawForecastLab(fc) {
  const H = fc.history, n = H.time.length;
  const labels = [...H.time, ...fc.future_time].map((t) => tlabel(t));
  const pad = (arr) => [...Array(n).fill(null), ...arr];
  const ds = [];
  if (S.fcModels.has('ensemble')) ds.push(...bandDs(pad(fc.interval.lo), pad(fc.interval.hi), mc('ensemble')));
  ds.push(lineDs('Reference AQI (history)', [...H.aqi_reference, ...Array(24).fill(null)], css('--text')));
  ds.push(lineDs('Raw sensor AQI', [...H.aqi_sensor, ...Array(24).fill(null)], css('--text-3'), { borderDash: [2, 3], borderWidth: 1.4 }));
  ds.push(lineDs('Actual outcome', pad(fc.actual), css('--text'), { borderDash: [6, 4], borderWidth: 1.8 }));
  for (const m of S.meta.models.map((x) => x.id)) {
    if (!S.fcModels.has(m)) continue;
    ds.push(lineDs(mname(m), pad(fc.models[m].forecast), mc(m), { borderWidth: m === 'ensemble' ? 3 : 1.8, borderDash: ['persistence', 'seasonal_naive'].includes(m) ? [4, 3] : [] }));
  }
  chart('fc-chart', {
    type: 'line', data: { labels, datasets: ds },
    options: {
      interaction: { mode: 'index', intersect: false },
      plugins: { legend: { position: 'bottom', ...legendNoHidden }, tooltip: { ...tooltipNoHidden, callbacks: { label: (c) => ` ${c.dataset.label}: ${f0(c.raw)}` } },
        aqiBands: { enabled: true }, nowLine: { index: n - 1 } },
      scales: { x: xAxis(), y: yAxis('AQI', { beginAtZero: true }) },
    },
  });
  const sum = fc.summary;
  const ens = fc.models.ensemble;
  const best = Object.entries(fc.models).filter(([k]) => MAIN_MODELS.includes(k)).sort((a, b) => a[1].mae - b[1].mae)[0];
  $('#fc-sub').textContent = `${fc.station_name} · forecast issued ${tlabel(fc.origin)} · shaded band = ensemble 90% interval`;
  $('#fc-kpis').innerHTML = [
    kpi('AQI now (reference)', f0(fc.now.aqi_reference), catOf(fc.now.aqi_reference).name),
    kpi('Forecast peak (24 h)', f0(sum.peak), `${sum.category} in ${sum.peak_h} h`),
    kpi('Ensemble error, this window', f1(ens.mae), 'MAE in AQI points'),
    kpi('Best model, this window', mname(best[0]), `MAE ${f1(best[1].mae)}`),
    kpi('Actual peak (24 h)', f0(Math.max(...fc.actual.filter((x) => x != null))), 'what really happened'),
  ].join('');
  const rows = Object.entries(fc.models).sort((a, b) => a[1].mae - b[1].mae);
  $('#fc-errors').innerHTML = `<table><thead><tr><th>Model</th><th class="num">MAE</th><th class="num">+1 h</th><th class="num">+6 h</th><th class="num">+24 h</th><th class="num">Actual +24 h</th></tr></thead><tbody>${
    rows.map(([k, v]) => `<tr class="${k === 'ensemble' ? 'hl' : ''}${['lstm_standard', 'lstm_no_winter'].includes(k) ? ' dim' : ''}"><td><span class="mname"><i style="background:${mc(k)}"></i>${mname(k)}</span></td><td class="num">${f1(v.mae)}</td><td class="num">${f0(v.forecast[0])}</td><td class="num">${f0(v.forecast[5])}</td><td class="num">${f0(v.forecast[23])}</td><td class="num">${f0(fc.actual[23])}</td></tr>`).join('')}</tbody></table>`;
  const L = fc.attention.length;
  chart('fc-attention', {
    type: 'bar',
    data: { labels: fc.attention.map((_, i) => (i === L - 1 ? 'now' : `-${L - 1 - i}h`)), datasets: [{ label: 'Attention weight', data: fc.attention, backgroundColor: mc('bilstm_attn'), borderRadius: 2 }] },
    options: { plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => ` weight ${f3(c.raw)}` } } }, scales: { x: xAxis({ ticks: { maxTicksLimit: 12 } }), y: yAxis('weight') } },
  });
}
function kpi(label, val, sub = '', extraCls = '') {
  return `<div class="kpi"><div class="k-label">${label}</div><div class="k-val ${extraCls}">${val}</div><div class="k-sub">${sub}</div></div>`;
}
async function renderTimeline() {
  const key = 'tl_' + S.station;
  if (!S.cache[key]) S.cache[key] = await api(`/api/timeline?station=${S.station}`);
  const tl = S.cache[key];
  const first = new Date(tl.dates[0] + 'T00:00');
  const offset = (first.getDay() + 6) % 7; // Monday-first rows
  const cur = S.time.slice(0, 10);
  let cells = Array(offset).fill('<div></div>').join('');
  cells += tl.dates.map((d, i) => {
    const c = catOf(tl.mean[i]);
    return `<div class="d${tl.event[i] ? ' ev' : ''}${d === cur ? ' sel' : ''}" data-d="${d}" data-tip="${d} · mean AQI ${f0(tl.mean[i])} (max ${f0(tl.max[i])}) ${tl.event[i] ? '· ' + tl.event[i] : ''}" style="background:${c.color}"></div>`;
  }).join('');
  const el = $('#fc-timeline');
  el.innerHTML = cells;
  $$('.d', el).forEach((d) => {
    d.addEventListener('click', () => setTime(`${d.dataset.d} ${S.time.slice(11)}`));
    tipOn(d, d.dataset.tip);
  });
}
function tipOn(el, text) {
  const tip = $('#tip');
  el.addEventListener('mouseenter', () => { tip.textContent = text; tip.hidden = false; });
  el.addEventListener('mousemove', (e) => { tip.style.left = e.clientX + 12 + 'px'; tip.style.top = e.clientY + 12 + 'px'; });
  el.addEventListener('mouseleave', () => { tip.hidden = true; });
}

/* what-if */
const WI = [
  ['pm25', 'PM2.5', 0, 400, 1], ['pm10', 'PM10', 0, 600, 1], ['no2', 'NO₂', 0, 300, 1], ['so2', 'SO₂', 0, 200, 1],
  ['co', 'CO', 0, 10, 0.05], ['o3', 'O₃', 0, 250, 1], ['temperature', 'Temperature', 15, 45, 0.5],
  ['humidity', 'Humidity', 20, 100, 1], ['wind_speed', 'Wind speed', 0, 15, 0.1], ['rainfall', 'Rainfall', 0, 30, 0.2],
];
function initWhatIf(fc) {
  const net = S.net && S.net.time === fc.origin ? S.net.stations.find((s) => s.id === fc.station) : null;
  const base = { ...(net ? net.cleaned : {}), ...fc.now.readings };
  S.wiBase = base; S.wiValues = { ...base };
  $('#wi-sliders').innerHTML = WI.map(([id, label, mn, mx, step]) => {
    const unit = S.meta.channels.find((c) => c.id === id).unit;
    const v = base[id] ?? mn;
    return `<div class="slider"><div class="sl-head"><span>${label}</span><b id="wi-v-${id}">${(+v).toFixed(step < 1 ? 1 : 0)} ${unit}</b></div>
      <input type="range" id="wi-${id}" min="${mn}" max="${mx}" step="${step}" value="${v}"></div>`;
  }).join('');
  WI.forEach(([id, , , , step]) => {
    const el = $('#wi-' + id);
    el.addEventListener('input', () => {
      S.wiValues[id] = +el.value;
      const b = $('#wi-v-' + id);
      b.textContent = `${(+el.value).toFixed(step < 1 ? (step < 0.1 ? 2 : 1) : 0)} ${S.meta.channels.find((c) => c.id === id).unit}`;
      b.classList.toggle('changed', Math.abs(+el.value - (S.wiBase[id] ?? 0)) > 1e-9);
    });
  });
  $('#wi-now').innerHTML = '<div class="tile"><span>Move sliders, then run</span><b>--</b></div>';
  chart('wi-chart', { type: 'line', data: { labels: fc.future_time.map((t) => tlabel(t)), datasets: [lineDs('Baseline ensemble forecast', fc.models.ensemble.forecast, mc('ensemble'))] },
    options: { plugins: { aqiBands: { enabled: true } }, scales: { x: xAxis(), y: yAxis('AQI', { beginAtZero: true }) } } });
}
async function runWhatIf() {
  const body = { station: S.station, time: S.time, hours: +$('#wi-hours').value };
  let changed = 0;
  for (const [id] of WI) {
    if (Math.abs((S.wiValues[id] ?? 0) - (S.wiBase[id] ?? 0)) > 1e-9) { body[id] = S.wiValues[id]; changed++; }
  }
  if (!changed) { toast('Move at least one slider first.'); return; }
  const btn = $('#wi-run'); btn.disabled = true;
  try {
    const r = await api('/api/whatif', body);
    const b = r.baseline.ensemble, s = r.scenario.ensemble;
    const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
    $('#wi-now').innerHTML = `
      <div class="tile"><span>Scenario AQI now (CPCB)</span><b style="color:${r.scenario_now.color}">${f0(r.scenario_now.aqi)} · ${r.scenario_now.category}</b></div>
      <div class="tile"><span>24 h mean: baseline → scenario</span><b>${f0(mean(b))} → ${f0(mean(s))}</b></div>
      <div class="tile"><span>24 h peak: baseline → scenario</span><b>${f0(Math.max(...b))} → ${f0(Math.max(...s))}</b></div>`;
    chart('wi-chart', {
      type: 'line',
      data: { labels: r.future_time.map((t) => tlabel(t)), datasets: [
        ...bandDs(r.interval.lo, r.interval.hi, mc('ensemble')),
        lineDs('Baseline ensemble', b, css('--text-3'), { borderDash: [5, 4] }),
        lineDs('Scenario - Hybrid Ensemble', s, mc('ensemble'), { borderWidth: 3 }),
        lineDs('Scenario - LSTM', r.scenario.lstm, mc('lstm'), { borderWidth: 1.4 }),
        lineDs('Scenario - Transformer', r.scenario.transformer, mc('transformer'), { borderWidth: 1.4 }),
      ] },
      options: { interaction: { mode: 'index', intersect: false }, plugins: { legend: { position: 'bottom', ...legendNoHidden }, tooltip: tooltipNoHidden, aqiBands: { enabled: true } },
        scales: { x: xAxis(), y: yAxis('AQI', { beginAtZero: true }) } },
    });
  } catch (e) { toast('What-if failed: ' + e.message); } finally { btn.disabled = false; }
}

/* ============================================================ BENCHMARKS */
async function getMetrics() { if (!S.cache.metrics) S.cache.metrics = await api('/api/metrics'); return S.cache.metrics; }
async function renderBenchmarks() {
  const M = await getMetrics();
  const e = M.models.ensemble;
  const p = M.models.persistence;
  const bestH1 = MAIN_MODELS.reduce((a, k) => (M.models[k].at.h1.MAE < M.models[a].at.h1.MAE ? k : a), 'ensemble');
  $('#bm-sub').textContent = `${M.meta.windows.test.toLocaleString()} forecast windows × 24 horizons · trained on ${M.meta.train_period} · tested on ${M.meta.test_period}`;
  $('#bm-kpis').innerHTML = [
    kpi('1 h ahead · MAE', f1(e.at.h1.MAE), `R² ${f3(e.at.h1.R2)} · category acc. ${pct(e.at.h1.CatAcc)}`),
    kpi('6 h ahead · MAE', f1(e.at.h6.MAE), `R² ${f3(e.at.h6.R2)} · category acc. ${pct(e.at.h6.CatAcc)}`),
    kpi('24 h ahead · MAE', f1(e.at.h24.MAE), `R² ${f3(e.at.h24.R2)} · category acc. ${pct(e.at.h24.CatAcc)}`),
    kpi('Mean of 1–24 h', f1(e.overall.MAE), `RMSE ${f1(e.overall.RMSE)} · R² ${f3(e.overall.R2)}`),
    kpi('Error reduction vs persistence', pct((1 - e.overall.MAE / p.overall.MAE) * 100, 0), 'MAE, all horizons', 'down-good'),
    kpi('90% interval coverage', pct(M.ensemble.coverage_overall.coverage), `mean width ${f0(M.ensemble.coverage_overall.mean_width)} AQI`),
  ].join('');
  drawLeaderboard(M);
  drawHorizon(M);
  drawConfusion(M);
  const stModels = ['persistence', 'lightgbm', 'lstm', 'ensemble'];
  chart('bm-station', {
    type: 'bar',
    data: { labels: S.meta.stations.map((s) => s.name), datasets: stModels.map((m) => ({ label: mname(m), data: S.meta.stations.map((s) => M.models[m].per_station[s.id].MAE), backgroundColor: mc(m), borderColor: css('--surface'), borderWidth: 1 })) },
    options: { plugins: { legend: { position: 'bottom' }, tooltip: { callbacks: { label: (c) => ` ${c.dataset.label}: ${f1(c.raw)}` } } }, scales: { x: xAxis(), y: yAxis('MAE (AQI)', { beginAtZero: true }) } },
  });
  const hist = M.training_history;
  const tm = ['lstm', 'bilstm_attn', 'transformer', 'lstm_standard'].filter((k) => hist[k]);
  const maxE = Math.max(...tm.map((k) => hist[k].val_mae.length));
  chart('bm-training', {
    type: 'line',
    data: { labels: Array.from({ length: maxE }, (_, i) => i + 1), datasets: tm.map((k) => lineDs(mname(k), hist[k].val_mae, mc(k), { pointRadius: 2, borderDash: k === 'lstm_standard' ? [4, 3] : [] })) },
    options: { interaction: { mode: 'index', intersect: false }, plugins: { legend: { position: 'bottom' } }, scales: { x: xAxis({ title: { display: true, text: 'epoch' } }), y: yAxis('val. MAE') } },
  });
  const hs = Array.from({ length: 24 }, (_, i) => i + 1);
  chart('bm-coverage', {
    type: 'line',
    data: { labels: hs, datasets: [
      lineDs('Empirical coverage (2025)', M.ensemble.coverage_by_horizon, mc('ensemble'), { pointRadius: 2, borderWidth: 2.6 }),
      lineDs('Target 90%', hs.map(() => (1 - M.ensemble.conformal_alpha) * 100), css('--text-3'), { borderDash: [5, 4], borderWidth: 1.4 })] },
    options: { interaction: { mode: 'index', intersect: false }, plugins: { legend: { position: 'bottom' }, tooltip: { callbacks: { afterBody: (it) => `mean width ${f0(M.ensemble.width_by_horizon[it[0].dataIndex])} AQI` } } },
      scales: { x: xAxis({ title: { display: true, text: 'hours ahead' } }), y: yAxis('coverage %', { suggestedMin: 75, suggestedMax: 100 }) } },
  });
  const W = M.ensemble.weights_by_horizon;
  chart('bm-weights', {
    type: 'bar',
    data: { labels: hs, datasets: M.ensemble.members.map((m, j) => ({ label: mname(m), data: W.map((w) => w[j] * 100), backgroundColor: mc(m), borderColor: css('--surface'), borderWidth: 1, borderRadius: 0 })) },
    options: { plugins: { legend: { position: 'bottom' }, tooltip: { mode: 'index', callbacks: { label: (c) => ` ${c.dataset.label}: ${f1(c.raw)}%` } } },
      scales: { x: { stacked: true, grid: { display: false }, title: { display: true, text: 'hours ahead' } }, y: { stacked: true, max: 100, title: { display: true, text: 'weight %' }, grid: { color: css('--grid') } } } },
  });
  const fi = M.feature_importance_lightgbm.slice(0, 12);
  chart('bm-importance', {
    type: 'bar',
    data: { labels: fi.map((f) => f.feature), datasets: [{ label: 'gain %', data: fi.map((f) => f.gain), backgroundColor: mc('lightgbm') }] },
    options: { indexAxis: 'y', plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => ` ${f1(c.raw)}% of split gain` } } }, scales: { x: yAxis('% of gain'), y: { grid: { display: false }, ticks: { font: { family: css('--mono'), size: 11 } } } } },
  });
}
function drawLeaderboard(M) {
  const scope = S.bmScope;
  const get = (k) => (scope === 'overall' ? M.models[k].overall : M.models[k].at[scope]);
  const keys = Object.keys(M.models);
  const main = keys.filter((k) => MAIN_MODELS.includes(k)).sort((a, b) => get(a).MAE - get(b).MAE);
  const abl = keys.filter((k) => !MAIN_MODELS.includes(k));
  const cols = [['MAE', 'MAE', 1, f2], ['RMSE', 'RMSE', 1, f2], ['R2', 'R²', -1, f3], ['MAPE', 'MAPE %', 1, f1], ['CatAcc', 'Category acc. %', -1, f1], ['Within10', '±10% acc.', -1, f1], ['Bias', 'Bias', 0, f2]];
  const best = {};
  for (const [c, , dir] of cols) {
    if (!dir) continue;
    const vals = main.map((k) => get(k)[c]);
    best[c] = dir > 0 ? Math.min(...vals) : Math.max(...vals);
  }
  const row = (k, dim) => {
    const m = get(k), info = M.models[k];
    return `<tr class="${k === 'ensemble' ? 'hl' : ''}${dim ? ' dim' : ''}"><td><span class="mname"><i style="background:${mc(k)}"></i>${info.display}</span> <span class="fam">${info.family}</span></td>${
      cols.map(([c, , , fmt]) => `<td class="num${!dim && best[c] === m[c] ? ' best' : ''}">${fmt(m[c])}</td>`).join('')}<td class="num">${info.n_params ? (info.n_params / 1000).toFixed(0) + 'k' : '-'}</td><td class="num">${info.train_time_s ? f0(info.train_time_s) + ' s' : '-'}</td></tr>`;
  };
  $('#bm-table').innerHTML = `<table><thead><tr><th>Model</th>${cols.map(([, l]) => `<th class="num">${l}</th>`).join('')}<th class="num">Params</th><th class="num">Train time</th></tr></thead>
    <tbody>${main.map((k) => row(k, false)).join('')}<tr><td colspan="10" class="muted small" style="padding-top:14px">Ablations (not part of the ensemble)</td></tr>${abl.map((k) => row(k, true)).join('')}</tbody></table>`;
}
function drawHorizon(M) {
  const met = S.bmMetric;
  const hs = Array.from({ length: 24 }, (_, i) => i + 1);
  const ds = MAIN_MODELS.filter((k) => !(met === 'skill' && k === 'persistence')).map((k) => {
    const data = met === 'skill' ? M.models[k].skill_vs_persistence.map((v) => v * 100) : M.models[k].by_horizon[met];
    return lineDs(mname(k), data, mc(k), { borderWidth: k === 'ensemble' ? 3.2 : 1.8, borderDash: ['persistence', 'seasonal_naive'].includes(k) ? [5, 4] : [] });
  });
  const ttl = { MAE: 'MAE (AQI)', RMSE: 'RMSE (AQI)', R2: 'R²', CatAcc: 'category accuracy %', skill: 'RMSE skill vs persistence %' }[met];
  chart('bm-horizon', { type: 'line', data: { labels: hs, datasets: ds },
    options: { interaction: { mode: 'index', intersect: false }, plugins: { legend: { position: 'right' }, tooltip: { itemSort: (a, b) => b.raw - a.raw, callbacks: { title: (i) => `${i[0].label} h ahead`, label: (c) => ` ${c.dataset.label}: ${met === 'R2' ? f3(c.raw) : f1(c.raw)}` } } },
      scales: { x: xAxis({ title: { display: true, text: 'forecast horizon (hours ahead)' } }), y: yAxis(ttl) } } });
}
function drawConfusion(M) {
  const cm = M.confusion[S.bmCm], cats = M.category_names;
  const keep = cats.map((_, i) => cm[i].reduce((a, b) => a + b, 0) + cm.reduce((a, r) => a + r[i], 0) > 0);
  const idx = cats.map((_, i) => i).filter((i) => keep[i]);
  const total = idx.reduce((a, i) => a + idx.reduce((b, j) => b + cm[i][j], 0), 0);
  const diag = idx.reduce((a, i) => a + cm[i][i], 0);
  const acc = css('--m-ensemble');
  let h = `<table><thead><tr><th></th>${idx.map((j) => `<th>${cats[j]}</th>`).join('')}<th>n</th></tr></thead><tbody>`;
  for (const i of idx) {
    const rs = idx.reduce((a, j) => a + cm[i][j], 0) || 1;
    h += `<tr><th style="text-align:right">${cats[i]}</th>${idx.map((j) => {
      const p = (cm[i][j] / rs) * 100;
      return `<td style="background:${alpha(acc, Math.min(0.9, p / 100))};color:${p > 55 ? '#fff' : css('--text')}" title="${cm[i][j].toLocaleString()} windows">${p >= 0.5 ? p.toFixed(0) + '%' : ''}</td>`;
    }).join('')}<td class="muted">${rs.toLocaleString()}</td></tr>`;
  }
  h += `</tbody></table><div class="axis">rows = actual category · columns = predicted · overall accuracy <b>${((diag / total) * 100).toFixed(1)}%</b></div>`;
  $('#bm-confusion').innerHTML = h;
}

/* ========================================================= FAILURE MODES */
async function renderFailure() {
  if (!S.cache.fm) S.cache.fm = await api('/api/failure-modes');
  const R = S.cache.fm;
  $('#fm-meta').textContent = `Stress tests use ${R.meta.stress_windows.toLocaleString()} windows (every ${R.meta.stride_h}th hour of ${R.meta.test_year}).`;
  $('#fm-taxonomy').innerHTML = R.taxonomy.map((t) => `<div class="tx"><div class="tx-top"><h4>${t.mode}</h4><span class="tag">${t.category}</span></div><p>${t.evidence}</p><p class="mit"><b>Mitigation:</b> ${t.mitigation}</p></div>`).join('');
  const plotModels = ['ensemble', 'lstm', 'lstm_standard', 'transformer', 'lightgbm', 'persistence'];
  const stressLines = (id, x, runs, xlabel, models = plotModels) => chart(id, {
    type: 'line',
    data: { labels: x, datasets: models.filter((m) => runs[0][m]).map((m) => lineDs(mname(m), runs.map((r) => r[m].MAE), mc(m), { pointRadius: 3, borderWidth: m === 'ensemble' ? 3 : 1.8, borderDash: ['lstm_standard', 'persistence'].includes(m) ? [5, 4] : [], tension: 0.2 })) },
    options: { interaction: { mode: 'index', intersect: false }, plugins: { legend: { position: 'bottom' }, tooltip: { itemSort: (a, b) => a.raw - b.raw, callbacks: { label: (c) => ` ${c.dataset.label}: MAE ${f1(c.raw)}` } } },
      scales: { x: xAxis({ title: { display: true, text: xlabel } }), y: yAxis('MAE (AQI, 1–24 h)') } },
  });
  const rel = (runs, m, i) => ((runs[i][m].MAE / runs[0][m].MAE - 1) * 100);
  const nz = R.noise;
  stressLines('fm-noise', nz.levels_pct.map((v) => v + '%'), nz.runs, 'noise added to each reading');
  const i20 = nz.levels_pct.indexOf(20);
  $('#fm-noise-note').innerHTML = `At 20% noise the robust-trained LSTM degrades by <b>${f0(rel(nz.runs, 'lstm', i20))}%</b> vs <b>${f0(rel(nz.runs, 'lstm_standard', i20))}%</b> for the same LSTM trained without augmentation; the ensemble by ${f0(rel(nz.runs, 'ensemble', i20))}%.`;
  const sp = R.spikes;
  chart('fm-spikes', {
    type: 'line',
    data: { labels: sp.rates_pct.map((v) => v + '%'), datasets: [
      lineDs('Ensemble - with QC', sp.qc_on.map((r) => r.ensemble.MAE), mc('ensemble'), { pointRadius: 3, borderWidth: 3 }),
      lineDs('Ensemble - QC disabled', sp.qc_off.map((r) => r.ensemble.MAE), mc('ensemble'), { pointRadius: 3, borderDash: [5, 4] }),
      lineDs('LightGBM - with QC', sp.qc_on.map((r) => r.lightgbm.MAE), mc('lightgbm'), { pointRadius: 3 }),
      lineDs('LightGBM - QC disabled', sp.qc_off.map((r) => r.lightgbm.MAE), mc('lightgbm'), { pointRadius: 3, borderDash: [5, 4] })] },
    options: { interaction: { mode: 'index', intersect: false }, plugins: { legend: { position: 'bottom' } }, scales: { x: xAxis({ title: { display: true, text: 'share of readings with a spike' } }), y: yAxis('MAE (AQI, 1–24 h)') } },
  });
  const last = sp.rates_pct.length - 1;
  $('#fm-spikes-note').innerHTML = `At ${sp.rates_pct[last]}% spikes the QC stage keeps ensemble MAE at <b>${f1(sp.qc_on[last].ensemble.MAE)}</b> instead of <b>${f1(sp.qc_off[last].ensemble.MAE)}</b>.`;
  drawMissing(R);
  const og = R.outage;
  stressLines('fm-outage', og.hours.map((h) => h + ' h'), og.runs, 'hours of data lost before the forecast');
  const i24 = og.hours.indexOf(24);
  $('#fm-outage-note').innerHTML = `A 24 h outage raises ensemble MAE from <b>${f1(og.runs[0].ensemble.MAE)}</b> to <b>${f1(og.runs[i24].ensemble.MAE)}</b>. The model falls back towards climatology rather than failing.`;
  const dr = R.drift;
  stressLines('fm-drift', dr.gain_error_pct.map((v) => '+' + v + '%'), dr.runs, 'PM sensor gain error');
  const i30 = dr.gain_error_pct.indexOf(30);
  $('#fm-drift-note').innerHTML = `A +30% uncalibrated gain error raises ensemble MAE by <b>${f0(rel(dr.runs, 'ensemble', i30))}%</b> - regular co-location calibration is essential.`;
  const Hm = R.humidity;
  chart('fm-humidity', {
    type: 'bar',
    data: { labels: Hm.bins, datasets: [
      { label: 'Raw low-cost sensor AQI (now)', data: Hm.raw_sensor_mae, backgroundColor: mc('persistence') },
      { label: 'Hybrid Ensemble (1 h ahead)', data: Hm.model_h1_mae, backgroundColor: mc('ensemble') }] },
    options: { plugins: { legend: { position: 'bottom' }, tooltip: { callbacks: { afterBody: (it) => `sensor/reference PM2.5 = ${f2(Hm.pm25_sensor_ratio[it[0].dataIndex])} · n=${Hm.n[it[0].dataIndex].toLocaleString()}` } } },
      scales: { x: xAxis({ title: { display: true, text: 'relative humidity' } }), y: yAxis('MAE vs reference AQI', { beginAtZero: true }) } },
  });
  $('#fm-humidity-note').innerHTML = `Optical PM sensors over-read in humid air (median sensor/reference ratio <b>${f2(Hm.pm25_sensor_ratio[0])}</b> → <b>${f2(Hm.pm25_sensor_ratio[Hm.pm25_sensor_ratio.length - 1])}</b>). Because humidity is a model input, the forecast error stays flat.`;
  drawSeason(R);
  const E = R.extremes;
  const cats = Object.keys(E.by_category);
  chart('fm-category', {
    type: 'bar',
    data: { labels: cats, datasets: ['persistence', 'lightgbm', 'lstm', 'ensemble'].map((m) => ({ label: mname(m), data: cats.map((c) => E.by_category[c][m].Bias), backgroundColor: mc(m) })) },
    options: { plugins: { legend: { position: 'bottom' }, tooltip: { callbacks: { label: (c) => ` ${c.dataset.label}: bias ${f1(c.raw)}`, afterBody: (it) => `n = ${E.by_category[cats[it[0].dataIndex]].n.toLocaleString()} windows` } } }, scales: { x: xAxis(), y: yAxis('mean bias (pred − actual)') } },
  });
  const evs = Object.keys(E.by_event);
  chart('fm-events', {
    type: 'bar',
    data: { labels: evs, datasets: [
      { label: '% of test windows', data: evs.map((e) => E.by_event[e].share_windows_pct), backgroundColor: mc('persistence') },
      { label: '% of ensemble squared error', data: evs.map((e) => E.by_event[e].ensemble.share_sse_pct), backgroundColor: mc('ensemble') }] },
    options: { indexAxis: 'y', plugins: { legend: { position: 'bottom' }, tooltip: { callbacks: { label: (c) => ` ${c.dataset.label}: ${f1(c.raw)}%`, afterBody: (it) => `ensemble MAE ${f1(E.by_event[evs[it[0].dataIndex]].ensemble.MAE)} · mean AQI ${f0(E.by_event[evs[it[0].dataIndex]].mean_aqi)}` } } },
      scales: { x: yAxis('% share', { beginAtZero: true }), y: { grid: { display: false } } } },
  });
  $('#fm-worst').innerHTML = R.worst_cases.slice(0, 8).map((c, i) => `<div class="wc"><div class="wc-head"><b>${stName(c.station)}</b><span class="muted">${tlabel(c.origin)} 2025</span></div>
    <div class="wc-cause">${c.cause}</div><div class="chart-box"><canvas id="wc-${i}"></canvas></div>
    <div class="wc-meta"><span>MAE ${f1(c.mae)}</span><span>bias ${f1(c.bias)}</span><span>episode: ${c.event}</span><span>missing ${f0(c.missing_in_window_pct)}%</span></div></div>`).join('');
  R.worst_cases.slice(0, 8).forEach((c, i) => chart('wc-' + i, {
    type: 'line',
    data: { labels: c.actual.map((_, h) => '+' + (h + 1)), datasets: [...bandDs(c.lo, c.hi, mc('ensemble')), lineDs('Actual', c.actual, css('--text')), lineDs('Forecast', c.pred, mc('ensemble'), { borderWidth: 2.4 })] },
    options: { animation: false, plugins: { legend: { display: false }, tooltip: { ...tooltipNoHidden, mode: 'index', intersect: false } }, scales: { x: { display: false }, y: { grid: { color: css('--grid') }, ticks: { maxTicksLimit: 4 } } } },
  }));
}
function drawMissing(R) {
  const ms = R.missing;
  const x = ms.rates_pct.map((v) => v + '%');
  let ds;
  if (S.fmMiss === 'models') {
    ds = ['ensemble', 'lstm', 'lstm_standard', 'transformer', 'lightgbm', 'persistence'].map((m) => lineDs(mname(m), ms.decay_clim.map((r) => r[m].MAE), mc(m), { pointRadius: 3, borderWidth: m === 'ensemble' ? 3 : 1.8, borderDash: ['lstm_standard', 'persistence'].includes(m) ? [5, 4] : [] }));
  } else {
    const st = { decay_clim: [[], 'Decay-to-climatology (ours)'], ffill: [[5, 4], 'Forward fill'], linear: [[2, 3], 'Linear interp. (non-causal)'] };
    ds = Object.entries(st).map(([k, [dash, lab]]) => lineDs(lab, ms[k].map((r) => r.ensemble.MAE), mc('ensemble'), { pointRadius: 3, borderDash: dash, borderWidth: k === 'decay_clim' ? 3 : 2 }));
  }
  chart('fm-missing', { type: 'line', data: { labels: x, datasets: ds },
    options: { interaction: { mode: 'index', intersect: false }, plugins: { legend: { position: 'bottom' }, tooltip: { callbacks: { label: (c) => ` ${c.dataset.label}: MAE ${f1(c.raw)}` } } }, scales: { x: xAxis({ title: { display: true, text: 'random packet loss' } }), y: yAxis('MAE (AQI, 1–24 h)') } } });
  const i = ms.rates_pct.indexOf(30);
  $('#fm-missing-note').innerHTML = `30% packet loss: ensemble MAE <b>${f1(ms.decay_clim[i].ensemble.MAE)}</b> with decay-to-climatology vs ${f1(ms.ffill[i].ensemble.MAE)} forward-fill (clean ${f1(ms.decay_clim[0].ensemble.MAE)}).`;
}
function drawSeason(R) {
  const SE = R.seasonal;
  const models = ['persistence', 'lightgbm', 'lstm', 'ensemble', 'lstm_no_winter'];
  if (S.fmSeason === 'season') {
    chart('fm-season', { type: 'bar',
      data: { labels: SE.seasons, datasets: models.map((m) => ({ label: mname(m), data: SE.seasons.map((s) => SE.by_season[s][m].MAE), backgroundColor: mc(m), borderColor: css('--surface'), borderWidth: 1 })) },
      options: { plugins: { legend: { position: 'bottom' }, tooltip: { callbacks: { label: (c) => ` ${c.dataset.label}: MAE ${f1(c.raw)}`, afterBody: (it) => `season mean AQI ${f0(SE.by_season[SE.seasons[it[0].dataIndex]]._mean_aqi)} · interval coverage ${pct(SE.coverage_by_season[SE.seasons[it[0].dataIndex]].coverage)}` } } },
        scales: { x: xAxis(), y: yAxis('MAE (AQI, 1–24 h)', { beginAtZero: true }) } } });
  } else {
    chart('fm-season', { type: 'line',
      data: { labels: MONTHS, datasets: models.map((m) => lineDs(mname(m), SE.monthly_mae[m], mc(m), { pointRadius: 3, borderWidth: m === 'ensemble' ? 3 : 1.8, borderDash: m === 'persistence' ? [5, 4] : [] })) },
      options: { interaction: { mode: 'index', intersect: false }, plugins: { legend: { position: 'bottom' } }, scales: { x: xAxis(), y: yAxis('MAE (AQI, 1–24 h)', { beginAtZero: true }) } } });
  }
  const w = SE.by_season['Winter (Jan-Feb)'];
  const bestS = SE.seasons.reduce((a, s) => (SE.by_season[s].ensemble.MAE < SE.by_season[a].ensemble.MAE ? s : a), SE.seasons[0]);
  $('#fm-season-note').innerHTML = `Winter is hardest (ensemble MAE <b>${f1(w.ensemble.MAE)}</b>, mean AQI ${f0(w._mean_aqi)}); ${bestS} is easiest (${f1(SE.by_season[bestS].ensemble.MAE)}). An LSTM trained without Dec–Feb data reaches <b>${f1(w.lstm_no_winter.MAE)}</b> in winter vs ${f1(w.lstm.MAE)} for the full-year LSTM - seasonal coverage of training data matters.`;
}

/* ======================================================== ROBUSTNESS LAB */
const ST_SLIDERS = [['noise_pct', 'Sensor noise', 0, 60, 1, '%'], ['missing_pct', 'Random packet loss', 0, 80, 1, '%'], ['spike_pct', 'Spike rate', 0, 20, 0.5, '%'],
  ['outage_h', 'Outage before forecast', 0, 48, 1, ' h'], ['drift_pct', 'PM calibration drift', -30, 80, 1, '%']];
const PRESETS = {
  'Clean': {}, 'Noisy cheap sensor': { noise_pct: 25 }, 'Wi-Fi dropouts': { missing_pct: 40 }, 'Power cut (24 h)': { outage_h: 24 },
  'Glitchy sensor, no QC': { spike_pct: 8, qc: false }, 'Uncalibrated 6 months': { drift_pct: 35 },
  'Worst day': { noise_pct: 20, missing_pct: 30, spike_pct: 5, outage_h: 6, drift_pct: 20 },
};
function buildStressControls() {
  $('#st-sliders').innerHTML = ST_SLIDERS.map(([id, label, mn, mx, step, unit]) => `<div class="slider" style="margin-bottom:8px"><div class="sl-head"><span>${label}</span><b id="sv-${id}">0${unit}</b></div><input type="range" id="s-${id}" min="${mn}" max="${mx}" step="${step}" value="0"></div>`).join('');
  ST_SLIDERS.forEach(([id, , , , , unit]) => $('#s-' + id).addEventListener('input', (e) => { $('#sv-' + id).textContent = e.target.value + unit; }));
  $('#st-presets').innerHTML = Object.keys(PRESETS).map((p) => `<button data-p="${p}">${p}</button>`).join('');
  $$('#st-presets button').forEach((b) => b.addEventListener('click', () => {
    const p = PRESETS[b.dataset.p];
    ST_SLIDERS.forEach(([id, , , , , unit]) => { const v = p[id] || 0; $('#s-' + id).value = v; $('#sv-' + id).textContent = v + unit; });
    $('#st-qc').checked = p.qc !== false;
    runStress();
  }));
  $('#st-model').innerHTML = ['ensemble', 'lstm', 'lstm_standard', 'lightgbm', 'persistence'].map((m) => `<button data-v="${m}" class="${m === S.stModel ? 'on' : ''}">${mname(m)}</button>`).join('');
  segBind('#st-model', (v) => { S.stModel = v; drawStress(); });
}
async function runStress() {
  const body = { station: S.station, time: S.time, impute_method: $('#st-impute').value, use_qc: $('#st-qc').checked };
  ST_SLIDERS.forEach(([id]) => { body[id] = +$('#s-' + id).value; });
  const btn = $('#st-run'); btn.disabled = true; btn.textContent = 'Running…';
  $('.stress-out').classList.add('loading');
  try {
    S.stress = await api('/api/stress', body);
    drawStress();
  } catch (e) { toast('Stress test failed: ' + e.message); } finally {
    btn.disabled = false; btn.textContent = 'Run stress test'; $('.stress-out').classList.remove('loading');
  }
}
function drawStress() {
  const r = S.stress;
  if (!r) return;
  const M = r.models;
  $('#st-kpis').innerHTML = [
    kpi('Ensemble forecast shift', f1(M.ensemble.mean_shift), 'mean |stressed − clean| AQI'),
    kpi('Robust LSTM shift', f1(M.lstm.mean_shift), 'trained with fault augmentation'),
    kpi('Standard LSTM shift', f1(M.lstm_standard.mean_shift), 'same network, no augmentation'),
    kpi('Ensemble MAE vs actual', `${f1(M.ensemble.mae_clean)} → ${f1(M.ensemble.mae_stressed)}`, 'clean → stressed'),
    kpi('Pipeline rejected', pct(r.pipeline_report.rejected_spike_pct + r.pipeline_report.rejected_stuck_pct + r.pipeline_report.rejected_range_pct), `${pct(r.pipeline_report.missing_pct)} missing in window`),
  ].join('');
  const I = r.inputs;
  chart('st-input', {
    type: 'line',
    data: { labels: I.time.map((t) => tlabel(t)), datasets: [
      lineDs('Reference PM2.5', I.pm25_reference, css('--text'), { borderWidth: 1.8 }),
      lineDs('Low-cost sensor (as recorded)', I.pm25_true_sensor, css('--text-3'), { borderWidth: 1.4, borderDash: [3, 3], spanGaps: false }),
      lineDs('Corrupted stream', I.pm25_corrupted, mc('lstm_no_winter'), { borderWidth: 1.4, spanGaps: false, pointRadius: 1.5 }),
      lineDs('After QC + imputation (model input)', I.pm25_after_pipeline, mc('ensemble'), { borderWidth: 2.4 })] },
    options: { interaction: { mode: 'index', intersect: false }, plugins: { legend: { position: 'bottom' }, tooltip: { callbacks: { label: (c) => ` ${c.dataset.label}: ${c.raw == null ? 'missing' : f1(c.raw)}` } } }, scales: { x: xAxis(), y: yAxis('µg/m³', { beginAtZero: true }) } },
  });
  const m = M[S.stModel];
  const ds = [lineDs('Actual AQI', r.actual, css('--text'), { borderDash: [6, 4] }), lineDs(`${m.name} - clean input`, m.clean, css('--text-3'), { borderWidth: 2 }), lineDs(`${m.name} - stressed input`, m.stressed, mc(S.stModel), { borderWidth: 3 })];
  if (S.stModel === 'ensemble') ds.unshift(...bandDs(r.stressed_interval.lo, r.stressed_interval.hi, mc('ensemble'), '90% interval (stressed)'));
  chart('st-forecast', { type: 'line', data: { labels: r.future_time.map((t) => tlabel(t)), datasets: ds },
    options: { interaction: { mode: 'index', intersect: false }, plugins: { legend: { position: 'bottom', ...legendNoHidden }, tooltip: { ...tooltipNoHidden, callbacks: { label: (c) => ` ${c.dataset.label}: ${f0(c.raw)}` } }, aqiBands: { enabled: true } },
      scales: { x: xAxis(), y: yAxis('AQI', { beginAtZero: true }) } } });
  $('#st-table').innerHTML = `<table><thead><tr><th>Model</th><th class="num">Mean shift</th><th class="num">MAE clean</th><th class="num">MAE stressed</th><th class="num">Change</th></tr></thead><tbody>${
    Object.entries(M).map(([k, v]) => {
      const ch = v.mae_stressed - v.mae_clean;
      return `<tr class="${k === 'ensemble' ? 'hl' : ''}"><td><span class="mname"><i style="background:${mc(k)}"></i>${v.name}</span></td><td class="num">${f1(v.mean_shift)}</td><td class="num">${f1(v.mae_clean)}</td><td class="num">${f1(v.mae_stressed)}</td><td class="num ${ch > 0.05 ? 'up-bad' : 'down-good'}">${ch >= 0 ? '+' : ''}${f1(ch)}</td></tr>`;
    }).join('')}</tbody></table>`;
}

/* ================================================================= DATA */
async function renderData() {
  if (!S.cache.ds) S.cache.ds = await api('/api/dataset');
  const D = S.cache.ds;
  const M = await getMetrics().catch(() => null);
  const faults = Object.values(D.fault_counts).reduce((a, r) => a + Object.entries(r).filter(([k]) => k !== 'calibration').reduce((x, [, v]) => x + v, 0), 0);
  $('#ds-kpis').innerHTML = [
    kpi('Hourly records', D.rows.toLocaleString(), `${D.stations.length} stations × ${D.hours_per_station.toLocaleString()} h`),
    kpi('Period', '2 years', `${D.start.slice(0, 10)} → ${D.end.slice(0, 10)}`),
    kpi('Sensor channels', '10', 'PM2.5, PM10, NO₂, SO₂, CO, O₃, T, RH, wind, rain'),
    kpi('Model features', D.feature_names.length, '48 h × features per window'),
    kpi('Missing readings', pct(D.missing_pct_overall), 'packet loss, outages, dead sensors'),
    kpi('Injected sensor faults', faults.toLocaleString(), 'logged ground truth for QC scoring'),
  ].join('');
  const steps = [
    ['01', 'IoT ingestion', ['5 stations, hourly', '6 pollutants + 4 met channels', 'reference AQI label (CPCB)']],
    ['02', 'Quality control', ['physical range check', 'cross-sensor spike filter', 'stuck-sensor detector']],
    ['03', 'Imputation', ['causal decay-to-climatology', 'hour × month climatology', 'missing-mask features']],
    ['04', 'Feature engineering', ['sensor AQI, 24 h mean, Δ1h', 'cyclic hour/day/season', 'holiday & festival calendar', 'station one-hot']],
    ['05', 'Windowing & scaling', ['48 h look-back → 24 h ahead', 'scalers fitted on 2024 train only', 'blocked validation weeks']],
    ['06', 'Models', ['LSTM · BiLSTM-Attention', 'Transformer · LightGBM', 'robust fault augmentation']],
    ['07', 'Hybrid ensemble', ['per-horizon convex weights', 'split-conformal 90% intervals']],
    ['08', 'Evaluation', ['unseen 2025 year', 'MAE · RMSE · R² · accuracy', 'failure-mode stress suite']],
  ];
  $('#pipeline').innerHTML = steps.map(([n, t, items], i) => `<div class="pstep"><div class="pn">STEP ${n}</div><h4>${t}</h4><ul>${items.map((x) => `<li>${x}</li>`).join('')}</ul></div>${i < steps.length - 1 ? '<div class="parrow"><svg viewBox="0 0 24 24" width="18" height="18"><polyline points="9 18 15 12 9 6"/></svg></div>' : ''}`).join('');
  const mm = D.monthly_mean_aqi;
  chart('ds-monthly', { type: 'line',
    data: { labels: MONTHS, datasets: [
      lineDs('2024 (train / validation)', MONTHS.map((_, i) => mm[`2024-${String(i + 1).padStart(2, '0')}`]), css('--text-3'), { pointRadius: 3, borderDash: [5, 4] }),
      lineDs('2025 (unseen test)', MONTHS.map((_, i) => mm[`2025-${String(i + 1).padStart(2, '0')}`]), mc('ensemble'), { pointRadius: 3, borderWidth: 2.6 })] },
    options: { interaction: { mode: 'index', intersect: false }, plugins: { legend: { position: 'bottom' }, aqiBands: { enabled: true } }, scales: { x: xAxis(), y: yAxis('mean AQI', { beginAtZero: true }) } } });
  const cats = S.meta.categories.map((c) => c.name);
  chart('ds-categories', { type: 'bar',
    data: { labels: cats, datasets: ['2024', '2025'].map((y, j) => ({ label: y, data: cats.map((c) => D.aqi_category_pct[y][c]), backgroundColor: cats.map((c) => alpha(catOf(S.meta.categories.find((x) => x.name === c).max ?? 450).color, j ? 1 : 0.45)), borderColor: css('--surface'), borderWidth: 1 })) },
    options: { plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => ` ${c.dataset.label}: ${f1(c.raw)}% of hours` } } }, scales: { x: xAxis(), y: yAxis('% of hours (light = 2024, solid = 2025)', { beginAtZero: true }) } } });
  const qc = D.qc_evaluation;
  const meter = (l, v) => `<div class="m"><span>${l}</span><div class="bar"><div style="width:${v}%"></div></div><b>${f1(v)}%</b></div>`;
  $('#ds-qc').innerHTML = ['spike', 'stuck'].map((k) => `<div class="qc-row"><div><b>${k === 'spike' ? 'Spike filter' : 'Stuck-sensor detector'}</b><div class="muted small">${qc[k].tp.toLocaleString()} caught · ${qc[k].fn.toLocaleString()} missed · ${qc[k].fp.toLocaleString()} false alarms</div></div>
    <div class="meter">${meter('Precision', qc[k].precision)}${meter('Recall', qc[k].recall)}${meter('F1', qc[k].f1)}</div></div>`).join('') +
    '<p class="muted small">Faults hidden by a missing reading are excluded. Real pollution events are protected because a genuine plume raises related channels (e.g. PM2.5, PM10 and CO) together, whereas a sensor glitch affects one channel.</p>';
  const types = ['spike', 'stuck', 'channel_failure', 'outage', 'packet_loss', 'calibration'];
  $('#ds-faults').innerHTML = `<table><thead><tr><th>Station</th>${types.map((t) => `<th class="num">${t.replace('_', ' ')}</th>`).join('')}<th class="num">missing %</th></tr></thead><tbody>${
    D.stations.map((s) => `<tr><td><b>${s}</b></td>${types.map((t) => `<td class="num">${(D.fault_counts[s] || {})[t] ?? 0}</td>`).join('')}<td class="num">${f1(Object.values(D.missing_pct_by_station[s]).reduce((a, b) => a + b, 0) / 10)}</td></tr>`).join('')}</tbody></table>`;
  $('#ds-stations').innerHTML = `<table><thead><tr><th>ID</th><th>Station</th><th>Role</th><th class="num">Mean AQI</th><th class="num">Max AQI</th><th class="num">PM noise</th><th class="num">Humidity coef.</th><th class="num">Gain drift / month</th><th class="num">Calibration every</th><th>Character</th></tr></thead><tbody>${
    S.meta.stations.map((s) => { const k = s.sensor_kit, a = D.aqi_stats_by_station[s.id];
      return `<tr><td><b>${s.id}</b></td><td>${s.name}</td><td>${s.role}</td><td class="num">${f1(a.mean)}</td><td class="num">${f0(a.max)}</td><td class="num">${pct(k.pm_noise * 100, 0)}</td><td class="num">${f3(k.hum_coef)}</td><td class="num">${pct(k.gain_drift * 100, 1)}</td><td class="num">${k.cal_days} d</td><td class="muted" style="white-space:normal;min-width:260px">${s.description}</td></tr>`; }).join('')}</tbody></table>`;
  const P = (k) => (M && M.models[k] && M.models[k].n_params ? `${(M.models[k].n_params / 1000).toFixed(0)}k params` : '');
  const arch = [
    ['lstm', 'LSTM', 'x (48 × 39) → LSTM(96) × 2 → h<sub>T</sub><br>→ LayerNorm → MLP(128) → 24 outputs<br>+ linear highway from x<sub>T</sub>', 'Stacked recurrent network; the highway (LSTNet-style) gives a direct linear path so the LSTM learns the non-linear correction.'],
    ['bilstm_attn', 'BiLSTM + Attention', 'x → BiLSTM(64) × 2 → H<br>a = softmax(vᵀ tanh(W H)) ; c = Σ a<sub>t</sub> h<sub>t</sub><br>[c ; h<sub>T</sub>] → MLP → 24 outputs', 'Reads the window in both directions; additive attention exposes which past hours drove each forecast.'],
    ['transformer', 'Transformer encoder', 'x → Linear(64) + learned positions<br>→ 3 × pre-norm encoder (4 heads, GELU)<br>→ [z<sub>T</sub> ; attention-pool] → MLP → 24', 'Self-attention relates every hour of the window to every other hour.'],
    ['lightgbm', 'LightGBM', '121 engineered lag / rolling features<br>→ 24 boosted-tree models (direct strategy)<br>early stopping on validation', 'Strong tabular baseline - excellent at 1 h, but trees cannot extrapolate beyond training extremes.'],
    ['ensemble', 'Hybrid Ensemble', 'ŷ<sub>h</sub> = Σ<sub>m</sub> w<sub>h,m</sub> ŷ<sub>h,m</sub>,  w ≥ 0, Σw = 1<br>interval: ŷ ± q<sub>h</sub>(ŷ + κ)  (split conformal)', 'Per-horizon convex weights fitted on validation weeks; conformal intervals carry a coverage guarantee.'],
  ];
  $('#ds-arch').innerHTML = arch.map(([k, t, flow, p]) => `<div class="arch-card"><h4><i style="background:${mc(k)}"></i>${t} <span class="fam">${P(k)}</span></h4><div class="flow">${flow}</div><p>${p}</p></div>`).join('') +
    `<div class="arch-card"><h4>Training recipe</h4><div class="flow">AdamW · one-cycle LR 2e-3 · Huber loss<br>batch 256 · ≤ 30 epochs · early stopping<br>robust augmentation: noise + simulated outages</div><p>All DL models are trained on 2024 data and selected on blocked validation weeks (22nd–28th of each month).</p></div>`;
}

/* ============================================================== GALLERY */
const FIGS = [
  ['00_dataset_overview.png', 'Dataset overview - daily AQI and raw vs reference PM2.5'], ['01_model_comparison.png', 'Model comparison - MAE, R², category accuracy'],
  ['02_error_by_horizon.png', 'Error by forecast horizon'], ['03_forecast_example.png', 'Forecast example - Main Gate, Diwali 2025'],
  ['04_predicted_vs_actual.png', 'Predicted vs actual (1 h, 6 h, 24 h)'], ['05_category_confusion.png', 'AQI category confusion matrices'],
  ['06_training_curves.png', 'Training curves'], ['07_attention_profile.png', 'BiLSTM attention profile'], ['08_feature_importance.png', 'LightGBM feature importance'],
  ['09_ensemble_weights_and_coverage.png', 'Ensemble weights & interval coverage'], ['fm_01_noise_missing_outage.png', 'Failure modes - noise, missing data, outages'],
  ['fm_02_spikes_imputation_drift.png', 'Failure modes - spikes, imputation, drift'], ['fm_03_seasonal.png', 'Failure modes - seasonal variation'],
  ['fm_04_extremes_events.png', 'Failure modes - extremes & episodes'], ['fm_05_humidity_drift.png', 'Failure modes - humidity bias & calibration drift'],
  ['fm_06_worst_cases.png', 'Failure modes - worst forecasts'],
];
function renderGallery() {
  const g = $('#gallery');
  if (g.childElementCount) return;
  g.innerHTML = FIGS.map(([f, c]) => `<figure data-src="/figures/${f}" data-cap="${c}"><img src="/figures/${f}" alt="${c}" loading="lazy" onerror="this.closest('figure').remove()"><figcaption>${c}</figcaption></figure>`).join('');
  $$('figure', g).forEach((fig) => fig.addEventListener('click', () => {
    const lb = $('#lightbox');
    $('img', lb).src = fig.dataset.src; $('.lb-cap', lb).textContent = fig.dataset.cap; lb.hidden = false;
  }));
}

/* ================================================================ INIT */
function segBind(sel, fn) {
  $$(sel + ' button').forEach((b) => b.addEventListener('click', () => {
    $$(sel + ' button').forEach((x) => x.classList.toggle('on', x === b));
    fn(b.dataset.v);
  }));
}
function initTheme() {
  let t = null;
  try { t = localStorage.getItem('aerosense-theme'); } catch (e) { /* storage unavailable */ }
  if (!t) t = matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  document.documentElement.dataset.theme = t;
  applyChartTheme();
}
function toggleTheme() {
  const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem('aerosense-theme', t); } catch (e) { /* ignore */ }
  applyChartTheme();
  buildModelToggles();
  renderPage();
}
function togglePlay() {
  const b = $('#clock-play');
  if (S.playing) { clearInterval(S.playing); S.playing = null; b.classList.remove('playing'); return; }
  if (!['live', 'forecast'].includes(S.page)) setPage('live');
  b.classList.add('playing');
  S.playing = setInterval(async () => {
    if (S.busy) return;
    const next = addHours(S.time, 1);
    if (next > S.meta.replay_end) { togglePlay(); return; }
    S.busy = true;
    try { S.time = next; $('#clock-input').value = toLocalInput(next); await renderPage(); } finally { S.busy = false; }
  }, 1600);
}

async function init() {
  initTheme();
  try {
    S.meta = await api('/api/meta');
  } catch (e) {
    $('#engine-status').classList.add('err');
    $('#engine-status span:last-child').textContent = 'backend offline';
    toast('Cannot reach the API. Start it with:  python -m src.server', 10000);
    return;
  }
  $('#engine-status').classList.add('ok');
  $('#engine-status span:last-child').textContent = `${S.meta.models.length} models loaded`;
  $('#foot-meta').innerHTML = `Trained ${S.meta.trained.replace('T', ' ').slice(0, 16)}<br>${S.meta.lookback} h look-back → ${S.meta.horizon} h ahead`;
  S.time = S.meta.default_time;
  const ci = $('#clock-input');
  ci.min = toLocalInput(S.meta.replay_start); ci.max = toLocalInput(S.meta.replay_end); ci.value = toLocalInput(S.time);
  ci.addEventListener('change', () => { if (ci.value) setTime(fromLocalInput(ci.value.slice(0, 13) + ':00')); });
  $('#clock-prev').addEventListener('click', () => { const t = addHours(S.time, -1); if (t >= S.meta.replay_start) setTime(t); });
  $('#clock-next').addEventListener('click', () => { const t = addHours(S.time, 1); if (t <= S.meta.replay_end) setTime(t); });
  $('#clock-play').addEventListener('click', togglePlay);
  const opts = S.meta.stations.map((s) => `<option value="${s.id}">${s.name}</option>`).join('');
  ['#hero-station', '#fc-station', '#st-station'].forEach((sel) => {
    const el = $(sel); el.innerHTML = opts; el.value = S.station;
    el.addEventListener('change', () => { setStation(el.value); if (S.page === 'robustness') runStress(); else renderPage(); });
  });
  buildModelToggles();
  buildStressControls();
  $('#st-run').addEventListener('click', runStress);
  $('#wi-run').addEventListener('click', runWhatIf);
  $('#wi-reset').addEventListener('click', () => S.fcLab && initWhatIf(S.fcLab));
  segBind('#bm-scope', (v) => { S.bmScope = v; drawLeaderboard(S.cache.metrics); });
  segBind('#bm-metric', (v) => { S.bmMetric = v; drawHorizon(S.cache.metrics); });
  segBind('#bm-cm', (v) => { S.bmCm = v; drawConfusion(S.cache.metrics); });
  segBind('#fm-miss-view', (v) => { S.fmMiss = v; drawMissing(S.cache.fm); });
  segBind('#fm-season-view', (v) => { S.fmSeason = v; drawSeason(S.cache.fm); });
  $('#theme-btn').addEventListener('click', toggleTheme);
  $('#menu-btn').addEventListener('click', () => { $('#sidebar').classList.add('open'); $('#scrim').classList.add('show'); });
  $('#scrim').addEventListener('click', () => { $('#sidebar').classList.remove('open'); $('#scrim').classList.remove('show'); });
  $('#lightbox').addEventListener('click', () => { $('#lightbox').hidden = true; });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') $('#lightbox').hidden = true; });
  $$('.nav a').forEach((a) => a.addEventListener('click', (e) => { e.preventDefault(); history.replaceState(null, '', '#' + a.dataset.page); setPage(a.dataset.page); }));
  setPage((location.hash || '#live').slice(1));
}
document.addEventListener('DOMContentLoaded', init);
