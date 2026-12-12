import { startFigures, setFigureTheme } from './figures.js';

const $ = (s) => document.querySelector(s);
let C = {};
function readTheme() {
  const cs = getComputedStyle(document.documentElement);
  for (const k of ['text', 'dim', 'faint', 'line', 'grid', 'icp', 'accent', 'alarm', 'cov', 'panel', 'near']) C[k] = cs.getPropertyValue('--' + k).trim();
  setFigureTheme(C);
  S.samples.forEach(drawSpark);
  S.dirty = true;
}
const rgba = (hex, a) => {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`;
};

const PAST = 360, FUT = 90;      // minutes shown either side of "now"
const AXIS_W = 40;               // right-hand y-axis labels
const IH = 20;                   // hypertension threshold, mmHg
const STRIPS = [
  { key: 'ABPMean', label: 'ABP', unit: 'mmHg', tip: 'Arterial blood pressure (mean).', mask: ['ABPMean', 'ABPSys', 'ABPDias', 'PRx10', 'CPP'] },
  { key: 'CPP', label: 'CPP', unit: 'mmHg', tip: 'Cerebral perfusion pressure: blood pressure minus ICP, the pressure actually driving blood into the brain.', mask: ['CPP'] },
  { key: 'HR', label: 'HR', unit: 'bpm', tip: 'Heart rate.', mask: ['HR'] },
  { key: 'SpO2', label: 'SpO₂', unit: '%', tip: 'Blood oxygen saturation.', mask: ['SpO2'] },
  { key: 'RESP', label: 'Resp', unit: '/min', tip: 'Breathing rate.', mask: ['RESP'] },
];

const S = {
  samples: [], si: -1, arr: null, n: 0, strips: [],
  mode: 'live', now: 0, playing: false, speed: 20, lead: 5,
  off: new Set(), caches: {}, cache: null, keys: [], show: { meas: true, fan: true, trace: true },
  ready: false, busy: false, ms: null, H: 60,
  yr: [0, 30], yrT: [0, 30], dirty: true, grid: [], gridPtr: 0, scoreAt: 0,
};

/* ---------- model worker ---------- */
const worker = new Worker('worker.js', { type: 'module' });
let manifest = null;

worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'progress') {
    showProgress(m);
  } else if (m.type === 'ready') {
    S.ready = true;
    document.body.classList.remove('loading-model');
    setStatus();
    if (!matchMedia('(prefers-reduced-motion: reduce)').matches) setPlaying(true);
  } else if (m.type === 'error') {
    S.busy = false;
    if (m.fatal) { $('#load-lab').textContent = 'The model failed to load. Try reloading the page.'; $('#loading').classList.add('err'); }
    console.error(m.message);
  } else if (m.type === 'result') {
    S.busy = false;
    const [si, key] = m.tag;
    if (si === S.si) {
      const cache = S.caches[key];
      if (cache && !cache.map.has(m.t)) {
        cache.map.set(m.t, m.empty ? null : { t: m.t, last: m.last, q7: m.q7, ih: m.ih });
        if (!m.empty) insertSorted(cache.keys, m.t);
      }
      if (!m.empty) { S.ms = S.ms == null ? m.ms : S.ms * 0.9 + m.ms * 0.1; setStatus(); }
      S.dirty = true;
    }
    pump();
  }
};

// Loading screen: the model download as a bar, then a short start-up while the runtime compiles it.
function showProgress(m) {
  const mb = (b) => (b / 1e6).toFixed(1);
  if (m.stage === 'start') {
    $('#load-bar').style.width = '100%';
    $('#load-sub').textContent = 'Starting up';
    return;
  }
  const f = m.total ? Math.min(1, m.loaded / m.total) : 0;
  $('#load-bar').style.width = `${(f * 100).toFixed(1)}%`;
  $('#load-sub').textContent = m.total ? `${mb(Math.min(m.loaded, m.total))} of ${mb(m.total)} MB` : `${mb(m.loaded)} MB`;
}

// Header, right: loading, then the model's size and how long one forecast takes on this device.
function setStatus() {
  if (!S.ready || !manifest) return;
  const ms = S.ms == null ? '' : ` · ${S.ms < 10 ? S.ms.toFixed(1) : Math.round(S.ms)} ms per forecast`;
  const txt = `${manifest.params} parameters${ms}`;
  if ($('#status').textContent !== txt) $('#status').textContent = txt;
}

function insertSorted(a, v) {
  let lo = 0, hi = a.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (a[mid] < v) lo = mid + 1; else hi = mid; }
  a.splice(lo, 0, v);
}
// index of last element <= v, or -1
function floorIdx(a, v) {
  let lo = 0, hi = a.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (a[mid] <= v) lo = mid + 1; else hi = mid; }
  return lo - 1;
}

function maskNames() {
  const names = new Set();
  for (const s of STRIPS) if (S.off.has(s.key)) s.mask.forEach((n) => names.add(n));
  return [...names].sort();
}
function useCache() {
  const key = maskNames().join(',');
  S.cache = S.caches[key] || (S.caches[key] = { key, map: new Map(), keys: [] });
  S.keys = S.cache.keys;
  S.gridPtr = 0;
  S.dirty = true;
}

// Ask the worker for the next most useful forecast: the cursor first, then (full mode) the rest of the record.
function pump() {
  if (!S.ready || S.busy || S.si < 0) return;
  let t = null;
  const now = Math.floor(S.now);
  if (!S.cache.map.has(now)) t = now;
  else if (S.mode === 'full') {
    while (S.gridPtr < S.grid.length && S.cache.map.has(S.grid[S.gridPtr])) S.gridPtr++;
    if (S.gridPtr < S.grid.length) t = S.grid[S.gridPtr];
  }
  updateProgress();
  if (t == null) return;
  S.busy = true;
  worker.postMessage({ type: 'run', t, off: maskNames(), tag: [S.si, S.cache.key] });
}

function updateProgress() {
  let txt = '';
  if (S.mode === 'full' && S.ready && S.gridPtr < S.grid.length) txt = `forecasting ${S.gridPtr} / ${S.grid.length}`;
  if ($('#progress').textContent !== txt) $('#progress').textContent = txt;
}

/* ---------- recordings ---------- */
function toF32(a) {
  const f = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) f[i] = a[i] == null ? NaN : a[i];
  return f;
}

function buildSampleList() {
  const nav = $('#samples');
  let ds = null;
  S.samples.forEach((s, i) => {
    if (s.dataset !== ds) {
      ds = s.dataset;
      const h = document.createElement('h3');
      h.innerHTML = `${s.datasetName}<span>${s.note}</span>`;
      nav.append(h);
    }
    const b = document.createElement('button');
    b.innerHTML = `${s.title}<span>${Math.round(s.n / 60)} h</span>`;
    const cv = document.createElement('canvas');
    b.append(cv);
    b.onclick = () => selectSample(i);
    nav.append(b);
    s.btn = b; s.spark = cv;
  });
  requestAnimationFrame(() => S.samples.forEach(drawSpark));
}

function drawSpark(s) {
  const { ctx, w, h } = fit(s.spark);
  if (!w) return;
  const cols = minmax(s.f.ICP, 0, s.n, Math.floor(w));
  const top = Math.max(40, s.p99);
  const Y = (v) => h - 1 - (Math.min(Math.max(v, 0), top) / top) * (h - 2);
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = rgba(C.alarm, 0.5); ctx.lineWidth = 1; ctx.setLineDash([2, 3]);
  line(ctx, 0, Y(IH), w, Y(IH)); ctx.setLineDash([]);
  ctx.strokeStyle = C.icp; ctx.lineWidth = 1; ctx.beginPath();
  cols.forEach((c, x) => { if (c) { ctx.moveTo(x + 0.5, Y(c[0])); ctx.lineTo(x + 0.5, Y(c[1]) - 0.5); } });
  ctx.stroke();
}

// per-pixel-column [min, max] of a series over [t0, t1)
function minmax(a, t0, t1, cols) {
  const out = new Array(cols).fill(null);
  for (let x = 0; x < cols; x++) {
    const i0 = Math.floor(t0 + (x / cols) * (t1 - t0)), i1 = Math.max(i0 + 1, Math.floor(t0 + ((x + 1) / cols) * (t1 - t0)));
    let lo = Infinity, hi = -Infinity;
    for (let i = Math.max(0, i0); i < Math.min(a.length, i1); i++) { const v = a[i]; if (v === v) { if (v < lo) lo = v; if (v > hi) hi = v; } }
    if (hi >= lo) out[x] = [lo, hi];
  }
  return out;
}

function selectSample(i) {
  if (i === S.si) return;
  const s = S.samples[i];
  S.samples.forEach((o, j) => o.btn.setAttribute('aria-current', j === i));
  S.si = i; S.arr = s.f; S.n = s.n;
  S.strips = STRIPS.filter((st) => s.has[st.key]);
  S.off = new Set(); S.caches = {};
  const stride = Math.max(5, Math.round(s.n / 280));
  S.grid = [];
  for (let t = 30; t < s.n; t += stride) S.grid.push(t);
  S.now = s.first;
  S.yr = [0, 30];
  worker.postMessage({ type: 'sample', ch: s.f });
  useCache();
  buildGutter();
  resize();
  if (S.ready && S.mode === 'live') setPlaying(true);
  pump();
}

/* ---------- layout ---------- */
const detail = $('#detail'), overview = $('#overview');
let LAY = null;

function layoutRows() {
  const nStrips = S.strips.length;
  const room = innerHeight - 480 - nStrips * 48;
  const rows = { icp: { y: 6, h: innerWidth < 560 ? 230 : Math.max(250, Math.min(520, room)) } };
  let y = rows.icp.y + rows.icp.h + 10;
  rows.risk = { y, h: 8 }; y += 8 + 8;
  const lh = Math.max(22, $('#legend').offsetHeight);   // the legend wraps onto more lines on a narrow screen
  rows.legend = { y, h: lh }; y += lh + 12;
  if (nStrips) { rows.note = { y, h: 20 }; y += 24; }
  rows.strips = S.strips.map((st) => { const r = { y, h: 40, st }; y += 40 + 8; return r; });
  rows.axis = { y: y - 2, h: 20 };
  rows.total = y + 20;
  return rows;
}

function buildGutter() {
  LAY = layoutRows();
  const g = $('#gutter');
  g.innerHTML = '';
  $('#legend').style.marginTop = LAY.legend.y + 'px';
  g.style.height = LAY.total + 'px';
  const icp = document.createElement('div');
  icp.className = 'name'; icp.style.top = LAY.icp.y + 'px';
  icp.innerHTML = '<b>ICP</b>mmHg';
  icp.dataset.tip = 'Intracranial pressure: the pressure inside the skull. Sustained readings above 20 mmHg (dashed line) are dangerous and usually treated.';
  g.append(icp);
  const risk = document.createElement('div');
  risk.className = 'name'; risk.style.top = LAY.risk.y - 5 + 'px'; risk.textContent = 'risk of ≥ 20';
  risk.dataset.tip = 'Early-warning strip. At each moment, how likely the model thought it was that ICP would reach 20 mmHg within the following hour. Pale means unlikely, solid red means almost certain. Red appearing before the white line crosses the dashed line is the model warning ahead of time.';
  g.append(risk);
  LAY.strips.forEach((r) => {
    const b = document.createElement('button');
    b.style.top = r.y + 'px';
    b.innerHTML = `<b><i></i>${r.st.label}</b><span></span>`;
    b.dataset.tip = `${r.st.tip} Click to withhold it from the model and see how the forecast changes.`;
    b.onclick = () => toggleStrip(r.st.key);
    g.append(b);
    r.btn = b; r.val = b.lastChild;
  });
  syncGutter();
}

function isOff(key) { return S.off.has(key) || (key === 'CPP' && S.off.has('ABPMean')); }
function syncGutter() {
  LAY.strips.forEach((r) => r.btn.setAttribute('aria-pressed', !isOff(r.st.key)));
  const none = S.off.size === 0, all = S.strips.every((st) => isOff(st.key));
  document.querySelectorAll('#sees button').forEach((b) => {
    b.setAttribute('aria-pressed', b.dataset.sees === 'all' ? none : all);
    b.disabled = !S.strips.length;
  });
}
function toggleStrip(key) {
  if (key === 'CPP' && S.off.has('ABPMean')) return;   // CPP is derived from ABP
  S.off.has(key) ? S.off.delete(key) : S.off.add(key);
  syncGutter(); useCache(); pump();
}

function fit(cv, cssH) {
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = cssH || cv.clientHeight;
  if (cssH) cv.style.height = cssH + 'px';
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}
function resize() {
  if (!LAY) return;
  fit(detail, LAY.total); fit(overview);
  S.overCols = null; S.dirty = true;
}
new ResizeObserver(resize).observe(detail.parentElement);
addEventListener('resize', () => { if (S.si >= 0) { buildGutter(); resize(); } });

const line = (ctx, x0, y0, x1, y1) => { ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke(); };

/* ---------- drawing ---------- */
function fanAt(now) {
  const i = floorIdx(S.keys, now);
  if (i < 0) return null;
  const t = S.keys[i];
  return now - t <= 20 ? S.cache.map.get(t) : null;
}
const lastICP = (t) => { const a = S.arr.ICP; for (let i = Math.min(Math.floor(t), S.n - 1); i >= 0; i--) if (a[i] === a[i]) return a[i]; return NaN; };

function drawPath(ctx, a, i0, i1, X, Y) {
  ctx.beginPath();
  let pen = false;
  for (let i = Math.max(0, i0); i <= Math.min(a.length - 1, i1); i++) {
    const v = a[i];
    if (v !== v) { pen = false; continue; }
    pen ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v));
    pen = true;
  }
  ctx.stroke();
}

// Forecasts made `lead` minutes earlier, drawn at the time they were for. Returns runs of [t, lo, med, hi].
function leadRuns(tMin, tMax) {
  const k = (S.lead - 1) * 7, runs = [];
  let run = null, prev = -1e9;
  const gapMax = Math.max(25, (S.grid[1] - S.grid[0]) * 2.5);
  for (let i = Math.max(0, floorIdx(S.keys, tMin - S.lead)); i < S.keys.length; i++) {
    const t0 = S.keys[i], t = t0 + S.lead;
    if (t > tMax) break;
    const f = S.cache.map.get(t0);
    if (t0 - prev > gapMax) { run = []; runs.push(run); }
    run.push([t, f.q7[k], f.q7[k + 3], f.q7[k + 6]]);
    prev = t0;
  }
  return runs;
}

function draw() {
  const { ctx, w } = fit(detail, LAY.total);
  const PW = w - AXIS_W, now = S.now, live = S.mode === 'live';
  const v0 = now - PAST, v1 = now + FUT;
  const X = (t) => ((t - v0) / (v1 - v0)) * PW;
  const tEnd = live ? Math.floor(now) : Math.min(S.n - 1, Math.ceil(v1));
  const fan = fanAt(Math.floor(now));
  ctx.clearRect(0, 0, w, LAY.total);
  ctx.font = '11px system-ui, sans-serif'; ctx.textBaseline = 'middle';

  /* ICP panel */
  const R = LAY.icp, icp = S.arr.ICP;
  let lo = 0, hi = 26;
  for (let i = Math.max(0, Math.ceil(v0)); i <= tEnd; i++) { const v = icp[i]; if (v === v) { if (v < lo) lo = v; if (v > hi) hi = v; } }
  if (fan) for (let h = 0; h < S.H; h++) { lo = Math.min(lo, fan.q7[h * 7]); hi = Math.max(hi, fan.q7[h * 7 + 6]); }
  S.yrT = [Math.max(-10, lo - 2), Math.min(110, hi + (hi - lo) * 0.08 + 2)];
  const [y0, y1] = S.yr;
  const Y = (v) => R.y + R.h - ((v - y0) / (y1 - y0)) * R.h;

  ctx.save();
  ctx.beginPath(); ctx.rect(0, R.y, PW, R.h); ctx.clip();
  ctx.fillStyle = rgba(C.text, 0.03); ctx.fillRect(X(now), R.y, PW - X(now), R.h);
  const step = y1 - y0 > 70 ? 20 : y1 - y0 > 34 ? 10 : 5;
  ctx.strokeStyle = C.grid; ctx.lineWidth = 1;
  for (let v = Math.ceil(y0 / step) * step; v < y1; v += step) line(ctx, 0, Math.round(Y(v)) + 0.5, PW, Math.round(Y(v)) + 0.5);
  for (let t = Math.ceil(v0 / 60) * 60; t < v1; t += 60) line(ctx, Math.round(X(t)) + 0.5, R.y, Math.round(X(t)) + 0.5, R.y + R.h);
  ctx.strokeStyle = rgba(C.alarm, 0.55); ctx.setLineDash([4, 4]);
  line(ctx, 0, Y(IH), PW, Y(IH)); ctx.setLineDash([]);

  // earlier forecasts, plotted where they landed
  for (const run of S.show.trace ? leadRuns(v0, live ? now : v1) : []) {
    if (run.length < 2) continue;
    ctx.beginPath();
    run.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[3])) : ctx.moveTo(X(p[0]), Y(p[3]))));
    for (let i = run.length - 1; i >= 0; i--) ctx.lineTo(X(run[i][0]), Y(run[i][1]));
    ctx.fillStyle = rgba(C.accent, 0.07); ctx.fill();
    ctx.beginPath();
    run.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[2])) : ctx.moveTo(X(p[0]), Y(p[2]))));
    ctx.strokeStyle = rgba(C.accent, 0.5); ctx.lineWidth = 1; ctx.stroke();
  }

  // measured ICP: solid up to now, faint beyond (full mode only)
  ctx.lineJoin = 'round';
  if (!live && S.show.meas) { ctx.strokeStyle = rgba(C.icp, 0.32); ctx.lineWidth = 1.25; drawPath(ctx, icp, Math.floor(now), tEnd, X, Y); }
  if (S.show.meas) { ctx.strokeStyle = C.icp; ctx.lineWidth = 1.5; drawPath(ctx, icp, Math.floor(v0), Math.floor(now), X, Y); }

  // the current forecast
  if (fan && S.show.fan) {
    const band = (a, b, alpha) => {
      ctx.beginPath(); ctx.moveTo(X(fan.t), Y(fan.last));
      for (let h = 1; h <= S.H; h++) ctx.lineTo(X(fan.t + h), Y(fan.q7[(h - 1) * 7 + b]));
      for (let h = S.H; h >= 1; h--) ctx.lineTo(X(fan.t + h), Y(fan.q7[(h - 1) * 7 + a]));
      ctx.closePath(); ctx.fillStyle = rgba(C.accent, alpha); ctx.fill();
    };
    band(0, 6, 0.13); band(1, 5, 0.13); band(2, 4, 0.2);
    ctx.beginPath(); ctx.moveTo(X(fan.t), Y(fan.last));
    for (let h = 1; h <= S.H; h++) ctx.lineTo(X(fan.t + h), Y(fan.q7[(h - 1) * 7 + 3]));
    ctx.strokeStyle = C.accent; ctx.lineWidth = 2; ctx.stroke();
  }
  ctx.strokeStyle = rgba(C.text, 0.35); ctx.lineWidth = 1;
  line(ctx, Math.round(X(now)) + 0.5, R.y, Math.round(X(now)) + 0.5, R.y + R.h);
  const cur = lastICP(now);
  if (cur === cur && S.show.meas) { ctx.fillStyle = C.icp; ctx.beginPath(); ctx.arc(X(now), Y(cur), 3, 0, 7); ctx.fill(); }
  ctx.restore();
  if (S.show.fan) { ctx.fillStyle = C.dim; ctx.textAlign = 'left'; ctx.fillText('next 60 min', X(now) + 7, R.y + 10); }

  ctx.fillStyle = C.dim; ctx.textAlign = 'left';
  for (let v = Math.ceil(y0 / step) * step; v < y1; v += step) {
    if (Math.abs(Y(v) - Y(IH)) < 9 || Y(v) < R.y + 6) continue;
    ctx.fillText(String(v), PW + 8, Y(v));
  }
  if (Y(IH) > R.y + 6 && Y(IH) < R.y + R.h) { ctx.fillStyle = C.alarm; ctx.fillText(String(IH), PW + 8, Y(IH)); }

  /* alarm row: chance of reaching 20 mmHg within the hour, at each minute a forecast was made */
  const A = LAY.risk;
  ctx.fillStyle = C.grid; ctx.fillRect(0, A.y, PW, A.h);
  ctx.save(); ctx.beginPath(); ctx.rect(0, A.y, PW, A.h); ctx.clip();
  for (let i = Math.max(0, floorIdx(S.keys, v0)); i < S.keys.length; i++) {
    const t = S.keys[i];
    if (t > (live ? now : v1)) break;
    const nx = i + 1 < S.keys.length ? Math.min(S.keys[i + 1], t + 30) : t + 1;
    ctx.fillStyle = rgba(C.alarm, Math.pow(Math.min(1, S.cache.map.get(t).ih[5]), 1.6));
    ctx.fillRect(X(t), A.y, Math.max(1, X(nx) - X(t)) + 0.5, A.h);
  }
  ctx.restore();

  /* covariates */
  if (LAY.note) { ctx.fillStyle = C.dim; ctx.textAlign = 'left'; ctx.fillText('Other vitals the model reads. Click a name to withhold it and see whether the forecast changes.', 0, LAY.note.y + 10); }
  for (const r of LAY.strips) {
    const a = S.arr[r.st.key], off = isOff(r.st.key);
    const rg = stripRange(r.st.key, a, Math.ceil(v0), tEnd);
    const Yc = rg && stripY(rg, r);
    ctx.strokeStyle = C.grid; ctx.lineWidth = 1; line(ctx, 0, r.y + r.h + 0.5, PW, r.y + r.h + 0.5);
    if (rg) {
      ctx.save(); ctx.beginPath(); ctx.rect(0, r.y, PW, r.h); ctx.clip();
      ctx.strokeStyle = rgba(C.cov, off ? 0.22 : 0.9); ctx.lineWidth = 1.1;
      if (off) ctx.setLineDash([2, 3]);
      drawPath(ctx, a, Math.floor(v0), tEnd, X, Yc);
      ctx.restore();
    }
    const v = a[Math.floor(now)];
    const txt = off ? 'withheld' : v === v ? `${Math.round(v)} ${r.st.unit}` : '';
    if (r.val.textContent !== txt) r.val.textContent = txt;
  }
  ctx.strokeStyle = rgba(C.text, 0.12);
  const last = LAY.strips[LAY.strips.length - 1];
  if (last) line(ctx, Math.round(X(now)) + 0.5, LAY.legend.y + LAY.legend.h + 4, Math.round(X(now)) + 0.5, last.y + last.h);

  /* time axis */
  ctx.fillStyle = C.dim; ctx.textAlign = 'center';
  for (let t = Math.ceil(v0 / 60) * 60; t < v1; t += 60) {
    if (t < 0 || X(t) < 12 || X(t) > PW - 12 || Math.abs(X(t) - X(now)) < 26) continue;
    ctx.fillText(`${t / 60}h`, X(t), LAY.axis.y + 10);
  }
  ctx.fillStyle = C.text; ctx.fillText('now', X(now), LAY.axis.y + 10);

  drawOverview();
  readout(fan, cur);
}

function drawOverview() {
  const { ctx, w, h } = fit(overview);
  const PW = w - AXIS_W, s = S.samples[S.si], live = S.mode === 'live';
  const span = S.n + FUT, X = (t) => (t / span) * PW;
  const top = Math.max(40, s.p99), base = h - 9;
  const Y = (v) => base - (Math.min(Math.max(v, 0), top) / top) * (base - 2);
  if (!S.overCols || S.overCols.length !== Math.floor(PW)) S.overCols = minmax(S.arr.ICP, 0, span, Math.floor(PW));
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = rgba(C.text, 0.07);
  ctx.fillRect(X(S.now - PAST), 0, X(PAST + FUT), h);
  ctx.strokeStyle = rgba(C.alarm, 0.4); ctx.lineWidth = 1; ctx.setLineDash([2, 3]);
  line(ctx, 0, Y(IH), PW, Y(IH)); ctx.setLineDash([]);
  const nx = Math.floor(X(S.now));
  for (const [from, to, alpha] of [[0, nx, 0.85], [nx, S.overCols.length, live ? 0.16 : 0.5]]) {
    ctx.strokeStyle = rgba(C.icp, alpha); ctx.beginPath();
    for (let x = from; x < to; x++) { const c = S.overCols[x]; if (c) { ctx.moveTo(x + 0.5, Y(c[0]) + 0.5); ctx.lineTo(x + 0.5, Y(c[1]) - 0.5); } }
    ctx.stroke();
  }
  if (!live && S.show.trace) {
    ctx.strokeStyle = rgba(C.accent, 0.8); ctx.lineWidth = 1;
    for (const run of leadRuns(0, span)) {
      ctx.beginPath();
      run.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[2])) : ctx.moveTo(X(p[0]), Y(p[2]))));
      ctx.stroke();
    }
  }
  ctx.fillStyle = C.grid; ctx.fillRect(0, h - 5, PW, 5);
  for (let i = 0; i < S.keys.length; i++) {
    const t = S.keys[i];
    if (live && t > S.now) break;
    const nxt = i + 1 < S.keys.length ? Math.min(S.keys[i + 1], t + 30) : t + 1;
    ctx.fillStyle = rgba(C.alarm, Math.pow(Math.min(1, S.cache.map.get(t).ih[5]), 1.6));
    ctx.fillRect(X(t), h - 5, Math.max(1, X(nxt) - X(t)), 5);
  }
  ctx.strokeStyle = rgba(C.text, 0.7); line(ctx, Math.round(X(S.now)) + 0.5, 0, Math.round(X(S.now)) + 0.5, h);
}

/* ---------- vital strip scaling ---------- */
// Each strip is scaled to the part of it on screen. The bulk of the readings (2nd to 98th percentile) fills the
// middle of the strip; anything beyond is squeezed smoothly into the top and bottom edges, so a monitor spike
// stays visible without flattening everything else or leaving the strip. The range eases between frames.
S.cr = {};
function stripRange(key, a, i0, i1) {
  const vals = [];
  for (let i = Math.max(0, i0); i <= Math.min(a.length - 1, i1); i++) if (a[i] === a[i]) vals.push(a[i]);
  if (!vals.length) return null;
  vals.sort((p, q) => p - q);
  const q = (f) => vals[Math.min(vals.length - 1, Math.floor(f * (vals.length - 1)))];
  let lo = q(0.02), hi = q(0.98);
  if (hi - lo < 6) { const mid = (hi + lo) / 2; lo = mid - 3; hi = mid + 3; }
  const cur = S.cr[key];
  if (!cur || cur.si !== S.si) { S.cr[key] = { si: S.si, lo, hi }; return S.cr[key]; }
  const k = 0.18;
  if (Math.abs(lo - cur.lo) > 0.05 || Math.abs(hi - cur.hi) > 0.05) { cur.lo += (lo - cur.lo) * k; cur.hi += (hi - cur.hi) * k; S.dirty = true; }
  return cur;
}
function stripY(rg, r) {
  const span = rg.hi - rg.lo, pad = 4, inner = r.h - 2 * pad, core = 0.72, edge = (1 - core) / 2;
  return (v) => {
    let u = (v - rg.lo) / span;                     // 0..1 for the bulk of the readings
    if (u > 1) u = 1 + (1 - Math.exp(-(u - 1))) * (edge / core);
    else if (u < 0) u = -(1 - Math.exp(u)) * (edge / core);
    return r.y + pad + inner - (edge + u * core) * inner;
  };
}

/* ---------- readout ---------- */
const fmt = (v) => (v === v && v != null ? v.toFixed(1) : '–');
function readout(fan, cur) {
  const big = $('#r-icp');
  big.textContent = cur === cur ? cur.toFixed(1) : '–';
  big.parentElement.classList.toggle('high', cur >= IH);
  const rows = $('#r-fc').rows, risk = $('#r-risk').children;
  [15, 30, 60].forEach((h, i) => {
    const k = (h - 1) * 7;
    rows[i].cells[1].textContent = fan ? fmt(fan.q7[k + 3]) : '–';
    rows[i].cells[2].textContent = fan ? `${Math.round(fan.q7[k])}–${Math.round(fan.q7[k + 6])}` : '';
    const p = fan ? fan.ih[3 + i] : 0;
    risk[i].querySelector('b').style.width = `${p * 100}%`;
    risk[i].querySelector('em').textContent = fan ? `${Math.round(p * 100)}%` : '–';
  });
  const t = Math.floor(S.now), hh = Math.floor(t / 60), mm = String(t % 60).padStart(2, '0');
  $('#clock').textContent = `${hh}:${mm} of ${Math.round(S.n / 60)} h`;

  $('#score').hidden = S.mode !== 'full';
  if (S.mode === 'full' && performance.now() - S.scoreAt > 250) {
    S.scoreAt = performance.now();
    $('#s-title').textContent = `Accuracy ${S.lead} min ahead, whole recording`;
    const k = (S.lead - 1) * 7, icp = S.arr.ICP;
    let n = 0, e = 0, p = 0, c = 0;
    for (const t0 of S.keys) {
      const y = t0 + S.lead < S.n ? icp[t0 + S.lead] : NaN;
      if (y !== y) continue;
      const f = S.cache.map.get(t0);
      n++; e += Math.abs(f.q7[k + 3] - y); p += Math.abs(f.last - y);
      if (y >= f.q7[k] && y <= f.q7[k + 6]) c++;
    }
    $('#s-mae').textContent = n ? `${(e / n).toFixed(2)} mmHg` : '–';
    $('#s-pers').textContent = n ? `${(p / n).toFixed(2)} mmHg` : '–';
    $('#s-cov').textContent = n ? `${Math.round((c / n) * 100)}%` : '–';
  }
}

/* ---------- controls ---------- */
function setPlaying(p) {
  if (p && S.now >= S.n - 1) S.now = S.samples[S.si].first;
  S.playing = p;
  $('#play').textContent = p ? 'Pause' : 'Play';
  $('#play').setAttribute('aria-label', p ? 'Pause' : 'Play');
}
function setNow(t) { S.now = Math.min(S.n - 1, Math.max(0, t)); S.dirty = true; pump(); }
function setMode(mode) {
  S.mode = mode;
  document.querySelectorAll('#mode button').forEach((b) => b.setAttribute('aria-pressed', b.dataset.mode === mode));
  if (mode === 'full') setPlaying(false);
  S.gridPtr = 0; S.dirty = true; pump();
}

$('#play').onclick = () => setPlaying(!S.playing);
$('#speed').onchange = (e) => { S.speed = +e.target.value; };
$('#mode').onclick = (e) => { if (e.target.dataset.mode) setMode(e.target.dataset.mode); };
$('#sees').onclick = (e) => {
  const b = e.target.closest('button');
  if (!b || b.disabled || S.si < 0) return;
  S.off = new Set(b.dataset.sees === 'icp' ? S.strips.map((st) => st.key) : []);
  syncGutter(); useCache(); pump();
};
$('#lead').onchange = (e) => { S.lead = +e.target.value; S.scoreAt = 0; S.dirty = true; };
$('#legend').onclick = (e) => {
  const b = e.target.closest('button[data-show]');
  if (!b) return;
  const k = b.dataset.show;
  S.show[k] = !S.show[k];
  b.setAttribute('aria-pressed', S.show[k]);
  S.dirty = true;
};

/* theme */
// Theme follows the system until chosen; the button cycles system -> light -> dark.
const THEME_ICON = {
  system: '<svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="5.5"/><path d="M8 2.5v11A5.5 5.5 0 0 0 8 2.5z" fill="currentColor"/></svg>',
  light: '<svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="3"/><path d="M8 1v2M8 13v2M1 8h2M13 8h2M3 3l1.4 1.4M11.6 11.6L13 13M3 13l1.4-1.4M11.6 4.4L13 3"/></svg>',
  dark: '<svg viewBox="0 0 16 16"><path d="M13.5 9.5A5.5 5.5 0 0 1 6.5 2.5a5.5 5.5 0 1 0 7 7z"/></svg>',
};
const themeChoice = () => document.documentElement.dataset.theme || 'system';
function applyTheme(t) {
  if (t === 'system') { delete document.documentElement.dataset.theme; try { localStorage.removeItem('icpig-theme'); } catch (e) { /* private mode */ } }
  else if (t) { document.documentElement.dataset.theme = t; try { localStorage.setItem('icpig-theme', t); } catch (e) { /* private mode */ } }
  const c = themeChoice();
  $('#theme').innerHTML = THEME_ICON[c];
  $('#theme').dataset.tip = { system: 'Theme: matching your system. Click for light.', light: 'Theme: light. Click for dark.', dark: 'Theme: dark. Click to match your system.' }[c];
  readTheme();
}
$('#theme').onclick = () => applyTheme({ system: 'light', light: 'dark', dark: 'system' }[themeChoice()]);
matchMedia('(prefers-color-scheme: light)').addEventListener('change', () => applyTheme());

// A press always reaches the bottom: a quick tap waits there for the length of the way down before coming back,
// and a held press stays down until it is let go.
{
  const PRESS = '.seg button:not(:disabled), .play, .legend button, .gutter button, .samples button', DOWN_MS = 60;
  let held = null;
  const release = () => {
    if (!held) return;
    const { el, at } = held;
    held = null;
    setTimeout(() => el.classList.remove('down'), Math.max(0, DOWN_MS - (performance.now() - at)));
  };
  document.addEventListener('pointerdown', (e) => {
    const el = e.target.closest && e.target.closest(PRESS);
    if (!el || (e.pointerType === 'mouse' && e.button !== 0)) return;
    release();
    el.classList.add('down');
    held = { el, at: performance.now() };
  });
  for (const t of ['pointerup', 'pointercancel', 'dragstart']) document.addEventListener(t, release);
  addEventListener('blur', release);
}
// a control clicked with the mouse lets go of focus straight away, so nothing stays highlighted
document.addEventListener('pointerup', (e) => { const el = e.target.closest && e.target.closest('button'); if (el) el.blur(); });
document.addEventListener('change', (e) => { if (e.target.tagName === 'SELECT') e.target.blur(); });

/* tooltips: any element with data-tip, shown after a short hover */
{
  const tip = $('#tip');
  let timer = 0, owner = null;
  const hide = () => { clearTimeout(timer); tip.hidden = true; owner = null; };
  const show = (el) => {
    tip.textContent = el.dataset.tip; tip.hidden = false;
    const r = el.getBoundingClientRect(), tw = tip.offsetWidth;
    tip.style.left = Math.max(8, Math.min(innerWidth - tw - 8, r.left)) + scrollX + 'px';
    tip.style.top = r.bottom + 6 + scrollY + 'px';
  };
  const enter = (e) => {
    const el = e.target.closest && e.target.closest('[data-tip]');
    if (el === owner) return;
    hide();
    if (el) { owner = el; timer = setTimeout(() => show(el), 300); }
  };
  document.addEventListener('pointerover', enter);
  document.addEventListener('focusin', enter);
  document.addEventListener('focusout', hide);
  document.addEventListener('pointerdown', hide);
  addEventListener('scroll', hide, { passive: true });
}

addEventListener('keydown', (e) => {
  if (/^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName)) return;
  if (e.key === ' ' && e.target.tagName !== 'BUTTON') { e.preventDefault(); setPlaying(!S.playing); }
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { e.preventDefault(); setNow(Math.floor(S.now) + (e.key === 'ArrowLeft' ? -1 : 1) * (e.shiftKey ? 60 : 5)); }
});

// drag the record strip to jump; drag the chart to scrub
function dragger(cv, onMove) {
  let start = null;
  cv.addEventListener('pointerdown', (e) => { cv.setPointerCapture(e.pointerId); start = { x: e.clientX, now: S.now }; cv.classList.add('drag'); onMove(e, start); });
  cv.addEventListener('pointermove', (e) => { if (start) onMove(e, start); });
  const end = () => { start = null; cv.classList.remove('drag'); };
  cv.addEventListener('pointerup', end); cv.addEventListener('pointercancel', end);
}
dragger(overview, (e) => {
  const r = overview.getBoundingClientRect();
  setNow(((e.clientX - r.left) / (r.width - AXIS_W)) * (S.n + FUT));
});
dragger(detail, (e, start) => {
  const PW = detail.clientWidth - AXIS_W;
  if (Math.abs(e.clientX - start.x) > 2) setNow(start.now - ((e.clientX - start.x) / PW) * (PAST + FUT));
});

/* ---------- main loop ---------- */
let prevTs = 0;
function frame(ts) {
  const dt = Math.min(100, ts - prevTs); prevTs = ts;
  if (S.si >= 0) {
    if (S.playing) {
      S.now = Math.min(S.n - 1, S.now + (S.speed * dt) / 1000);
      if (S.now >= S.n - 1) setPlaying(false);
      S.dirty = true; pump();
    }
    for (const i of [0, 1]) {
      const d = S.yrT[i] - S.yr[i];
      if (Math.abs(d) > 0.02) { S.yr[i] += d * 0.14; S.dirty = true; }
    }
    if (S.dirty) { S.dirty = false; draw(); }
  }
  requestAnimationFrame(frame);
}

async function main() {
  applyTheme();
  setMode('live');
  const [data, man] = await Promise.all([
    fetch('data/samples.json').then((r) => r.json()),
    fetch('model/model.json').then((r) => r.json()),
  ]);
  manifest = man; S.H = man.horizon;
  if (man.note) $('#how-note').textContent = `The one loaded right now is an ${man.note}, so expect it to be rough.`;
  worker.postMessage({ type: 'init', url: new URL(`model/${man.file}`, location.href).href, ctx: man.ctx, size: man.sizeMB * 1e6 });
  S.samples = data.samples.map((s) => {
    const f = {}, has = {};
    for (const k in s.ch) { f[k] = toF32(s.ch[k]); has[k] = f[k].some((v) => v === v); }
    const sorted = Float32Array.from(f.ICP.filter((v) => v === v)).sort();
    const first = Math.max(0, f.ICP.findIndex((v) => v === v));   // first minute with a reading
    return { ...s, ch: null, f, has, first, p99: sorted[Math.floor(sorted.length * 0.995)] || 40 };
  });
  buildSampleList();
  selectSample(0);
  requestAnimationFrame(frame);
  startFigures();
}
main();
