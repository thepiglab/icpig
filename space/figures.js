// Animated figures for "How it works". Canvas drawings in the page's colours that play only while on screen,
// and hold a still frame when the reader prefers reduced motion. The signals are illustrations, not data.

const FONT = '11px system-ui, -apple-system, "Segoe UI", sans-serif';
const K = { fg: '236,238,241', acc: '242,178,76', cov: '143,166,189', red: '255,93,93', dim: '127,136,148', panel: '#12151a', near: '76,195,230' };
const trip = (hex) => { const n = parseInt(hex.slice(1), 16); return `${n >> 16},${(n >> 8) & 255},${n & 255}`; };
let repaint = () => {};
export function setFigureTheme(c) {
  K.fg = trip(c.icp); K.acc = trip(c.accent); K.cov = trip(c.cov); K.red = trip(c.alarm); K.dim = trip(c.dim); K.panel = c.panel; K.near = trip(c.near);
  repaint();
}

const col = (c, a = 1) => `rgba(${c},${a})`;
const clamp = (x, a = 0, b = 1) => (x < a ? a : x > b ? b : x);
const ease = (x) => { x = clamp(x); return x * x * (3 - 2 * x); };
const lerp = (a, b, u) => a + (b - a) * u;
const stage = (t, a, b) => clamp((t - a) / (b - a));       // 0 before a, 1 after b
const wig = (x, s) => Math.sin(x * 0.9 + s) * 0.5 + Math.sin(x * 2.3 + s * 1.7) * 0.3 + Math.sin(x * 5.1 + s * 0.6) * 0.2;

function txt(ctx, s, x, y, c = K.dim, align = 'left', a = 1) {
  ctx.font = FONT; ctx.fillStyle = col(c, a); ctx.textAlign = align; ctx.textBaseline = 'middle';
  ctx.fillText(s, x, y);
}
function stroke(ctx, pts, c, a = 1, lw = 1.3, dash) {
  ctx.beginPath();
  pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.strokeStyle = col(c, a); ctx.lineWidth = lw; ctx.setLineDash(dash || []); ctx.stroke(); ctx.setLineDash([]);
}
const seg = (ctx, x0, y0, x1, y1, c, a, lw, dash) => stroke(ctx, [[x0, y0], [x1, y1]], c, a, lw, dash);
function dot(ctx, x, y, r, c, a = 1) { ctx.fillStyle = col(c, a); ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill(); }

// A forecast fan from (x0,y0) to a median end at (x0+len, y1), shown up to `grow` of its length.
function fan(ctx, x0, y0, len, y1, spread, grow = 1, c = K.acc, a = 1) {
  const N = 24, g = Math.max(0.001, grow);
  const pt = (i, k) => { const u = (i / N) * g; return [x0 + u * len, lerp(y0, y1, u) + k * spread * Math.sqrt(u)]; };
  for (const [k, al] of [[1, 0.12], [0.72, 0.12], [0.38, 0.2]]) {
    ctx.beginPath();
    for (let i = 0; i <= N; i++) { const [x, y] = pt(i, -k); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
    for (let i = N; i >= 0; i--) { const [x, y] = pt(i, k); ctx.lineTo(x, y); }
    ctx.closePath(); ctx.fillStyle = col(c, al * a); ctx.fill();
  }
  stroke(ctx, Array.from({ length: N + 1 }, (_, i) => pt(i, 0)), c, a, 1.8);
}

const FIGS = {
  /* 1. vitals scroll in from the right and are cut into patches, one token each */
  context: { still: 6, draw(ctx, w, h, t) {
    const L = 44, R = w - 16, top = 28, rowH = (h - top - 64) / 3, pw = 38, speed = 11;
    const s0 = t * speed, off = s0 % pw;
    const rows = [['ICP', K.fg, 0, 0.95], ['ABP', K.cov, 2, 0.85], ['HR', K.cov, 5, 0.85]];
    const gapAt = (s) => { const m = ((s % 620) + 620) % 620; return m > 250 && m < 250 + pw * 3; };
    txt(ctx, '48 h earlier', L, 12); txt(ctx, 'now', R, 12, K.fg, 'right');
    ctx.save(); ctx.beginPath(); ctx.rect(L, 0, R - L, h); ctx.clip();
    rows.forEach(([, c, seed, a], r) => {
      const cy = top + rowH * (r + 0.5);
      let pts = [], gapX = null;
      for (let x = L; x <= R; x += 2) {
        const s = x + s0;
        if (r === 2 && gapAt(s)) { if (pts.length > 1) stroke(ctx, pts, c, a, 1.3); pts = []; if (gapX == null) gapX = x; continue; }
        pts.push([x, cy + wig(s * 0.045, seed) * rowH * 0.34]);
      }
      if (pts.length > 1) stroke(ctx, pts, c, a, 1.3);
      if (gapX != null) { seg(ctx, gapX, cy, Math.min(R, gapX + pw * 3), cy, K.dim, 0.5, 1, [2, 4]); txt(ctx, 'missing: masked', gapX + 6, cy - 11); }
    });
    for (let x = R - off, k = 0; x > L - pw; x -= pw, k++) {
      seg(ctx, Math.round(x) + 0.5, top, Math.round(x) + 0.5, top + rowH * 3, K.fg, 0.1, 1);
      const fresh = k === 0 ? 1 - off / pw : 0;           // the patch that just completed
      ctx.fillStyle = col(K.acc, 0.38 + 0.62 * fresh);
      ctx.fillRect(x - pw + 6, h - 42, pw - 12, 14);
      if (k === 2) { seg(ctx, x - pw + 3, top + rowH * 3 + 7, x - 3, top + rowH * 3 + 7, K.dim, 0.9, 1); txt(ctx, '12 min', x - pw / 2, h - 12, K.dim, 'center'); }
    }
    ctx.fillStyle = col(K.acc, 0.38 * (off / pw)); ctx.fillRect(R - off + 6, h - 42, Math.max(0, off - 12), 14);
    ctx.restore();
    rows.forEach(([name], r) => txt(ctx, name, 6, top + rowH * (r + 0.5), r ? K.dim : K.fg));
    txt(ctx, 'tokens', 6, h - 35);
  } },

  /* 2. one run predicts the whole next hour; then what actually happened is drawn through it */
  fan: { still: 10, draw(ctx, w, h, t) {
    const u = t % 12, x0 = w * 0.36, len = w * 0.5, y0 = h * 0.5, y1 = h * 0.4, sp = h * 0.24, base = h - 22;
    const hist = [];
    for (let x = 16; x <= x0; x += 2) hist.push([x, y0 + wig((x - x0) * 0.05, 1) * 11 * Math.min(1, (x0 - x) / 20)]);
    stroke(ctx, hist, K.fg, 0.95, 1.5);
    seg(ctx, x0 + 0.5, 14, x0 + 0.5, base, K.fg, 0.18, 1, [2, 3]);
    txt(ctx, 'now', x0, base + 11, K.fg, 'center');
    txt(ctx, 'measured', 16, y0 - 26);
    const grow = ease(stage(u, 0.8, 3.6));
    fan(ctx, x0, y0, len, y1, sp, grow);
    [[15, 0.25], [30, 0.5], [60, 1]].forEach(([m, f]) => {
      const a = stage(grow, f - 0.08, f);
      if (a > 0) { seg(ctx, x0 + f * len, base - 4, x0 + f * len, base, K.dim, a, 1); txt(ctx, `+${m} min`, x0 + f * len, base + 11, K.dim, 'center', a); }
    });
    const la = stage(u, 3.8, 4.6), xr = x0 + len + 8;
    txt(ctx, 'best guess', xr, y1, K.acc, 'left', la);
    txt(ctx, '90% range', xr, y1 - sp + 4, K.dim, 'left', la);
    const g = stage(u, 5.4, 9.2);
    if (g > 0) {
      const pts = [];
      for (let i = 0; i <= 60 * g; i++) { const v = i / 60; pts.push([x0 + v * len, lerp(y0, y1, v) + (Math.sin(v * 5.2) * 0.34 + wig(v * 6, 3) * 0.2) * sp * Math.sqrt(v)]); }
      stroke(ctx, pts, K.fg, 0.95, 1.5);
      if (pts.length) dot(ctx, ...pts[pts.length - 1], 2.6, K.fg);
      txt(ctx, 'what then happened', x0 + 10, 18, K.fg, 'left', stage(u, 5.4, 6));
    }
  } },

  /* 3. as "now" moves, two points on each forecast trace hindsight lines: +5 min hugs the truth, +60 min lags */
  replay: { still: 7, draw(ctx, w, h, t) {
    const x0 = 16, H = Math.min(130, w * 0.19), h5 = H / 12, x1 = w - 30 - H, mid = h * 0.55, amp = h * 0.22;
    const f = (x) => mid - (Math.sin(x * 0.017 + 1) * 0.62 + Math.sin(x * 0.043) * 0.3 + Math.sin(x * 0.11) * 0.06) * amp;
    const tip = (n) => f(n) + clamp((f(n) - f(n - 14)) / 14, -0.4, 0.4) * H * 0.3;
    const near = (n) => f(n) + (f(n) - f(n - h5)) + Math.sin(n * 0.21) * 1.2;   // 5 min ahead: recent slope, small miss
    const now = x0 + 30 + ease(stage(t % 12, 0, 10.5)) * (x1 - x0 - 30);
    seg(ctx, now + 0.5, 30, now + 0.5, h - 20, K.fg, 0.16, 1, [2, 3]);
    const far = [], close = [];
    for (let n = x0 + 30; n <= now; n += 2) { far.push([n + H, tip(n)]); close.push([n + h5, near(n)]); }
    stroke(ctx, far, K.acc, 0.8, 1.2);
    const meas = [];
    for (let x = x0; x <= now; x += 2) meas.push([x, f(x)]);
    stroke(ctx, meas, K.fg, 0.95, 1.5);
    stroke(ctx, close, K.near, 1, 2);
    fan(ctx, now, f(now), H, tip(now), h * 0.12);
    seg(ctx, now + h5, h - 26, now + h5, h - 20, K.near, 1, 1);
    dot(ctx, now + h5, near(now), 3, K.near);
    dot(ctx, now + H, tip(now), 3.2, K.acc); dot(ctx, now, f(now), 2.6, K.fg);
    txt(ctx, 'now', now - 4, h - 9, K.fg, 'right'); txt(ctx, '+5', now + h5 + 2, h - 9, K.near, 'left');
    txt(ctx, '+60 min', now + H, h - 9, K.acc, 'center');
    let lx = x0;
    for (const [c, a, lw, label] of [[K.fg, 0.95, 1.5, 'measured'], [K.near, 1, 2, 'said 5 min before'], [K.acc, 0.8, 1.2, 'said 60 min before']]) {
      seg(ctx, lx, 12, lx + 18, 12, c, a, lw); txt(ctx, label, lx + 24, 12);
      ctx.font = FONT; lx += 24 + ctx.measureText(label).width + 22;
    }
  } },

  /* 3b. the same moment forecast with and without the other vitals: ABP starts climbing first, so the model sees the rise coming */
  vitals: { still: 3, draw(ctx, w, h, t) {
    const L = 52, R = w - 16, nowX = L + (R - L) * 0.56, H = R - nowX - 118;
    const top = 30, bot = h * 0.6, ay0 = h * 0.7, ay1 = h - 26;
    const base = bot - (bot - top) * 0.3, rise = (bot - top) * 0.5;
    const u = t % 11, m = ease(stage(u, 4.2, 5.2)) - ease(stage(u, 9.6, 10.6));   // 0 = ABP on, 1 = withheld
    const icp = (x) => x <= nowX
      ? base + wig((x - nowX) * 0.05, 1) * 5 * Math.min(1, (nowX - x) / 25)
      : base - rise * ease((x - nowX) / H) + wig((x - nowX) * 0.08, 4) * 2.5;
    const lead = 80, abp = (x) => (ay0 + ay1) / 2 + wig(x * 0.05, 3) * 4 - (ay1 - ay0) * 0.62 * ease((x - (nowX - lead)) / lead);
    // future truth, faint, so the two forecasts can be judged against it
    const fut = [];
    for (let x = nowX; x <= nowX + H; x += 2) fut.push([x, icp(x)]);
    stroke(ctx, fut, K.fg, 0.35, 1.3, [3, 3]);
    txt(ctx, 'what then happened', nowX + H + 6, icp(nowX + H), K.dim, 'left');
    const past = [];
    for (let x = L; x <= nowX; x += 2) past.push([x, icp(x)]);
    stroke(ctx, past, K.fg, 0.95, 1.5);
    fan(ctx, nowX, base, H, lerp(icp(nowX + H) + 3, base + 1, m), lerp(11, 24, m));
    dot(ctx, nowX, base, 2.6, K.fg);
    seg(ctx, nowX + 0.5, top - 8, nowX + 0.5, ay1 + 4, K.fg, 0.16, 1, [2, 3]);
    txt(ctx, 'now', nowX, h - 9, K.fg, 'center');
    // ABP: rising before ICP does
    const ap = [];
    for (let x = L; x <= nowX; x += 2) ap.push([x, abp(x)]);
    stroke(ctx, ap, K.cov, lerp(0.95, 0.25, m), 1.3, m > 0.5 ? [2, 3] : null);
    const rx = nowX - lead;
    if (m < 0.5) { seg(ctx, rx, ay1 + 2, nowX, ay1 + 2, K.cov, 0.7 * (1 - 2 * m), 1); txt(ctx, 'ABP starts rising first', rx - 6, ay1 + 2, K.cov, 'right', 1 - 2 * m); }
    // the toggle
    const bx = 6, by = (ay0 + ay1) / 2;
    ctx.strokeStyle = col(K.dim, 1); ctx.lineWidth = 1; ctx.strokeRect(bx + 0.5, by - 4.5, 9, 9);
    if (m < 0.5) { ctx.fillStyle = col(K.dim, 1); ctx.fillRect(bx + 2.5, by - 2.5, 5, 5); }
    txt(ctx, 'ABP', bx + 15, by, m < 0.5 ? K.fg : K.dim);
    txt(ctx, 'ICP', bx, base, K.fg);
    txt(ctx, m < 0.5 ? 'ICP + other vitals' : 'ICP only: ABP withheld', R, 12, m < 0.5 ? K.acc : K.dim, 'right');
    if (m > 0.9) txt(ctx, 'misses the rise', nowX + H * 0.55, base + 30, K.dim, 'center', stage(m, 0.9, 1));
  } },

  /* 4. the strip turns red before the pressure crosses 20: that gap is the lead time */
  risk: { still: 12, draw(ctx, w, h, t) {
    const L = 16, R = w - 16, top = 34, bot = h - 56, H = (R - L) * 0.16;
    const Y = (v) => bot - ((v - 6) / 26) * (bot - top);
    const f = (x) => { const u = (x - L) / (R - L); return 12 + 13 / (1 + Math.exp(-(u - 0.62) * 13)) + wig(u * 9, 2) * 1.1; };
    const end = (n) => f(n) + clamp((f(n) - f(n - 16)) / 16, -0.2, 0.2) * H * 0.85;
    const SP = 3.6, p = (n) => clamp((end(n) + SP - 20) / (2 * SP));
    const start = L + 40, last = R - H - 8;
    const now = start + stage(t % 13, 0, 10.5) * (last - start);
    let warnX = null, crossX = null;
    for (let n = start; n <= last; n++) { if (warnX == null && p(n) > 0.5) warnX = n; if (crossX == null && f(n) >= 20) crossX = n; }
    seg(ctx, L, Y(20), R, Y(20), K.red, 0.6, 1, [4, 4]); txt(ctx, '20 mmHg', L, Y(20) - 9, K.red);
    const meas = [];
    for (let x = L; x <= now; x += 2) meas.push([x, Y(f(x))]);
    stroke(ctx, meas, K.fg, 0.95, 1.5);
    fan(ctx, now, Y(f(now)), H, Y(end(now)), (bot - top) * (SP / 26) * 1.6);
    dot(ctx, now, Y(f(now)), 2.6, K.fg);
    const sy = h - 36;
    ctx.fillStyle = col(K.fg, 0.07); ctx.fillRect(L, sy, R - L, 8);
    for (let n = start; n <= now; n += 2) { ctx.fillStyle = col(K.red, Math.pow(p(n), 1.4)); ctx.fillRect(n, sy, 2.5, 8); }
    txt(ctx, 'risk', L, sy - 9);
    if (warnX != null && now >= warnX) { seg(ctx, warnX, sy - 3, warnX, sy + 11, K.red, 1, 1.2); txt(ctx, 'strip turns red', warnX, sy + 22, K.red, 'center'); }
    if (crossX != null && now >= crossX) {
      seg(ctx, crossX, Y(20) - 6, crossX, sy + 11, K.fg, 0.4, 1, [2, 3]);
      txt(ctx, 'crosses 20', crossX + 6, Y(20) + 12, K.fg);
      const a = stage(now, crossX, crossX + 20);
      seg(ctx, warnX, 20, crossX, 20, K.dim, a, 1);
      seg(ctx, warnX, 16, warnX, 24, K.dim, a, 1); seg(ctx, crossX, 16, crossX, 24, K.dim, a, 1);
      txt(ctx, 'lead time', (warnX + crossX) / 2, 9, K.fg, 'center', a);
    }
  } },

  /* 5. the student's forecast is trained to match the teacher's */
  distill: { still: 8, draw(ctx, w, h, t) {
    const m = ease(stage(t % 10, 1, 7)), rows = [h * 0.28, h * 0.68];
    const xin = 16, sw = w * 0.15, xbox = w * 0.24, xfan = w * 0.58, len = w * 0.3;
    const tgt = { dy: -14, sp: 15 }, stu = { dy: lerp(12, tgt.dy, m), sp: lerp(30, tgt.sp, m) };
    rows.forEach((cy, r) => {
      const pts = [];
      for (let x = xin; x <= xin + sw; x += 2) pts.push([x, cy + wig(x * 0.06, 1) * 9]);
      stroke(ctx, pts, K.fg, 0.9, 1.3);
      const bw = r ? 96 : 176, bh = r ? 26 : 50;
      seg(ctx, xin + sw + 8, cy, xbox - 6, cy, K.dim, 0.6, 1);
      ctx.strokeStyle = col(r ? K.acc : K.fg, r ? 0.9 : 0.45); ctx.lineWidth = 1; ctx.fillStyle = col(r ? K.acc : K.fg, 0.07);
      ctx.beginPath(); ctx.rect(xbox, cy - bh / 2, bw, bh); ctx.fill(); ctx.stroke();
      txt(ctx, r ? 'student · 13 M' : 'teacher · 1.5 B parameters', xbox + bw / 2, cy, K.fg, 'center');
      seg(ctx, xbox + bw + 6, cy, xfan - 8, cy, K.dim, 0.6, 1);
      if (r) fan(ctx, xfan, cy, len, cy + tgt.dy, tgt.sp, 1, K.fg, 0.45);
      const q = r ? stu : tgt;
      fan(ctx, xfan, cy, len, cy + q.dy, q.sp, 1, r ? K.acc : K.fg, r ? 1 : 0.8);
    });
    txt(ctx, 'same history', xin, h * 0.48);
    txt(ctx, m < 0.98 ? 'training: the student moves toward the teacher' : 'the student matches the teacher', xfan, h - 9, m < 0.98 ? K.dim : K.acc);
  } },
};

export function startFigures() {
  const still = matchMedia('(prefers-reduced-motion: reduce)');
  const items = [...document.querySelectorAll('canvas[data-fig]')].map((cv) => ({ cv, fig: FIGS[cv.dataset.fig], visible: false, t0: null, t: 0 }));
  const paint = (it, t) => {
    const dpr = Math.min(3, window.devicePixelRatio || 1), w = it.cv.clientWidth, h = it.cv.clientHeight;
    if (it.cv.width !== Math.round(w * dpr) || it.cv.height !== Math.round(h * dpr)) { it.cv.width = Math.round(w * dpr); it.cv.height = Math.round(h * dpr); }
    const ctx = it.cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    it.fig.draw(ctx, w, h, t);
  };
  repaint = () => items.forEach((it) => paint(it, still.matches || !it.visible ? it.fig.still : it.t));
  repaint();
  if (still.matches) return;
  items.forEach((it) => {
    // each figure starts from the beginning when it scrolls into view
    new IntersectionObserver(([e]) => { it.visible = e.isIntersecting; if (!e.isIntersecting) it.t0 = null; }, { threshold: 0.25 }).observe(it.cv);
    new ResizeObserver(() => paint(it, it.visible ? it.t : it.fig.still)).observe(it.cv);
  });
  const loop = (ts) => {
    for (const it of items) if (it.visible) { if (it.t0 == null) it.t0 = ts; it.t = (ts - it.t0) / 1000; paint(it, it.t); }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}
