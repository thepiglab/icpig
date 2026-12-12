// Inference worker: owns the ONNX session and the current recording, builds the
// model's 48 h context for a requested minute and returns the forecast.
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs';

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
ort.env.wasm.numThreads = 1;

// Covariate order fixed by the export (see src/icpig/models/distill_onnx.py).
const COV = ['ABPMean', 'ABPSys', 'ABPDias', 'HR', 'RESP', 'SpO2', 'CVP', 'CPP', 'PRx10', 'ICP_std10'];

let session = null;
let L = 2880;
let sample = null;

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') {
      L = m.ctx;
      const bytes = await download(m.url, m.size);
      self.postMessage({ type: 'progress', stage: 'start' });
      session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      self.postMessage({ type: 'ready' });
    } else if (m.type === 'sample') {
      sample = m.ch;
    } else if (m.type === 'run') {
      self.postMessage(await run(m));
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: String(err && err.message || err), fatal: m.type === 'init' });
  }
};

// Fetch the model file, reporting how much has arrived so the page can show a progress bar.
async function download(url, sizeHint) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const total = +r.headers.get('content-length') || sizeHint || 0;
  if (!r.body) return new Uint8Array(await r.arrayBuffer());
  const reader = r.body.getReader(), parts = [];
  let got = 0, sent = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    if (performance.now() - sent > 60) { sent = performance.now(); self.postMessage({ type: 'progress', loaded: got, total }); }
  }
  self.postMessage({ type: 'progress', loaded: got, total: Math.max(total, got) });
  const buf = new Uint8Array(got);
  let o = 0;
  for (const p of parts) { buf.set(p, o); o += p.length; }
  return buf;
}

async function run({ t, off, tag }) {
  const icp = sample.ICP;
  const iv = new Float32Array(L), im = new Float32Array(L);
  const cv = new Float32Array(COV.length * L), cm = new Float32Array(COV.length * L);
  const s0 = t - L + 1;
  let last = NaN;
  for (let j = Math.max(0, -s0); j < L; j++) {
    const v = icp[s0 + j];
    if (v === v) { iv[j] = v; im[j] = 1; last = v; }
  }
  if (last !== last) return { type: 'result', tag, t, empty: true };
  for (let c = 0; c < COV.length; c++) {
    const a = sample[COV[c]];
    if (!a || off.includes(COV[c])) continue;
    const base = c * L;
    for (let j = Math.max(0, -s0); j < L; j++) {
      const v = a[s0 + j];
      if (v === v) { cv[base + j] = v; cm[base + j] = 1; }
    }
  }
  const T = (d, dims) => new ort.Tensor('float32', d, dims);
  const t0 = performance.now();
  const out = await session.run({
    icp_vals: T(iv, [1, L]), icp_mask: T(im, [1, L]),
    cov_vals: T(cv, [1, COV.length, L]), cov_mask: T(cm, [1, COV.length, L]),
    last_icp: T(Float32Array.of(last), [1]),
  });
  const ms = performance.now() - t0;
  return { type: 'result', tag, t, last, ms, q7: Float32Array.from(out.q7.data), ih: Float32Array.from(out.ih_probs.data) };
}
