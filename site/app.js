import { $, $$, fmt, pct, slider, seg, chart, legend, setStatus, rng, quantile } from './kit.js';
import * as M from './mom.js';

// ───────── factor exposures (project estimates, README table) ─────────
const STOCKS = {
  BAC: { name: 'Bank of America', r2: 0.74, b: 1.25, s: -0.04, h: 1.03, m: -0.11, say: 'Moves with the market and leans hard into value: a classic bank profile.' },
  JPM: { name: 'JPMorgan Chase', r2: 0.73, b: 1.14, s: -0.17, h: 0.86, m: -0.05, say: 'Market-plus with a strong value tilt, like most large banks.' },
  MSFT: { name: 'Microsoft', r2: 0.68, b: 1.17, s: -0.42, h: -0.44, m: 0.05, say: 'Big-company, growth-style: it does worst on days when value beats growth.' },
  AAPL: { name: 'Apple', r2: 0.59, b: 1.18, s: -0.31, h: -0.35, m: 0.01, say: 'A slightly-more-than-market mega cap with a growth tilt.' },
  NVDA: { name: 'Nvidia', r2: 0.51, b: 1.7, s: 0.05, h: -0.88, m: 0.21, say: 'High beta, deep growth, and the only stock with a statistically significant α (t = 4.13), which survivorship bias and multiple testing both undercut.' },
  KO: { name: 'Coca-Cola', r2: 0.34, b: 0.55, s: -0.42, h: 0.22, m: -0.07, say: 'Defensive: about half the market\'s moves, and factors explain little of it.' },
};
let pick = 'BAC';
const F = ['fM', 'fS', 'fH', 'fO'].map((id) => slider(id, { fmt: (v) => `${v > 0 ? '+' : ''}${v.toFixed(1)}%`, onInput: drawStock }));
$('stocks').innerHTML = Object.keys(STOCKS).map((k) => `<button type="button" data-k="${k}" aria-pressed="${k === pick}">${k}</button>`).join('');
$$('#stocks button').forEach((b) => b.addEventListener('click', () => { pick = b.dataset.k; $$('#stocks button').forEach((o) => o.setAttribute('aria-pressed', String(o === b))); drawStock(); }));
$$('#days button').forEach((b) => b.addEventListener('click', () => { b.dataset.d.split(',').forEach((v, k) => F[k].set(+v)); drawStock(); }));
function drawStock() {
  const s = STOCKS[pick], f = F.map((x) => x.get());
  $('st-title').innerHTML = `${s.name} <span class="muted">R² ${s.r2.toFixed(2)}</span>`;
  $('st-say').textContent = s.say;
  const rows = [['Market β', 'how much of the market', s.b, 'var(--ice)'], ['Size s', '+ small, − large', s.s, 'var(--amber)'], ['Value h', '+ value, − growth', s.h, 'var(--violet)'], ['Momentum m', '+ recent winners', s.m, 'var(--up)']];
  $('loads').innerHTML = rows.map(([n, sub, v, c]) => {
    const w = Math.min(50, Math.abs(v) / 2 * 50);
    return `<div class="load"><span class="nm">${n}<small>${sub}</small></span><div class="track"><div class="fill" style="background:${c};left:${v >= 0 ? 50 : 50 - w}%;width:${w}%"></div></div><span class="v">${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}</span></div>`;
  }).join('');
  const parts = [s.b * f[0], s.s * f[1], s.h * f[2], s.m * f[3]], tot = parts.reduce((a, b) => a + b, 0);
  const t = (x) => `${x >= 0 ? '+' : '−'}${Math.abs(x).toFixed(2)}%`;
  $('decomp').innerHTML = `Predicted move = ${s.b.toFixed(2)}×${f[0].toFixed(1)} ${s.s >= 0 ? '+' : '−'} ${Math.abs(s.s).toFixed(2)}×${f[1].toFixed(1)} ${s.h >= 0 ? '+' : '−'} ${Math.abs(s.h).toFixed(2)}×${f[2].toFixed(1)} ${s.m >= 0 ? '+' : '−'} ${Math.abs(s.m).toFixed(2)}×${f[3].toFixed(1)}<br>= ${parts.map(t).join(' ')} = <b class="${tot >= 0 ? 'up-t' : 'dn-t'}">${t(tot)}</b> on top of the risk-free rate`;
}

// ───────── Fama-MacBeth illustration ─────────
const SP = slider('spread', { fmt: (v) => v.toFixed(2), onInput: () => drawFm(false) });
const NA = slider('nA', { fmt: (v) => String(v), onInput: () => drawFm(false) });
let fmSeed = 3;
const LAMBDA = 0.036, NOISE = 0.10;
function fmSample(r, n, spread) {
  const x = [], y = [];
  for (let i = 0; i < n; i++) { const b = r.n() * spread; x.push(b); y.push(LAMBDA * b + NOISE * r.n()); }
  const mx = x.reduce((a, b) => a + b, 0) / n, my = y.reduce((a, b) => a + b, 0) / n;
  let sxy = 0, sxx = 0; for (let i = 0; i < n; i++) { sxy += (x[i] - mx) * (y[i] - my); sxx += (x[i] - mx) ** 2; }
  const slope = sxy / sxx; return { x, y, slope, icpt: my - slope * mx };
}
function drawFm(redraw) {
  if (redraw) fmSeed++;
  const n = NA.get(), sp = SP.get(), r = rng(fmSeed), s = fmSample(r, n, sp);
  const rr = rng(fmSeed + 1000), slopes = Array.from({ length: 400 }, () => fmSample(rr, n, sp).slope).sort((a, b) => a - b);
  const lo = quantile(slopes, 0.05), hi = quantile(slopes, 0.95);
  const xr = Math.max(2.2, ...s.x.map(Math.abs)) * 1.05;
  chart($('fm-chart'), {
    title: 'Stock returns against factor loadings', x: { min: -xr, max: xr, label: 'momentum loading (centred)', fmt: (v) => v.toFixed(1) }, y: { min: -0.35, max: 0.35, fmt: (v) => pct(v, 0) },
    series: [
      { x: [-xr, xr], y: [-xr * LAMBDA, xr * LAMBDA], color: 'var(--up)', width: 1.6, dash: '5 4' },
      { x: [-xr, xr], y: [s.icpt - xr * s.slope, s.icpt + xr * s.slope], color: 'var(--dn)', width: 2.2 },
      { type: 'dots', x: s.x, y: s.y, color: 'var(--ice)', r: 3.2, opacity: 0.8 },
    ],
  });
  $('fm-legend').innerHTML = legend([['var(--ice)', 'stock (annual return vs loading)'], ['var(--dn)', 'fitted slope = estimated premium'], ['var(--up)', 'true premium +3.6%', true]]);
  $('fm-kpis').innerHTML = `
    <div><dt>This draw's estimate</dt><dd class="${Math.abs(s.slope - LAMBDA) > 0.1 ? 'dn-t' : ''}">${s.slope >= 0 ? '+' : '−'}${pct(Math.abs(s.slope), 1)}</dd><span>a year (truth +3.6%)</span></div>
    <div><dt>90% of draws fall between</dt><dd>${pct(lo, 0)} … ${pct(hi, 0)}</dd><span>400 redraws</span></div>
    <div><dt>Range width</dt><dd>${pct(hi - lo, 0)}</dd><span>shrinks with spread × √N</span></div>`;
}
$('fm-run').addEventListener('click', () => drawFm(true));
$$('#fm-presets button').forEach((b) => b.addEventListener('click', () => { SP.set(+b.dataset.s); NA.set(+b.dataset.n); drawFm(false); }));

// ───────── look-ahead demo ─────────
let mode = 'safe', laSeed = 21;
const EDGE = slider('edge', { fmt: (v) => (v === 0 ? 'none (pure noise)' : `${Math.round(v * 100)}%`), onInput: () => runLa() });
seg('lagmode', (v) => { mode = v; runLa(); });
let cache = { key: '', R: null };
function market(edge) {
  const key = `${edge}|${laSeed}`; if (cache.key === key) return cache.R;
  const r = rng(laSeed), T = 252 + 2826, N = 31, mu = new Array(N).fill(0).map(() => r.n() * 0.0008 * edge), R = [];
  const rho = 0.997, inn = 0.0008 * edge * Math.sqrt(1 - rho * rho);
  for (let t = 0; t < T; t++) {
    const mkt = 0.0004 + 0.011 * r.n(), row = new Array(N);
    for (let j = 0; j < N; j++) { mu[j] = rho * mu[j] + inn * r.n(); row[j] = 0.9 * mkt + mu[j] + 0.015 * r.n(); }
    R.push(row);
  }
  cache = { key, R }; return R;
}
function backtest(R, leak) {
  const S = leak ? M.signal(R, 0, M.WINDOW) : M.lag(M.signal(R));
  const W = M.weights(S), pr = M.portfolio(W, R), active = pr.filter((_, t) => W[t].some((x) => x !== 0));
  return M.performance(active);
}
function runLa() {
  const R = market(EDGE.get()), safe = backtest(R, false), leak = backtest(R, true), cur = mode === 'safe' ? safe : leak;
  const xs = safe.curve.map((_, k) => k / 252), lk = leak.curve.slice(-safe.curve.length);
  chart($('la-chart'), {
    title: 'Growth of one dollar', x: { label: 'years', fmt: (v) => v.toFixed(0) }, y: { log: true, fmt: (v) => `$${fmt(v, v < 10 ? 1 : 0)}` },
    series: [
      { x: xs, y: lk, color: 'var(--dn)', width: mode === 'leak' ? 2.4 : 1.2, opacity: mode === 'leak' ? 1 : 0.35 },
      { x: xs, y: safe.curve, color: 'var(--ice)', width: mode === 'safe' ? 2.4 : 1.2, opacity: mode === 'safe' ? 1 : 0.35 },
    ],
    hlines: [{ y: 1, color: 'var(--line-2)', dash: false }],
    hover: (x) => { const k = Math.min(xs.length - 1, Math.max(0, Math.round(x * 252))); return { x: xs[k], html: `year ${xs[k].toFixed(1)} · honest <b>$${safe.curve[k].toFixed(2)}</b> · leaky <b>$${fmt(lk[k], 2)}</b>` }; },
  });
  $('la-legend').innerHTML = legend([['var(--ice)', 'signal ends yesterday (honest)'], ['var(--dn)', 'signal includes today (look-ahead)']]);
  $('la-kpis').innerHTML = `
    <div><dt>Sharpe ratio</dt><dd class="${mode === 'leak' ? 'dn-t' : ''}">${cur.sharpe.toFixed(2)}</dd><span>${mode === 'leak' ? 'fake: built on peeking' : EDGE.get() === 0 ? 'about zero, as it should be' : 'a real, modest edge'}</span></div>
    <div><dt>Annual return</dt><dd>${pct(cur.ann, 1)}</dd><span>volatility ${pct(cur.vol, 1)}</span></div>
    <div><dt>Max drawdown</dt><dd>${pct(cur.mdd, 1)}</dd><span>hit rate ${pct(cur.hit, 1)}</span></div>`;
}
$('la-run').addEventListener('click', () => { laSeed++; runLa(); });

try {
  drawStock(); drawFm(false); runLa();
  setStatus('Running in your browser · momentum code ported from the Python');
} catch (e) { console.error(e); setStatus('Something went wrong loading the demos.', false); }
