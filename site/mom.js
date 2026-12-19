// Port of momentum_backtest.py. R is an array of days, each an array of stock returns (NaN = missing).
export const LOOKBACK = 252, SKIP = 21, WINDOW = LOOKBACK - SKIP, TOP = 1 / 3;

// signal = returns.shift(skip).rolling(window).sum()   (NaN until a full window exists)
export function signal(R, skip = SKIP, window = WINDOW) {
  const T = R.length, n = R[0].length, out = R.map(() => new Array(n).fill(NaN));
  for (let j = 0; j < n; j++) {
    let s = 0, cnt = 0;
    for (let t = 0; t < T; t++) {
      const add = t - skip >= 0 ? R[t - skip][j] : NaN, drop = t - skip - window >= 0 ? R[t - skip - window][j] : NaN;
      if (Number.isFinite(add)) { s += add; cnt++; }
      if (t - skip - window >= 0 && Number.isFinite(drop)) { s -= drop; cnt--; }
      const full = t - skip - window + 1 >= 0;
      out[t][j] = full && cnt === window ? s : NaN;
    }
  }
  return out;
}
export const lag = (S, k = 1) => S.map((_, t) => (t >= k ? S[t - k] : S[0].map(() => NaN)));

export function weights(S, top = TOP) {
  return S.map((row) => {
    const w = new Array(row.length).fill(0);
    const idx = row.map((v, j) => [v, j]).filter(([v]) => Number.isFinite(v));
    if (idx.length < 10) return w;
    const nL = Math.max(1, Math.floor(idx.length * top));
    idx.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    for (let k = 0; k < nL; k++) w[idx[k][1]] = 1 / nL;
    for (let k = idx.length - nL; k < idx.length; k++) w[idx[k][1]] = -1 / nL;
    return w;
  });
}
export const portfolio = (W, R) => W.map((w, t) => w.reduce((s, x, j) => s + (x ? x * R[t][j] : 0), 0));

export function performance(r) {
  const n = r.length, m = r.reduce((a, b) => a + b, 0) / n;
  const sd = Math.sqrt(r.reduce((a, b) => a + (b - m) ** 2, 0) / (n - 1));
  let c = 1, peak = 1, mdd = 0, hits = 0; const curve = [];
  for (const x of r) { c *= 1 + x; peak = Math.max(peak, c); mdd = Math.min(mdd, c / peak - 1); if (x > 0) hits++; curve.push(c); }
  const ann = m * 252, vol = sd * Math.sqrt(252);
  return { ann, vol, sharpe: vol > 0 ? ann / vol : 0, mdd, hit: hits / n, curve };
}
