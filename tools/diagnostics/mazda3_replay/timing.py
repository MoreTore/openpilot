"""Windowed delay diagnostics for archived signals. Positive lag means response follows input."""

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

STEP = 0.05
LAGS = np.arange(17)


def _sample(t, value, ticks, max_gap):
  good = np.isfinite(value)
  t, value = t[good], value[good]
  if len(t) < 2:
    return None
  j = np.searchsorted(t, ticks)
  if j[0] == 0 or j[-1] == len(t) or (t[j] - t[j - 1]).max() > max_gap:
    return None
  return np.interp(ticks, t, value)


def correlation(x, y, sigma):
  # Identical zero-phase filters, identical interior support at each tested lag.
  a, b = np.diff(gaussian_filter1d(np.stack([x, y]), sigma / STEP, axis=1), axis=1)
  skip = int(np.ceil(3 * sigma / STEP))
  j = np.arange(skip, len(a) - skip - LAGS[-1])
  a = a[j]
  b = b[j + LAGS[:, None]]
  a -= a.mean()
  b -= b.mean(axis=1, keepdims=True)
  denom = np.linalg.norm(a) * np.linalg.norm(b, axis=1)
  return (b @ a) / np.maximum(denom, 1e-12)


def windows(ctrl, ti, drive):
  t, v = ctrl.t.values, ctrl.speed.values
  yaw = ctrl.gyro.values / np.maximum(v, 0.1)
  fresh = np.isfinite(yaw) & np.r_[False, abs(np.diff(yaw)) > 1e-9]
  ok = (ctrl.clean & ctrl.quiet & ~ctrl.sat & ctrl.speed.between(10, 35)).values
  hall = ti[ti.clean & ti.ti.notna()]
  for start in np.arange(t[0], t[-1] - 8, 8):
    lo, hi = t.searchsorted([start, start + 8])
    if hi - lo < 780 or not ok[lo:hi].all() or np.diff(t[lo:hi]).max() > 0.035:
      continue
    a, b = hall.t.values.searchsorted([start - 0.1, start + 8.1])
    sl = slice(max(0, lo - 10), hi + 10)
    ticks = start + np.arange(1, 159) * STEP
    take = fresh[sl]
    y = _sample(t[sl][take], yaw[sl][take], ticks, 0.12)
    u = _sample(hall.t.values[a:b], hall.ti.values[a:b], ticks, 0.081)
    if y is None or u is None:
      continue
    if np.std(gaussian_filter1d(u, 3)) < 0.04 or np.std(gaussian_filter1d(y, 3)) < 0.005:
      continue
    sources = {'ti': u}
    for name in ['req', 'plan']:
      sources[name] = _sample(t[sl], ctrl[name].values[sl], ticks, 0.035)
    for name, x in sources.items():
      if x is not None:
        for sigma in (0.05, 0.15, 0.25):
          r = correlation(x, y, sigma)
          yield dict(drive=drive, start=start, signal=name, sigma=sigma, peak_s=LAGS[r.argmax()] * STEP, **{f'r{k:02d}': value for k, value in enumerate(r)})


def summary(data):
  rows = []
  for (signal, sigma), group in data.groupby(['signal', 'sigma']):
    for drive, g in [('pooled', group), *group.groupby('drive')]:
      r = g[[f'r{k:02d}' for k in LAGS]].mean().values
      rows.append(
        {
          'signal': signal,
          'sigma': sigma,
          'drive': drive,
          'windows': len(g),
          'peak_s': STEP * r.argmax(),
          'r_peak': r.max(),
          'q25': g.peak_s.quantile(0.25),
          'q75': g.peak_s.quantile(0.75),
        }
      )
  return pd.DataFrame(rows)
