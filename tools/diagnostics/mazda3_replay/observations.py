"""One row per matched observation. All quantities are positive to the left."""

import numpy as np
import pandas as pd

COEF = np.array(
  [
    0.2814988998652855,
    -0.24532706378404032,
    0.34512086438551504,
    0.14369171127610503,
    -0.04136142711831925,
    0.20499599515894568,
    0.20214765494379403,
    0.26305385840101303,
  ]
)


def valid_history(t, ok, before, after):
  # Used only for offline censoring. Features never look forward.
  lo = np.searchsorted(t, t - before, side='left')
  hi = np.searchsorted(t, t + after, side='right')
  missing = np.r_[0, np.cumsum(~np.asarray(ok) | np.r_[False, np.diff(t) > 0.035])]
  return (missing[hi] == missing[lo]) & (t - before >= t[0]) & (t + after <= t[-1]) & (hi - lo >= 0.97 * 100 * (before + after))


def nearest(t, query):
  if len(t) < 2 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
    raise ValueError('Need strictly increasing timestamps')
  j = np.searchsorted(t, query).clip(1, len(t) - 1)
  return j - (query - t[j - 1] <= t[j] - query).astype(int)


def centered(z, available):
  # Replicate the existing centered v1 correction for pre-toggle recordings.
  t = z.t.values
  dt = np.diff(t, prepend=t[0])
  reset = ~available | np.r_[True, ~available[:-1]] | (dt > 0.035)
  speed = z.speed.values
  weight = np.interp(speed, [10, 12, 33.5, 35], [0.0, 1.0, 1.0, 0.0])
  weight *= np.clip((t - np.maximum.accumulate(np.where(reset, t, -np.inf))) / 0.65, 0.0, 1.0)

  def smooth(x, tau):
    a = -np.expm1(-dt / tau)
    a[reset] = 1.0
    result = np.empty(len(x))
    last = 0.0
    for j, (k, val) in enumerate(zip(a, np.where(available, x, 0.0), strict=True)):
      last += k * (val - last)
      result[j] = last
    return result

  p = smooth(z.plan, 0.20)
  fast, slow = smooth(z.bank, 0.4), smooth(z.bank, 4.0)
  o, m = smooth(z.off, 0.4), smooth(z.off, 10.0)
  g = slow**2 / (slow**2 + 0.15**2)
  s = (np.clip(speed, 10.0, 25.0) - 18.0) / 8.0
  x = np.stack([p, fast, slow, o, o - m, m * s, g, g * s], axis=1)
  return weight * np.clip(x @ COEF, -0.60, 0.60)


def matched(z, ti, drive):
  t = z.t.values
  h = ti.t.values
  # Timestamp comparison is label matching only. Match mutually nearest
  # samples to prevent one interceptor report from being counted twice.
  j = nearest(h, t + 0.032)
  back = nearest(t, h - 0.032)
  keep = (back[j] == np.arange(len(t))) & (abs(h[j] - t - 0.032) <= 0.007) & ti.clean.values[j] & np.isfinite(ti.ti.values[j])
  available = z.clean.values & np.isfinite((z.plan + z.bank + z.off + z.speed).values)
  stable = available & (abs(z.req - z.recon) < 1e-5).values & np.isfinite(z.gyro.values)
  keep &= valid_history(t, stable, 1.0, 0.3) & valid_history(t, z.quiet, 5.0, 1.0)
  keep &= z.speed.between(10.0, 35.0, inclusive='neither').values
  if 'corr' in z:
    keep &= ((z.ok == 1) & (z.ramp == 1) & (z['mode'] == 1)).values
    corr = z['corr'].values
    base = z.f.values - corr
  else:
    corr = centered(z, available)
    base = z.f.values
  # Residual is a proxy for the existing software friction contribution.
  # Includes small timestamp differences in alignment of bank and speed.
  friction = base - z.plan.values + z.bank.values
  prev = np.maximum(0, np.searchsorted(t, t - 0.30, side='right') - 1)
  past = z.plan.values[prev]
  keep &= np.isfinite(base + corr + friction + past)
  y = ti.ti.values[j]
  host = ti.host.values[j]
  train = (abs(y - host) < 0.025) & (abs(z.req.values - host) < 0.04) & (abs(y) < 0.95)
  driver = z.driver.values if 'driver' in z else np.full(len(t), np.nan)
  data = {
    't': t,
    'v': z.speed.values,
    'plan': z.plan.values,
    'past': past,
    'gyro': z.gyro.values,
    'base': base,
    'centered': base + corr,
    'friction': friction,
    'ti': y,
    'train': train,
    'driver': driver,
    'delay': z.delay.values,
    'request': z.req.values,
  }
  result = pd.DataFrame({name: value[keep] for name, value in data.items()})
  result['drive'] = drive
  return result


def observed(z, ti, drive, lag):
  # Diagnostic only. Match the observed sensor state to *earlier* TI.
  # Never feed the later response into the candidate request model.
  t = z.t.values
  wheel = (z.angle - z.off).values
  pred = np.maximum(0, np.searchsorted(t, t - 0.10, side='right') - 1)
  motion = wheel - wheel[pred]
  u = ti.t.values
  j = nearest(u, t - lag)
  good = valid_history(t, z.clean & z.quiet, max(1.0, lag + 0.2), 0.3)
  keep = (
    good
    & (abs(u[j] - t + lag) <= 0.007)
    & ti.clean.values[j]
    & (abs(ti.ti.values[j]) < 0.95)
    & (abs(ti.host.values[j] - ti.ti.values[j]) < 0.025)
    & (abs(motion) > np.degrees(0.004))
    & np.isfinite((z.gyro - z.bank).values)
    & z.speed.between(10.0, 35.0, inclusive='neither').values
  )
  rows = np.flatnonzero(keep)
  # First eligible control row per TI report.
  rows = rows[np.r_[True, np.diff(j[rows]) != 0]] if len(rows) else rows
  net = (z.gyro - z.bank).values[rows]
  return pd.DataFrame(
    {'drive': drive, 'lag': lag, 'net': net, 'speed': z.speed.values[rows], 'movement': np.sign(motion[rows]), 'output': ti.ti.values[j[rows]]}
  )


def half_gap(frame):
  # Match signed lateral acceleration and speed within each drive.
  f = frame.assign(v=np.floor(frame.speed / 5), a=np.floor(frame.net * 10))
  g = f.groupby(['drive', 'lag', 'v', 'a', 'movement']).output.agg(['count', 'mean']).unstack()
  if not {-1.0, 1.0}.issubset(g['count'].columns):
    return pd.DataFrame(columns=['drive', 'lag', 'v', 'a', 'weight', 'gap'])
  g = g.dropna()
  table = pd.DataFrame({'weight': g['count'].min(axis=1), 'gap': 0.5 * (g['mean'][1.0] - g['mean'][-1.0])}).reset_index()
  return table[table.weight >= 5]
