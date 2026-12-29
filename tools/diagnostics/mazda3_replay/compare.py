"""Whole-drive development folds and a locked comparison on separately named drives."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from curves import FRICTION, KNOTS, SPEED, VARIANTS, basis, coefficient, fit, predict, torque


def dataset(root, drives):
  frames = []
  for d in drives:
    frame = pd.read_parquet(root / f'{d}.parquet')
    if set(frame.drive) != {d} or not frame.delay.dropna().between(0.459, 0.461).all():
      raise ValueError(f'Incompatible drive {d}')
    if not 0.47 < abs(frame.friction).quantile(0.99) < 0.49:
      raise ValueError('Different software friction regime')
    frames.append(frame)
  return pd.concat(frames, ignore_index=True)


def screens(g):
  p = g.plan.values
  change = (p - g.past.values) * np.sign(p)
  yield 'all', np.ones(len(p), bool)
  yield 'straight', (abs(p) < 0.20) & (abs(g.gyro.values) < 0.20)
  yield 'buildup', (abs(p) >= 0.35) & (change > 0.15)
  yield 'letdown', (abs(p) >= 0.35) & (change < -0.15)
  yield 'bend', abs(p) >= 0.80
  yield 'tight', abs(p) >= 1.5
  yield 'reversal', (p * g.past.values < 0) & (abs(p - g.past.values) >= 0.15)
  yield 'high_ti', abs(g.ti.values) > 0.7
  yield 'low_driver_signal', abs(g.driver.values) <= 250
  for lo, hi in zip([10, 15, 20, 25, 30], [15, 20, 25, 30, 35], strict=True):
    yield f'{lo}-{hi}mps', (g.v.values >= lo) & (g.v.values < hi)


def predictions(data, fit_map):
  estimates = {'original': torque(data.base.values), 'centered': torque(data.centered.values)}
  for variant, beta in fit_map.items():
    estimates[variant] = predict(data, variant, beta)
  return estimates


def evaluate(data, fit_map):
  for drive, z in [('pooled', data), *data.groupby('drive')]:
    values = predictions(z, fit_map)
    good = (np.diff(z.t.values) > 0.005) & (np.diff(z.t.values) < 0.015) & (z.drive.values[1:] == z.drive.values[:-1])
    for group, idx in screens(z):
      if not idx.any():
        continue
      step = good & idx[1:] & idx[:-1]
      for name, pred in values.items():
        e = pred[idx] - z.ti.values[idx]
        delta = abs(np.diff(pred)[step])
        opposite = (pred[idx] * values['centered'][idx] < 0) & (abs(pred[idx]) > 0.1) & (abs(values['centered'][idx]) > 0.1)
        yield {
          'drive': drive,
          'group': group,
          'model': name,
          'rows': len(e),
          'rmse': np.mean(e**2) ** 0.5,
          'bias': e.mean(),
          'mae': abs(e).mean(),
          'p95': np.quantile(abs(e), 0.95),
          'opposite': opposite.sum(),
          'step99': np.quantile(delta, 0.99) if len(delta) else np.nan,
        }


def train(data):
  return {model: fit(data, model) for model in VARIANTS}


def curve_table(beta):
  # Phase endpoints with a level road, zero offset and no software friction contribution.
  a = np.linspace(-2.5, 2.5, 501)
  p = a + np.clip(0.2814988998652855 * a, -0.60, 0.60)
  for speed in SPEED:
    x = basis(np.full_like(a, speed), a)
    up, down = np.split(beta[:-1], 2)
    yield pd.DataFrame(
      {'speed': speed, 'accel': a, 'original': torque(a), 'centered': torque(p), 'buildup': torque(p + x @ up), 'letdown': torque(p + x @ down)}
    )


def inputs(root, drives):
  return {d: hashlib.sha256((root / f'{d}.parquet').read_bytes()).hexdigest() for d in drives}


def develop(root, out, drives):
  if len(drives) < 2 or len(set(drives)) != len(drives):
    raise ValueError('Need at least two distinct drives')
  out.mkdir(parents=True, exist_ok=True)
  data = dataset(root, drives)
  folds, coeff = [], []
  for d in drives:
    subset = data[data.drive != d]
    fit_map = train(subset)
    for name, beta in fit_map.items():
      coeff.append({'excluded': d, 'model': name, 'effective': coefficient(name, beta)})
    folds.extend(row for row in evaluate(data[data.drive == d], fit_map) if row['drive'] != 'pooled')
  pd.DataFrame(folds).to_csv(out / 'cv.csv', index=False)
  pd.DataFrame(coeff).to_csv(out / 'friction_folds.csv', index=False)
  fit_map = train(data)
  meta = {
    'inputs': inputs(root, drives),
    'speed_mps': SPEED.tolist(),
    'accel_knots': KNOTS.tolist(),
    'base_friction': FRICTION,
    'training_rows': int(data.train.sum()),
    'models': {k: v.tolist() for k, v in fit_map.items()},
    'effective': {k: coefficient(k, v) for k, v in fit_map.items()},
  }
  (out / 'fit.json').write_text(json.dumps(meta, indent=2, allow_nan=False) + '\n')
  pd.concat(curve_table(fit_map['split'])).to_csv(out / 'curves.csv', index=False)
  print(meta['training_rows'], meta['effective'])
  print(pd.DataFrame(folds).query("group == 'all'").pivot(index='drive', columns='model', values='rmse').round(5))


def score(root, out, drives):
  meta = json.loads((out / 'fit.json').read_text())
  test = inputs(root, drives)
  if len(test) != len(drives) or set(test) & set(meta['inputs']) or set(test.values()) & set(meta['inputs'].values()):
    raise ValueError('Drive overlap between training and evaluation')
  data = dataset(root, drives)
  fit_map = {k: np.array(v) for k, v in meta['models'].items()}
  table = pd.DataFrame(evaluate(data, fit_map))
  table.to_csv(out / 'test.csv', index=False)
  (out / 'test_inputs.json').write_text(json.dumps(test, indent=2) + '\n')
  print(table.query("drive == 'pooled'").pivot(index='group', columns='model', values='rmse').round(5))
  print(table.query("group == 'all'").pivot(index='drive', columns='model', values='rmse').round(5))


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('mode', choices=['fit', 'score'])
  parser.add_argument('tables', type=Path)
  parser.add_argument('out', type=Path)
  parser.add_argument('drives', nargs='+')
  args = parser.parse_args()
  (develop if args.mode == 'fit' else score)(args.tables, args.out, args.drives)
