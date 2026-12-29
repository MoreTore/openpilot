"""Inspect a fitted change on specified windows with recorded feedback held fixed."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from curves import design, torque
from observations import nearest, valid_history


def audit(z, beta, intervals):
  t = z.t.values
  nearest(t, t)
  ok = z.clean & (z.ok == 1) & (z.ramp == 1) & (z['mode'] == 1)
  ok &= np.isfinite(z.plan + z.speed + z.p + z.i + z.der + z.f + z['corr'] + z.bank)
  ok &= (z.req - z.recon).abs() < 1e-5
  history = valid_history(t, ok, 0.31, 0.0)
  past = z.plan.values[(t.searchsorted(t - 0.30, side='right') - 1).clip(0)]
  base = (z.f + z.p + z.i + z.der).values
  frame = pd.DataFrame({'v': z.speed, 'plan': z.plan, 'past': past, 'friction': z.f - z['corr'] - z.plan + z.bank})
  changes = design(frame, 'split') * beta
  curve, friction = changes[:, :-1].sum(axis=1), changes[:, -1]
  for start, end in intervals:
    if not start < end:
      raise ValueError('Expected a positive event duration')
    select = (t >= start) & (t < end)
    keep = history & select
    if not keep.any():
      raise ValueError(f'No eligible rows in {start} to {end}')
    means = {}
    for name, step in [('curve_only', curve), ('friction_only', friction), ('both', curve + friction)]:
      means[name] = torque((base + step)[keep]).mean()
    yield dict(
      start=start,
      end=end,
      total=select.sum(),
      retained=keep.sum(),
      recorded=z.req.values[keep].mean(),
      mean_friction_input=frame.friction.values[keep].mean(),
      **means,
    )


if __name__ == '__main__':
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('ctrl', type=Path)
  p.add_argument('fit', type=Path)
  p.add_argument('--interval', nargs=2, type=float, action='append', required=True)
  args = p.parse_args()
  params = json.loads(args.fit.read_text())
  results = audit(pd.read_parquet(args.ctrl), np.array(params['models']['split']), args.interval)
  print(pd.DataFrame(results).to_csv(index=False), end='')
