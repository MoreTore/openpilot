"""Convert locally decoded Mazda3 recordings into desktop evaluation tables."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from observations import half_gap, matched, observed
from timing import summary, windows


def prepare(src, out, drives):
  out.mkdir(exist_ok=True, parents=True)
  timing, pairs, checks = [], [], []
  for d in drives:
    z = pd.read_parquet(src / f'{d}-ctrl.parquet')
    ti = pd.read_parquet(src / f'{d}-ti.parquet')
    rows = matched(z, ti, d)
    if not len(rows):
      raise ValueError(f'No matched observations for {d}')
    rows.to_parquet(out / f'{d}.parquet', index=False)
    for lag in [0.0, 0.30, 0.40, 0.46, 0.55]:
      obs = observed(z, ti, d, lag)
      pairs.append(half_gap(obs))
      if lag == 0.40:
        obs.to_parquet(out / f'{d}-motion.parquet', index=False)
    timing.extend(windows(z, ti, d))
    checks.append(
      {
        'drive': d,
        'matched': len(rows),
        'usable': rows.train.sum(),
        'live_s': rows.delay.median(),
        'friction_p99': abs(rows.friction).quantile(0.99),
        'estimate_s': z.ld[z.clean].median() if 'ld' in z else np.nan,
      }
    )
    print(checks[-1], flush=True)
  pd.DataFrame(checks).to_csv(out / 'coverage.csv', index=False)
  cells = pd.concat(pairs, ignore_index=True)
  cells['wgap'] = cells.gap * cells.weight
  by_drive = cells.groupby(['drive', 'lag'])[['wgap', 'weight']].sum()
  by_drive['half_gap'] = by_drive.wgap / by_drive.weight
  by_drive.to_csv(out / 'direction.csv')
  if timing:
    data = pd.DataFrame(timing)
    data.to_csv(out / 'windows.csv', index=False)
    summary(data).to_csv(out / 'delays.csv', index=False)


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('source', type=Path)
  parser.add_argument('out', type=Path)
  parser.add_argument('drives', nargs='+')
  args = parser.parse_args()
  prepare(args.source, args.out, args.drives)
