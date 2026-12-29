"""Visualize measured hysteresis separately from the fitted feedforward curves."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

INK, TEXT, BLUE, ORANGE, GRID = '#132f46', '#466074', '#006bbb', '#d05c13', '#d9e4eb'


def plot(tables, out, drives):
  motion = pd.concat([pd.read_parquet(tables / f'{d}-motion.parquet') for d in drives], ignore_index=True)
  curves = pd.read_csv(out / 'curves.csv')
  fit = json.loads((out / 'fit.json').read_text())
  plt.rcParams.update(
    {
      'font.size': 10,
      'text.color': INK,
      'axes.labelcolor': TEXT,
      'xtick.color': TEXT,
      'ytick.color': TEXT,
      'axes.spines.top': False,
      'axes.spines.right': False,
      'axes.edgecolor': GRID,
    }
  )
  fig, grid = plt.subplots(3, 4, figsize=(15.5, 10.5), gridspec_kw={'height_ratios': [1.25, 1.0, 0.62]})
  fig.subplots_adjust(left=0.074, right=0.979, top=0.826, bottom=0.109, hspace=0.57, wspace=0.22)
  fig.text(0.052, 0.953, 'Mazda3  /  Steering effort on entry and exit', size=21, weight='bold')
  fig.text(
    0.052,
    0.917,
    'Top panels show interceptor measurements 0.40 s before the yaw observation. Lower panels show the fitted curves in isolation.',
    color=TEXT,
    size=12,
  )
  handles = [
    Line2D([0], [0], color=color, lw=2.5, ls=ls, label=name)
    for name, color, ls in [('Build-up', BLUE, '-'), ('Let-down', ORANGE, '-'), ('Centered v1', INK, '--'), ('Original', '#8796a0', ':')]
  ]
  fig.legend(handles=handles, loc='center left', bbox_to_anchor=(0.045, 0.882), ncol=4, frameon=False, fontsize=11)
  for col, ((speed, c), (lo, hi)) in enumerate(zip(curves.groupby('speed'), [(10, 15), (15, 21), (21, 27), (27, 35)], strict=True)):
    obs, model, diff = grid[:, col]
    subset = motion[(motion.speed >= lo) & (motion.speed < hi)]
    obs.set_title(f'{lo * 3.6:g}–{hi * 3.6:g} km/h', fontsize=12, weight='bold', pad=10)
    for ax in [obs, model, diff]:
      ax.set_xlim(-2.25, 2.25)
      ax.set_xticks(range(-2, 3))
      ax.set_axisbelow(True)
      ax.grid(color=GRID, linewidth=0.65)
      ax.axhline(0, color='#94a7b6', lw=0.8)
      ax.axvline(0, color='#94a7b6', lw=0.8)
    for ax in [obs, model]:
      ax.set_ylim(-1.0, 1.0)
      ax.set_yticks([-0.8, -0.4, 0.0, 0.4, 0.8])
    model.set_title(f'Fit at {speed * 3.6:g} km/h', fontsize=11, weight='bold')
    obs.set_xlabel('Yaw × speed − bank  (m/s²)')
    model.plot(c.accel, c.original, ':', color='#8796a0', lw=2.0)
    model.plot(c.accel, c.centered, '--', color=INK, lw=1.65)
    for name, sign, color in [('buildup', 1.0, BLUE), ('letdown', -1.0, ORANGE)]:
      # Near zero, the direction of a turn is ambiguous. Leave a gap.
      x = subset[(subset.movement * np.sign(subset.net) == sign) & (abs(subset.net) >= 0.10)]
      obs.scatter(x.net, x.output, color=color, alpha=0.055, s=2.0, lw=0, rasterized=True)
      bins = x.groupby(np.floor(x.net / 0.15)).output.agg(['count', 'median'])
      bins = bins.reindex(np.arange(-15, 15))
      centers = (bins.index + 0.5) * 0.15
      obs.plot(centers, bins['median'].where((bins['count'] >= 20) & (abs(centers) >= 0.15)), 'o-', markersize=3, color=color, lw=1.9)
      model.plot(c.accel, c[name], lw=1.8, color=color)
      diff.plot(c.accel, 100.0 * (c[name] - c.centered), color=color, lw=2)
    diff.set_ylim(-7, 7)
    diff.set_yticks([-5, 0, 5])
    diff.set_xlabel('Planned acceleration  (m/s²)')
    if not col:
      obs.set_ylabel('Measured TI output')
      model.set_ylabel('Normalized feedforward')
      diff.set_ylabel('Change vs v1\n(% full scale)')
  fig.text(
    0.052,
    0.048,
    f'{len(drives)} drives   /   Dots are individual measurements. Lines above are medians in bins with at least 20 samples. '
    + 'Turn direction uses offset-corrected wheel movement.',
    fontsize=10,
    color=TEXT,
  )
  fig.text(
    0.052,
    0.023,
    'Fit shown at full phase weight, zero roll, zero angle offset and zero friction input. '
    + f'Fitted friction coefficient {fit["effective"]["split"]:.3f}. Replay cannot establish lane tracking.',
    fontsize=10,
    color=TEXT,
  )
  fig.savefig(out / 'curves.png', dpi=145)
  plt.close(fig)


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('tables', type=Path)
  parser.add_argument('out', type=Path)
  parser.add_argument('drives', nargs='+')
  args = parser.parse_args()
  plot(args.tables, args.out, args.drives)
