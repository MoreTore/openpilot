"""Batch-only comparison of trajectory-dependent Mazda3 curves on stored rows."""

import numpy as np
from scipy.optimize import lsq_linear

SPEED = np.array([12.0, 18.0, 24.0, 30.0])
KNOTS = np.array([0.0, 0.35, 1.0, 2.5])
GRID = np.arange(-8.0, 8.0, 0.01)
LOOKUP = 0.30 * np.tanh(2.3 * GRID) + 0.134 * GRID
VARIANTS = ('friction', 'shared', 'split_fixed', 'split')
FRICTION = 0.33


def torque(x):
  return np.clip(np.interp(x, GRID, LOOKUP), -1.0, 1.0)


def phase(plan, past):
  # Smooth, mirror-symmetric. Decays to neutral at center or constant demand.
  return np.tanh(plan / 0.25) * np.tanh((plan - past) / 0.16)


def basis(speed, plan):
  # Integrated segments give continuously joined curves with bounded slopes.
  segments = np.clip(abs(plan[:, None]) - KNOTS[:-1], 0.0, np.diff(KNOTS)) * np.sign(plan[:, None])
  weights = np.stack([np.interp(speed, SPEED, row) for row in np.eye(len(SPEED))], axis=1)
  return (weights[:, :, None] * segments[:, None, :]).reshape(len(speed), -1)


def design(data, variant):
  if variant not in VARIANTS:
    raise ValueError(variant)
  v, p, past = data.v.values, data.plan.values, data.past.values
  x = basis(v, p)
  parts = []
  if variant == 'shared':
    parts.append(x)
  if variant in ('split', 'split_fixed'):
    weight = 0.5 * (1.0 + phase(p, past)[:, None])
    parts.extend([x * weight, x * (1.0 - weight)])
  if variant != 'split_fixed':
    parts.append(data.friction.values[:, None])
  envelope = np.interp(v, [10.0, 12.0, 33.5, 35.0], [0.0, 1.0, 1.0, 0.0])
  return np.column_stack(parts) * envelope[:, None]


def fit(data, variant):
  # Equal total influence per training drive. Emphasize bends without deleting straights.
  z = data.loc[data.train].copy()
  w = 1.0 + 2.0 * (abs(z.plan) >= 0.35)
  w = (w / w.groupby(z.drive).transform('sum') / z.drive.nunique()).values
  x = design(z, variant)
  y, start = z.ti.values, z.centered.values
  if not len(z) or not np.isfinite(x).all() or not np.isfinite(start + y).all():
    raise ValueError('Invalid training rows')
  penalty = np.full(x.shape[1], 0.00020)
  bounds = np.full(x.shape[1], 0.70)
  if variant != 'split_fixed':
    penalty[-1] = 0.0005
    bounds[-1] = 1.0
  beta = np.zeros(x.shape[1])
  for _ in range(12):
    delta = x @ beta
    q = start + delta
    slope = 0.134 + 0.69 * (1.0 - np.tanh(2.3 * q) ** 2)
    diff = y - torque(q)
    ww = w / np.sqrt(1.0 + (diff / 0.18) ** 2)
    a = x.T @ ((ww * slope * slope)[:, None] * x) + np.diag(penalty)
    b = x.T @ (ww * slope * (diff + slope * delta))
    root = np.linalg.cholesky(a)
    res = lsq_linear(root.T, np.linalg.solve(root, b), bounds=(-bounds, bounds))
    if not res.success:
      raise ValueError(res.message)
    close = np.max(abs(beta - res.x)) < 1e-6
    beta = res.x
    if close:
      break
  return beta


def predict(data, variant, beta):
  return torque(data.centered.values + design(data, variant) @ beta)


def coefficient(variant, beta):
  return FRICTION * (1.0 + beta[-1]) if variant != 'split_fixed' else FRICTION
