"""Desktop unit tests. Run with python -m unittest checks in this directory."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from compare import curve_table, develop, score
from curves import VARIANTS, design, fit, phase, predict, torque
from events import audit
from observations import half_gap, matched, nearest, valid_history
from timing import STEP, correlation, windows


def recording(offset=0.0):
  t = np.arange(3000) * 0.01
  plan = 0.9 * np.sin(t * 2 + offset)
  bank = 0.10 * np.sin(t / 4.0)
  f = plan - bank + 0.4785 * np.sin(3 * t)
  req = torque(f)
  ctrl = pd.DataFrame(
    {
      't': t,
      'speed': 21.0,
      'plan': plan,
      'gyro': np.sin(np.floor(t * 20) / 20 * 2 - 0.8),
      'f': f,
      'off': 0.0,
      'bank': bank,
      'clean': True,
      'quiet': True,
      'req': req,
      'recon': req,
      'delay': 0.46,
      'sat': False,
      'angle': plan * 5,
    }
  )
  ti = pd.DataFrame({'t': t + 0.032, 'ti': req, 'host': req, 'clean': True})
  return ctrl, ti


class TestReplay(unittest.TestCase):
  def test_symmetry_and_transition(self):
    plan = np.linspace(-2.0, 2.0, 51)
    past = plan * 0.6
    np.testing.assert_allclose(phase(plan, past), phase(-plan, -past))
    self.assertTrue(np.all(phase(plan, past) >= 0))
    self.assertTrue(np.all(phase(plan, 2 * plan) <= 0))
    self.assertEqual(phase(0.0, 2.0), 0.0)
    self.assertEqual(phase(0.3, 0.3), 0.0)
    np.testing.assert_allclose(torque(plan), -torque(-plan), atol=1e-12)

  def test_history_and_clock(self):
    t = np.arange(1500) * 0.01
    ok = np.ones(len(t), dtype=bool)
    ok[520] = False
    good = valid_history(t, ok, 1.0, 0.3)
    self.assertTrue(good[450] and not good[510] and not good[590] and good[640])
    with self.assertRaises(ValueError):
      nearest(np.array([0.1, 0.1]), t)

  def test_missing_or_repeated_ti(self):
    z, ti = recording()
    partial = ti.iloc[::2].copy()
    partial.loc[partial.index % 4 == 0, 'ti'] = np.nan
    a = matched(z, partial, 'd')
    self.assertGreater(len(a), 100)
    self.assertTrue(a.t.is_unique)
    self.assertTrue(np.all(np.rint(a.t * 100) % 4 == 2))
    self.assertFalse(a.ti.isna().any())
    np.testing.assert_allclose(a.ti, a.request)

  def test_past_only_curve_features(self):
    z, ti = recording()
    a = matched(z, ti, 'a')
    z.loc[z.t >= 16.0, ['plan', 'bank', 'off']] = -2.0
    b = matched(z, ti, 'a')
    for k in VARIANTS:
      np.testing.assert_allclose(design(a[a.t < 16.0], k), design(b[b.t < 16.0], k))

  def test_monotone_endpoint_curves(self):
    for sign in (-1.0, 1.0):
      table = pd.concat(curve_table(np.full(25, sign * 0.70)))
      for key in ('buildup', 'letdown'):
        self.assertTrue((table.groupby('speed')[key].diff().dropna() > 0).all())
        self.assertTrue((abs(table.loc[table.accel.eq(0), key]) < 1e-12).all())

  def test_gap_requires_both_directions(self):
    m = pd.DataFrame({'net': [0.48] * 12, 'movement': [1.0] * 6 + [-1.0] * 6, 'speed': 16.0, 'lag': 0.4, 'drive': 'one', 'output': [0.4] * 6 + [0.1] * 6})
    self.assertAlmostEqual(half_gap(m).gap.iloc[0], 0.15)
    self.assertTrue(half_gap(m.iloc[:6]).empty)

  def test_fit_recovers_friction(self):
    z, ti = recording()
    a = matched(z, ti, 'a')
    a['ti'] = torque(a.centered - 0.27 * a.friction)
    a['train'] = True
    beta = fit(a, 'friction')
    self.assertAlmostEqual(beta[0], -0.27, delta=0.02)
    self.assertLess(np.mean(abs(predict(a, 'friction', beta) - a.ti)), 0.003)

  def test_known_lag_and_stale_yaw(self):
    x = np.random.default_rng(331).standard_normal(158)
    lag = int(0.4 / STEP)
    y = np.r_[np.zeros(lag), x[:-lag]]
    self.assertEqual(correlation(x, y, 0.15).argmax(), lag)
    z, ti = recording()
    self.assertTrue(list(windows(z, ti, 'a')))
    z.gyro = 0.1
    self.assertFalse(list(windows(z, ti, 'a')))

  def test_event_baseline_and_gap(self):
    z, _ = recording()
    z = z.assign(mode=1, ok=1, ramp=1.0, corr=0.0, p=0.0, i=0.0, der=0.0)
    item = next(audit(z, np.zeros(25), [(10.0, 11.0)]))
    self.assertEqual(item['retained'], 100)
    self.assertAlmostEqual(item['recorded'], item['both'])
    z.loc[z.t.between(9.8, 11.0), 'clean'] = False
    with self.assertRaises(ValueError):
      next(audit(z, np.zeros(25), [(10.0, 11.0)]))

  def test_separate_drives(self):
    with tempfile.TemporaryDirectory() as path:
      root = Path(path)
      for k, d in enumerate(('A', 'B', 'C')):
        a = matched(*recording(k * 0.1), d)
        a.to_parquet(root / f'{d}.parquet', index=False)
      develop(root, root, ['A', 'B'])
      with self.assertRaises(ValueError):
        score(root, root, ['A'])
      score(root, root, ['C'])
      table = pd.read_csv(root / 'test.csv')
      self.assertEqual(set(table.drive), {'C', 'pooled'})
      self.assertTrue(np.all(np.isfinite(table.rmse)))


if __name__ == '__main__':
  unittest.main()
