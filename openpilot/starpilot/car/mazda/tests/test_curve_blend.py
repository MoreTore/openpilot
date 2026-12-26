import math
import unittest

from openpilot.cereal import log
from openpilot.starpilot.car.mazda.curve_blend import CurveBlend, POOLED, SPEEDS, TURNING, UNWINDING, blend, curve, speed_curve
from openpilot.starpilot.car.mazda.curve_shadow import MAX_AGE_MS, Shadow


class TestCurveBlend(unittest.TestCase):
  def test_anchors_endpoints_and_continuity(self):
    for bank in (POOLED, TURNING, UNWINDING):
      for v, params in zip(SPEEDS, bank, strict=True):
        for x in (-2., -.2, 0., .2, 2.):
          expected = curve(params, x)
          self.assertAlmostEqual(speed_curve(bank, v, x), expected)
          self.assertAlmostEqual(speed_curve(bank, v - .0001, x), expected, places=8)
          self.assertAlmostEqual(speed_curve(bank, v + .0001, x), expected, places=8)
          self.assertAlmostEqual(speed_curve(bank, v, -x), -expected)
      self.assertEqual(speed_curve(bank, 1., .4), curve(bank[0], .4))
      self.assertEqual(speed_curve(bank, 55., .4), curve(bank[-1], .4))
      self.assertEqual(speed_curve(bank, 37.5, .4), curve(POOLED[-1], .4))
    self.assertAlmostEqual(blend(22.5, .18, 0., 1.), -.15103, delta=.001)

  def test_live_center_and_reversal(self):
    for dt in (.01, .05):
      c = CurveBlend()
      prev = 0.
      trace = []
      for i in range(round(1. / dt) + 1):
        t = i * dt
        # All raw angles stay negative even though distance from center rises, then falls.
        deg = 4. * min(t, 1. - t)
        r = c.update(t, 21. + t, -2.3 + deg, -2.3, .3, .25 * deg)
        assert r is not None
        self.assertGreaterEqual(min(r.entering, r.leaving), 0.)
        self.assertLessEqual(r.entering + r.leaving, 1. + 1e-12)
        self.assertLessEqual(abs(prev - r.command), 2. * dt + 1e-9)
        self.assertLessEqual(abs(r.command), 1.)
        prev = r.command
        trace.append(r)
      self.assertGreater(trace[len(trace) // 2].entering, .99)
      self.assertGreater(trace[-1].leaving, .99)
      self.assertGreater(trace[len(trace) // 2].turn_ff_weight, .54)
      self.assertGreater(trace[-1].unwind_ff_weight, .54)
      self.assertEqual(trace[1].entering, 0.)

  def test_straight_and_fixed_target_do_not_reinforce_wheel_motion(self):
    c = CurveBlend()
    for i in range(3000):
      r = c.update(i * .01, 22., math.sin(i / 5.), 0., 0., 0.)
      assert r is not None
      self.assertEqual(r.command, 0.)
    for i in range(3000, 3200):
      r = c.update(i * .01, 22., math.sin(i / 5.), 0., .15, .15)
      assert r is not None
      if i > 3010:
        self.assertEqual(r.feedforward, speed_curve(POOLED, 22., .15))

  def test_resets_and_anti_windup(self):
    c = CurveBlend()
    for i in range(100):
      c.update(i * .01, 10., i, 0., 0., 6.)
    self.assertAlmostEqual(c.command, 1.)
    self.assertEqual(c.integral, 0.)
    for stamp in (2., 2., 1.):
      r = c.update(stamp, 10., 0., 0., 0., .5)
      assert r is not None
      self.assertEqual((r.command, r.entering, r.leaving), (0., 0., 0.))
    for field in range(6):
      args = [4., 10., 1., 0., .1, .2]
      args[field] = math.nan
      self.assertIsNone(c.update(*args))
      self.assertFalse(c.history)
    self.assertIsNone(c.update(4., 0., 0., 0., 0., .5))
    self.assertIsNone(c.update(4., 10., 0., 0., 0., .5, preview_s=.6))

  def test_explicit_preview_only(self):
    current, preview = CurveBlend(), CurveBlend()
    for i in range(61):
      x = .5 if i >= 40 else 0.
      a = current.update(.01 * i, 22., 0., 0., 0., x)
      b = preview.update(.01 * i, 22., 0., 0., 0., x, preview_s=.5)
      assert a is not None and b is not None
    self.assertGreater(a.command, 0.)
    self.assertEqual(b.command, 0.)


class Samples(dict):
  def __init__(self):
    super().__init__()
    self.events = []
    self.valid = dict.fromkeys(MAX_AGE_MS, True)
    self.logMonoTime = dict.fromkeys(MAX_AGE_MS, 10**9)
    for key in MAX_AGE_MS:
      event = log.Event.new_message()
      self.events.append(event)
      self[key] = event.init(key)
    self["carParams"].carFingerprint = "MAZDA_3_2019"
    self["carParams"].brand = "mazda"
    self["carParams"].lateralTuning.init("torque")
    self["carState"].canValid = True
    self["carState"].vEgo = 20.
    self["carControl"].latActive = True
    self["carControl"].actuators.curvature = -.001
    self["carControl"].actuators.torque = .34
    self["carOutput"].actuatorsOutput.torque = .32
    self["vehicleParameters"].valid = True
    self["vehicleParameters"].angleOffsetDeg = -2.
    self["extrinsicsCalibration"].rpyCalib = [0., 0., 0.]
    self["extrinsicsCalibration"].calStatus = "calibrated"
    dm = self["deviceMotion"]
    dm.timestamp = 10**9
    dm.angularVelocityDevice.valid = dm.orientationNED.valid = True
    dm.angularVelocityDevice.z = -.02
    dm.inputsOK = dm.sensorsOK = dm.posenetOK = True


class TestShadow(unittest.TestCase):
  def test_fork_signs_and_read_only(self):
    sm = Samples()
    # Live subscribers receive readers. Accessing an unset nested field on
    # a Cap'n Proto builder would allocate its default value during the read.
    for e in sm.events:
      sm[e.which()] = getattr(e.as_reader(), e.which())
    before = [e.to_dict() for e in sm.events]
    row = Shadow().sample(sm, 10**9)
    assert row is not None
    for i, x in [(2, .4), (3, .4), (8, .34), (9, .32)]:
      self.assertAlmostEqual(row[i], x)
    self.assertEqual([e.to_dict() for e in sm.events], before)

  def test_stale_wrong_car_override_invalid_inputs(self):
    s = Shadow()
    for k in MAX_AGE_MS:
      sm = Samples()
      sm.logMonoTime[k] -= MAX_AGE_MS[k] * 1_000_000 + 1
      self.assertIsNone(s.sample(sm, 10**9))
    for key, attr, val in [("carState", "steeringPressed", True), ("carControl", "latActive", False),
                           ("carParams", "carFingerprint", "MAZDA_CX_30"), ("vehicleParameters", "angleOffsetValid", False),
                           ("deviceMotion", "inputsOK", False), ("deviceMotion", "timestamp", 0),
                           ("extrinsicsCalibration", "calStatus", "uncalibrated")]:
      sm = Samples()
      self.assertIsNotNone(s.sample(sm, 10**9))
      setattr(sm[key], attr, val)
      self.assertIsNone(s.sample(sm, 10**9))
      self.assertFalse(s.model.history)
