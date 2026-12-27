from math import expm1
from types import SimpleNamespace

import pytest

from opendbc.car import structs
from opendbc.car.mazda.tests.test_ti2_steering_replay import _compare_step, _controller
from opendbc.car.mazda.ti2_steering import Ti2SteeringReplay
from opendbc.car.mazda.values import CAR
from openpilot.cereal import messaging
from openpilot.starpilot.car.mazda.centered_feedforward import CenteredFeedforward, LIMIT, speed_weight
from openpilot.starpilot.lateral.tests.test_mazda_ti2_low_speed import controller

STEP_NS = 10_000_000
START_NS = 1_000_000_000


@pytest.mark.parametrize("speed,weight", [(9., 0.), (10., 0.), (11., .5), (12., 1.), (25., 1.), (33.5, 1.), (34.25, .5), (35., 0.), (36., 0.)])
def test_speed_envelope(speed, weight):
  assert speed_weight(speed) == weight


def test_centered_json_math_and_filter_initialization():
  model = CenteredFeedforward()
  assert model.update(START_NS, 28., .5, -.024, .45, available=True) == 0.
  assert model.filters == (.5, -.024 * 9.81, -.024 * 9.81, .45, .45)
  t = START_NS + 17_000_000
  correction = model.update(t, 28., -.7, .017, -.25, available=True)
  expected_states = (
    .5 + (-.7 - .5) * -expm1(-.017 / .2),
    -.024 * 9.81 + (.017 + .024) * 9.81 * -expm1(-.017 / .4),
    -.024 * 9.81 + (.017 + .024) * 9.81 * -expm1(-.017 / 4.),
    .45 + (-.25 - .45) * -expm1(-.017 / .4),
    .45 + (-.25 - .45) * -expm1(-.017 / 10.),
  )
  assert model.filters == pytest.approx(expected_states, abs=1e-14)

  # Independent oracle for the frozen centered.json profile and the uneven 17 ms interval.
  p, b, h, o, m = expected_states
  s = (25. - 18.) / 8.
  size = h * h / (h * h + .15**2)
  expected = (p * .2814988998652855 - b * .24532706378404032 + h * .34512086438551504 +
              o * .14369171127610503 - (o - m) * .04136142711831925 + m * s * .20499599515894568 +
              size * .20214765494379403 + size * s * .26305385840101303)
  assert correction == pytest.approx(expected * .017 / .65, abs=1e-14)
  model.update(t + 40_000_000, 28., 0., .02, 0., available=True)
  assert model.filters == (0., .02 * 9.81, .02 * 9.81, 0., 0.)
  assert model.ramp == 0.
  model.reset()
  assert model.update(t + 50_000_000, 28., 0., 0., 0., available=True) == 0.
  assert model.filters == (0.,) * 5


class LiveSamples:
  def __init__(self):
    self.logMonoTime = {"vehicleParameters": START_NS}
    self.seen = {"vehicleParameters": True}
    self.outer_valid = True
    self.lp = messaging.new_message("vehicleParameters").vehicleParameters
    self.lp.valid = True
    self.lp.roll, self.lp.angleOffsetDeg = .025, -.65
    self.lp.steerRatio, self.lp.stiffnessFactor = 15., 1.

  def __getitem__(self, key):
    assert key == "vehicleParameters"
    return self.lp.as_reader()

  def all_checks(self, names):
    assert names == ["vehicleParameters"]
    return self.outer_valid


def test_no_vehicle_parameter_sample_uses_native_startup_defaults():
  model = CenteredFeedforward()
  sm = LiveSamples()
  sm.seen["vehicleParameters"] = False
  lp = model.vehicle_parameters(sm, START_NS, 15.59)
  assert not model.params_current
  assert (lp.roll, lp.angleOffsetDeg, lp.stiffnessFactor, lp.steerRatio) == pytest.approx((0., 0., 1., 15.59))


@pytest.mark.parametrize("fault", ["stale", "future", "missing", "inner", "transport", "nan", "infinity"])
def test_bad_live_parameter_falls_back_and_recovers_smoothly(fault):
  sm = LiveSamples()
  cs = structs.CarState(vEgo=22., canValid=True)
  model = CenteredFeedforward()
  for tick in range(80):
    now = START_NS + tick * STEP_NS
    sm.logMonoTime["vehicleParameters"] = now
    model.apply(0., cs, 2., model.vehicle_parameters(sm, now, 15.))
  previous = model.correction
  assert abs(previous) > .35
  now += STEP_NS
  sm.logMonoTime["vehicleParameters"] = now
  sm.lp.roll, sm.lp.angleOffsetDeg = .30, 20.
  if fault == "stale":
    sm.logMonoTime["vehicleParameters"] -= 100_000_001
  elif fault == "future":
    sm.logMonoTime["vehicleParameters"] += 1
  elif fault == "missing":
    sm.seen["vehicleParameters"] = False
  elif fault == "inner":
    sm.lp.valid = False
  elif fault == "transport":
    sm.outer_valid = False
  elif fault == "nan":
    sm.lp.roll = float("nan")
  else:
    sm.lp.angleOffsetDeg = float("inf")
  repaired = model.vehicle_parameters(sm, now, 15.)
  assert repaired.roll == pytest.approx(.025) and repaired.angleOffsetDeg == pytest.approx(-.65)
  request = model.apply(0., cs, -2., repaired)
  assert not model.params_current and not model.valid and model.filters is None
  assert 0. < abs(request) < abs(previous)
  assert abs(model.correction - previous) <= LIMIT * .01 / .65 + 1e-12
  previous = model.correction
  now += STEP_NS
  sm = LiveSamples()
  sm.logMonoTime["vehicleParameters"] = now
  model.apply(0., cs, -2., model.vehicle_parameters(sm, now, 15.))
  assert model.valid and model.ramp == 0.
  assert abs(model.correction - previous) <= LIMIT * .01 / .65 + 1e-12
  for _ in range(1, 70):
    now += STEP_NS
    model.update(now, 22., float("nan"), 0., 0., available=True)
  assert model.correction == 0.


@pytest.mark.parametrize("speed", [5., 10., 18., 33.5, 35.])
def test_original_equivalence_and_native_feedforward_boundary(speed):
  original, original_policy, vm = controller()
  candidate, candidate_policy, _ = controller()
  assert original_policy.centered_feedforward is candidate_policy.centered_feedforward is None
  model = candidate_policy.centered_feedforward = CenteredFeedforward()
  cs = structs.CarState(vEgo=speed, steeringAngleDeg=-2.2, canValid=True)
  lp = SimpleNamespace(roll=-.024, angleOffsetDeg=.3)
  for tick in range(100):
    model.now_ns = START_NS + STEP_NS * tick
    model.params_current = tick >= 70
    curvature = (-1. if tick < 80 else 1.) * .0006
    active = tick != 99
    # Freeze I in both arms to isolate the change in F, as in the recorded A/B windows.
    ref, _, ref_log = original.update(active, cs, vm, lp, True, curvature, False, .38)
    trial, _, trial_log = candidate.update(active, cs, vm, lp, True, curvature, False, .38)
    if tick <= 70 or speed in (5., 10., 35.) or not active:
      assert ref == trial
      assert ref_log.to_bytes() == trial_log.to_bytes()
    else:
      assert trial_log.f == pytest.approx(ref_log.f - model.correction, abs=1e-7)
      assert (trial_log.p, trial_log.i, trial_log.d) == (ref_log.p, ref_log.i, ref_log.d)
      assert abs(trial) <= candidate.steer_max
  assert model.filters is None and model.correction == 0.


@pytest.mark.parametrize("direction", [-1, 1])
def test_ti2_limits_saturation_reversal_and_override(direction):
  ctrl, policy, vm = controller()
  ti2 = _controller(CAR.MAZDA_3_2019)
  replay = Ti2SteeringReplay(ti2.ccp, next_frame=0, previous_raw=0, history=())
  model = policy.centered_feedforward = CenteredFeedforward()
  cs = structs.CarState(vEgo=24., canValid=True)
  lp = SimpleNamespace(roll=0., angleOffsetDeg=0.)
  raw = []
  for tick in range(650):
    now = START_NS + STEP_NS * tick
    plan = (direction if tick < 245 else -direction) * 15.
    cs.steeringPressed = 230 <= tick < 245
    model.now_ns, model.params_current = now, True
    active = tick != 620
    output, _, _ = ctrl.update(active, cs, vm, lp, cs.steeringPressed, plan / cs.vEgo**2, False, .38)
    assert abs(model.correction) <= LIMIT
    assert abs(output) <= ctrl.steer_max
    driver = direction * 1600. if cs.steeringPressed else 0.
    raw.append(_compare_step(ti2, replay, now, output, driver=driver, pressed=cs.steeringPressed, active=active))
  assert abs(raw[0]) < 8000
  assert raw[229] == -direction * 8000
  assert abs(raw[230]) < 8000
  assert raw[600] == direction * 8000
  assert raw[620] == 0


def test_diagnostics_join_command_timestamp():
  model = CenteredFeedforward()
  sm = LiveSamples()
  cs = structs.CarState(vEgo=22., canValid=True)
  model.apply(.2, cs, .5, model.vehicle_parameters(sm, START_NS, 15.))
  msg = messaging.new_message("starpilotLateralState")
  model.write_diagnostics(msg.starpilotLateralState, START_NS + 1)
  data = msg.starpilotLateralState.mazda3CenteredFeedforward
  assert data.version == 1 and data.carControlMonoTime == START_NS + 1
  assert data.vehicleParametersMonoTime == START_NS and data.liveParametersCurrent and data.featuresValid
  assert tuple(data.features) == model.features and data.correction == 0.
