"""Numerical parity and control-path checks for the fixed-friction curve residual."""
from types import SimpleNamespace

import pytest

from opendbc.car import structs
from openpilot.cereal import messaging
from openpilot.starpilot.car.mazda.centered_feedforward import CenteredFeedforward, adjust_feedforward, speed_weight
from openpilot.starpilot.car.mazda.directional_feedforward import LIMIT, split_fixed
from openpilot.starpilot.car.mazda.tests.test_centered_feedforward import LiveSamples, START_NS, STEP_NS
from openpilot.starpilot.lateral.tests.test_mazda_ti2_low_speed import controller


# Frozen values from desktop/curves.py design(rows, "split_fixed") @ fit["models"]["split_fixed"].
@pytest.mark.parametrize("speed,plan,past,expected", [
  (10., .8, .5, 0.),
  (11., .8, .5, .05383157657783653),
  (12., .8, .5, .10766315315567306),
  (15., .8, .5, .12627171253557468),
  (18., .8, .5, .1448802719154763),
  (21., .8, 1.1, .08897364765301158),
  (24., .8, 1.1, .01574998786306136),
  (27., .8, 1.1, .05939034191085624),
  (30., .8, 1.1, .10303069595865114),
  (33.5, .8, 1.1, .10303069595865114),
  (34.25, .8, 1.1, .05151534797932557),
  (35., .8, 1.1, 0.),
  (23., -.34, .32, .06763674034791765),
  (23., 0., -.7, 0.),
  (19., 3.1, 2.4, .18164694297402767),
  (19., -.55, .42, -.08271801831429709),
])
def test_frozen_fit(speed, plan, past, expected):
  delta, phase = split_fixed(speed, plan, past)
  mirror_delta, mirror_phase = split_fixed(speed, -plan, -past)
  assert mirror_phase == phase and mirror_delta == -delta
  assert abs(delta) <= LIMIT + 1e-14
  assert speed_weight(speed) * delta == pytest.approx(expected, abs=1e-14)


def test_phase_and_knot_transitions_are_continuous():
  for sign in (-1, 1):
    _, build = split_fixed(18., sign * .8, sign * .5)
    _, steady = split_fixed(18., sign * .8, sign * .8)
    _, unwind = split_fixed(18., sign * .8, sign * 1.1)
    assert build > steady == .5 > unwind
  epsilon = 1e-7
  for speed in (12., 18., 24., 30.):
    assert abs(split_fixed(speed + epsilon, 2., .3)[0] - split_fixed(speed - epsilon, 2., .3)[0]) < 1e-6
  for plan in (-2.5, -1., -.35, 0., .35, 1., 2.5):
    assert abs(split_fixed(20., plan + epsilon, .8)[0] - split_fixed(20., plan - epsilon, .8)[0]) < 1e-6
  assert split_fixed(20., 0., 2.5) == (0., .5)


def test_causal_history_reversal_and_gap():
  model = CenteredFeedforward(directional=True)
  for tick in range(85):
    plan = .5 if tick < 60 else -.7
    now = START_NS + tick * STEP_NS
    correction = model.update(now, 20., plan, 0., 0., available=True)
    if tick == 0:
      assert correction == 0.
    if tick >= 65:
      expected, weight = split_fixed(20., -.7, .5)
      assert model.directional.past == .5
      assert model.directional.build_weight == weight
      assert correction - model.blended == pytest.approx(expected)
  model.update(now + 50_000_000, 20., .3, 0., 0., available=True)
  assert model.directional.past == .3 and model.ramp == 0.
  assert len(model.directional.history) == 1
  model.reset()
  assert not model.directional.history and model.directional.blended == 0.


@pytest.mark.parametrize("invalid", ["stale", "nonfinite", "override"])
def test_invalid_inputs_clear_history_and_fade_residual(invalid):
  sm = LiveSamples()
  cs = structs.CarState(vEgo=18., canValid=True)
  model = CenteredFeedforward(directional=True)
  for tick in range(80):
    now = START_NS + tick * STEP_NS
    sm.logMonoTime["vehicleParameters"] = now
    model.apply(0., cs, -1.4, model.vehicle_parameters(sm, now, 15.))
  before = model.directional.blended
  assert before > 0.
  now += STEP_NS
  sm.logMonoTime["vehicleParameters"] = now - 200_000_000 if invalid == "stale" else now
  if invalid == "nonfinite":
    sm.lp.roll = float("inf")
  if invalid == "override":
    cs.steeringPressed = True
  request = model.apply(0., cs, 1., model.vehicle_parameters(sm, now, 15.))
  assert not model.valid and not model.directional.history
  assert model.directional.blended == pytest.approx(before - LIMIT * .01 / .65)
  assert request < 0.
  for tick in range(1, 70):
    model.update(now + tick * STEP_NS, 18., float("nan"), 0., 0., available=True)
  assert model.correction == model.directional.blended == 0.


def test_residual_applied_once_after_original_friction():
  v1, v1_policy, vm = controller()
  proposed, proposed_policy, _ = controller()
  base = v1_policy.centered_feedforward = CenteredFeedforward()
  trial = proposed_policy.centered_feedforward = CenteredFeedforward(directional=True)
  cs = structs.CarState(vEgo=18., canValid=True)
  lp = SimpleNamespace(roll=.01, angleOffsetDeg=.2)
  for tick in range(115):
    now = START_NS + tick * STEP_NS
    for model in (base, trial):
      model.now_ns, model.params_current = now, True
    curvature = (.5 if tick < 80 else -.8) / cs.vEgo**2
    _, _, ref_log = v1.update(True, cs, vm, lp, True, curvature, False, .46)
    _, _, trial_log = proposed.update(True, cs, vm, lp, True, curvature, False, .46)
    assert proposed.torque_params.friction == v1.torque_params.friction == pytest.approx(.33)
    assert trial_log.f == pytest.approx(ref_log.f - trial.weight * trial.directional.blended, abs=1e-7)
    assert (trial_log.p, trial_log.i, trial_log.d) == (ref_log.p, ref_log.i, ref_log.d)
  msg = messaging.new_message("starpilotLateralState")
  trial.write_diagnostics(msg.starpilotLateralState, now)
  data = msg.starpilotLateralState.mazda3CenteredFeedforward
  assert data.version == 3 and data.pastPlan == trial.directional.past
  assert data.correction == pytest.approx(base.correction + data.directionalCorrection)


def test_independent_pid_histories_through_saturation_and_recovery():
  base, _, _ = controller()
  split, _, _ = controller()
  limit = base.pid.neg_limit
  base.pid.i = split.pid.i = -.25
  extra = split_fixed(18., 2.5, 2.5)[0]
  for _ in range(35):
    first = base.pid.update(-1., speed=18., feedforward=limit + .95)
    second = split.pid.update(-1., speed=18., feedforward=adjust_feedforward(limit + .95, extra))
    assert first > limit
    assert second == limit
  assert base.pid.i < split.pid.i == -.25
  first = base.pid.update(.2, speed=18., feedforward=limit + 2.)
  second = split.pid.update(.2, speed=18., feedforward=adjust_feedforward(limit + 2., extra))
  assert base.pid.i < split.pid.i
  assert first > limit and second > limit
  assert abs(split.torque_from_lateral_accel(second, split.torque_params)) < 1.
