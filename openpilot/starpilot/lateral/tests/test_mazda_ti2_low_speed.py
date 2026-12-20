from types import SimpleNamespace

import numpy as np
import pytest

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.mazda.interface import CarInterface
from opendbc.car.mazda.values import CAR
from opendbc.car.vehicle_model import VehicleModel
from openpilot.selfdrive.controls.lib.latcontrol_torque import LatControlTorque
from openpilot.starpilot.lateral.controller_selection import ControllerMode
from openpilot.starpilot.lateral.torque_extension import selected_policy


def controller(car=CAR.MAZDA_3_2019):
  cp = CarInterface.get_params(car, gen_empty_fingerprint(), [], False, False, False).as_reader()
  control = LatControlTorque(cp, CarInterface(cp), .01, controller_mode=ControllerMode.STARPILOT)
  return control, selected_policy(control), VehicleModel(cp)


@pytest.mark.parametrize('side', (-1, 1))
@pytest.mark.parametrize('speed,angle,curvature,delayed,jerk,integral,expected_p,expected_f,counts', (
  (2.37959456, -77.5, .07750122, .04878465, .62979007, .07350463, .60543, .82362, -4006),
  (2.01935101, -212., .06165602, .07750122, -.02790473, .08922070, -.00648, -.17362, 592),
  (1.85912967, -284.7, .06850566, .06596876, -.05394302, .08922070, -.23562, -.30949, 2364),
))
def test_ti2_braking_turn(side, speed, angle, curvature, delayed, jerk, integral, expected_p, expected_f, counts):
  # Independent snapshots of turn-in, sign reversal and peak angle. Preserve the observed I term.
  control, policy, vm = controller()
  vm.update_params(.99697888, 18.04413795)
  cs = structs.CarState(vEgo=speed, steeringAngleDeg=side * angle, brakePressed=True)
  params = SimpleNamespace(angleOffsetDeg=side * -.46087858, roll=side * .010166216)
  delay = .379999995
  policy.curvature_buffer[-int(delay / control.dt)] = side * delayed
  policy.jerk_filter.x = side * jerk
  control.pid.i = side * integral
  torque, _, log = policy.update(True, cs, vm, params, True, side * curvature, False, delay)
  assert log.active
  assert log.p == pytest.approx(side * expected_p, abs=.0001)
  assert log.f == pytest.approx(side * expected_f, abs=.0001)
  assert log.i == pytest.approx(side * integral)
  assert torque * 8000 == pytest.approx(side * counts, abs=1)


@pytest.mark.parametrize('car', (CAR.MAZDA_3_2019, CAR.MAZDA_CX_30, CAR.MAZDA_3_2023))
@pytest.mark.parametrize('speed', (.5, 1., 3., 9.999, 10., 10.001, 15., 25.))
def test_ti2_pid_scope_and_continuity(car, speed):
  control, policy, vm = controller(car)
  cs = structs.CarState(vEgo=speed)
  params = SimpleNamespace(angleOffsetDeg=0., roll=0.)
  curvature = .002 / speed**2
  policy.curvature_buffer[-38] = curvature
  _, _, log = policy.update(True, cs, vm, params, False, curvature, False, .38)
  numerator = np.interp(speed, (0., 10., 20., 30.), (12., 10.5, 8., 5.))
  extra = (numerator / max(speed, 1.))**2
  if car == CAR.MAZDA_3_2019 and speed < 10:
    extra = 1.1025
  assert log.p == pytest.approx((.6 + extra) * .002)
  assert log.i == pytest.approx(.35 * .01 * log.error)
  policy.update(False, cs, vm, params, False, 0., False, .38)
  assert control.pid.i == 0.


@pytest.mark.parametrize('side', (-1, 1))
@pytest.mark.parametrize('integral', (1.2, 3.0))
def test_ti2_opposing_bias_cannot_flip_command(side, integral):
  control, policy, vm = controller()
  cs = structs.CarState(vEgo=2.)
  params = SimpleNamespace(angleOffsetDeg=0., roll=0.)
  curvature = side * .05 / cs.vEgo**2
  policy.curvature_buffer[-38] = curvature
  control.pid.i = -side * integral
  torque, _, log = policy.update(True, cs, vm, params, True, curvature, False, .38)
  original_p = side * .05 * (.6 + (11.7 / 2.)**2)
  bias = log.f + log.i
  original = original_p + bias
  # The original P overcomes the first opposing bias but cannot overcome the second.
  assert original * side * (1 if integral == 1.2 else -1) > 0
  assert torque * original < 0  # Mazda converts positive lateral acceleration to negative torque.
  assert abs(log.p + bias) <= abs(original) + 1e-6
  if integral == 1.2:
    assert log.p + bias == pytest.approx(side * .05 * 1.7025, abs=1e-6)
  else:
    assert log.p == pytest.approx(original_p)
