import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from opendbc.car import gen_empty_fingerprint
from opendbc.car.lateral import get_friction
from opendbc.car.mazda.interface import CarInterface
from opendbc.car.mazda.values import CAR
from opendbc.car.vehicle_model import VehicleModel
from openpilot.cereal import log
from openpilot.common.params import Params
from openpilot.selfdrive.controls.lib.latcontrol_torque import LatControlTorque
from openpilot.starpilot.lateral.generic_torque_policy import GenericTorquePolicy
from openpilot.starpilot.lateral.torque_extension import selected_policy


@pytest.mark.parametrize('speed,low_speed_response', [(12., 10.), (16., 9.)])
@pytest.mark.parametrize('direction', [-1., 1.])
def test_mazda_ti1_default_torque_matches_679_base_loop(speed, low_speed_response, direction):
  with patch.object(Params, 'get_bool', side_effect=lambda key: key == 'TorqueInterceptorEnabled'):
    cp = CarInterface.get_params(CAR.MAZDA_CX5, gen_empty_fingerprint(), [], False, False, False)
  ci = CarInterface(cp)
  vm = VehicleModel(cp)
  dt, delay = .01, .335
  controller = LatControlTorque(cp.as_reader(), ci, dt)
  assert isinstance(selected_policy(controller), GenericTorquePolicy)
  params = log.VehicleParameters.new_message()

  # 6.7.9 primes the curvature history while inactive. The stored curvature is
  # converted to acceleration at the current speed, including after a speed change.
  previous_speed = 11.
  previous_curvature = direction * .008 / previous_speed**2
  state = SimpleNamespace(vEgo=previous_speed, steeringAngleDeg=0., steeringPressed=False)
  for _ in range(40):
    output, _, report = controller.update(False, state, vm, params, False, previous_curvature, False, delay)
    assert output == 0. and not report.active

  state.vEgo = speed
  desired_acceleration = direction * .018
  output, _, report = controller.update(True, state, vm, params, False, desired_acceleration / speed**2, False, delay)

  # Reference calculation for the first active sample from 59b8fe1254.
  expected_acceleration = previous_curvature * speed**2
  jerk_filter_alpha = dt / (dt + 1 / (2 * math.pi * 1.2))
  expected_jerk = jerk_filter_alpha * (desired_acceleration - expected_acceleration) / delay
  assert abs(expected_jerk) < .18  # Near-center jerk stays within the friction deadzone.
  expected_setpoint = expected_acceleration + expected_jerk * delay
  expected_error = expected_setpoint * (1 + (low_speed_response / speed)**2 / .6)
  p = .6 * expected_error
  i = .35 * dt * expected_error
  f = desired_acceleration + get_friction(expected_error, 0., .30, controller.torque_params)
  expected_output = -ci.torque_from_lateral_accel()(p + i + f, controller.torque_params)

  assert report.active
  assert report.desiredLateralAccel == pytest.approx(expected_setpoint)
  assert report.desiredLateralJerk == pytest.approx(expected_jerk)
  assert (report.p, report.i, report.f) == pytest.approx((p, i, f))
  assert output == pytest.approx(expected_output)
