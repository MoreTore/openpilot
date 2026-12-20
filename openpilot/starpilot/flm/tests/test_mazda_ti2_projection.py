"""Offline tests for the command boundary of Mazda TI2 steering."""

from types import SimpleNamespace

import numpy as np
import pytest

from opendbc.car.mazda.interceptor_can import decode_ti2_command
from opendbc.car.mazda.interceptor_controller import CarController
from opendbc.car.mazda.interface import CarInterface
from opendbc.car.mazda.values import CAR, MazdaFlags
from opendbc.car.steering_projection import (
  inspect_projection, install_observer, normalized_applied_command, project_candidate,
  project_request, projection_from_dict, projection_to_dict,
)
from openpilot.starpilot.flm.evidence_hooks import applied_snapshot
from openpilot.starpilot.flm.tests.test_steering_projection import apply, control, set_state


def make_ti2(platform):
  cp = CarInterface.get_non_essential_params(platform)
  ci = CarInterface(cp)
  set_state(ci)
  ci.CS.lkas_allowed_speed = True
  ci.CS.acc = {'ACCEL_CMD': 2000, 'ACC_ENABLED': 0}
  return ci


@pytest.mark.parametrize('platform', [CAR.MAZDA_3_2019, CAR.MAZDA_3_2023])
@pytest.mark.parametrize('sign', [-1, 1])
def test_observer_preserves_controller_outputs_and_separates_command_evidence(platform, sign):
  ci, baseline = make_ti2(platform), make_ti2(platform)
  assert type(ci.CC) is CarController
  assert install_observer(ci)
  for request in (0.75,) * 80 + (0.1,) * 50 + (0.0,):
    cc = control(sign * request, active=request != 0)
    output, packets, witness = apply(ci, cc)
    expected, baseline_packets, _ = apply(baseline, cc)
    assert packets == baseline_packets
    assert output.to_dict() == expected.to_dict()
    if not cc.latActive:
      assert witness is None
      continue
    assert witness.codec_id == 'mazda.EPS_LKAS'
    assert witness.frame + 1 == ci.CC.frame
    assert (witness.can_address, witness.can_data, witness.can_bus) in packets
    assert decode_ti2_command((witness.can_address, witness.can_data, witness.can_bus)) == output.torqueOutputCan
    assert project_request(witness, cc.actuators.torque) == round(cc.actuators.torque * 8000)
    assert inspect_projection(ci, cc, output, witness) == (witness.unlimited_raw == witness.final_raw)
    assert project_candidate(witness, cc.actuators.torque) is None
    assert normalized_applied_command(witness) is None
    assert projection_to_dict(witness) is None
    assert projection_from_dict(witness._asdict()) is None

  cc = control(sign * .1)
  output, _, witness = apply(ci, cc)
  cs = ci.CS.out
  status = {'carControl': True, 'pandaStates': True}
  sm = SimpleNamespace(valid=status, alive=status, seen=status, logMonoTime={'carControl': 101})
  card = SimpleNamespace(CP=ci.CP, CI=ci, sm=sm)
  assert applied_snapshot(card, cc, cs, output, apply_ns=102, state_ns=100) is None
  ci.CC.learning_projection_observer.current = witness._replace(can_bus=2)
  assert inspect_projection(ci, cc, output, ci.CC.learning_projection) is None
  assert decode_ti2_command((0x249, witness.can_data[:-1], 1)) is None
  assert decode_ti2_command((0x249, bytes(8), 1)) is None
  bad_checksum = witness.can_data[:-1] + bytes([witness.can_data[-1] ^ 1])
  assert decode_ti2_command((0x249, bad_checksum, 1)) is None


def test_observer_keeps_original_request_when_driver_override_tapers_command():
  ci = make_ti2(CAR.MAZDA_3_2019)
  assert install_observer(ci)
  cc = control(.15)
  for _ in range(10):
    apply(ci, cc)
  set_state(ci, driver=-1600, pressed=True)
  output, _, witness = apply(ci, cc)
  assert witness.unlimited_raw == 1200
  assert witness.final_raw == output.torqueOutputCan == 1120
  assert inspect_projection(ci, cc, output, witness) is False


def test_interceptor_gen1_does_not_gain_ti2_support():
  cp = CarInterface.get_non_essential_params(CAR.MAZDA_CX5_2022)
  cp.flags |= MazdaFlags.TORQUE_INTERCEPTOR.value
  ci = CarInterface(cp)
  assert type(ci.CC) is CarController
  assert not install_observer(ci)


def test_mazda_3_2019_keeps_sigmoid_linear_interpolation():
  ci = make_ti2(CAR.MAZDA_3_2019)
  tune = ci.CP.lateralTuning.torque
  x = np.arange(-8.0, 8.0, 0.01)
  y = 0.6 * (1.0 / (1.0 + np.exp(-4.6 * x)) - 0.5) + 0.134 * x
  forward = ci.torque_from_lateral_accel()
  inverse = ci.lateral_accel_from_torque()
  for demand in np.linspace(-3.0, 3.0, 211):
    encoded = forward(demand, tune)
    assert encoded == pytest.approx(np.interp(demand, x, y), abs=1e-14)
    assert inverse(encoded, tune) == pytest.approx(demand, abs=1e-14)
