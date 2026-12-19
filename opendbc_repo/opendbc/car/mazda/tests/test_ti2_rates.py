from types import SimpleNamespace

import pytest

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.mazda import interceptor_controller
from opendbc.car.mazda.interface import CarInterface
from opendbc.car.mazda.values import CAR


@pytest.mark.parametrize("candidate", [CAR.MAZDA_3_2019, CAR.MAZDA_3_2023])
@pytest.mark.parametrize("sign", [-1, 1])
def test_ti2_command_rates(candidate, sign, monkeypatch):
  cp = CarInterface.get_params(candidate, gen_empty_fingerprint(), [], False, False, False)
  controller = CarInterface(cp).CC
  cc = structs.CarControl(latActive=True)
  state = SimpleNamespace(lkas_allowed_speed=True, cam_lkas={}, acc={"ACC_ENABLED": 0, "ACCEL_CMD": 2000},
                          out=SimpleNamespace(steeringTorque=0, steeringPressed=False, brakePressed=False, standstill=False))

  def send(last, target):
    controller.apply_torque_last = sign * last
    cc.actuators.torque = sign * target / 8000
    out, msgs = controller.update(cc.as_reader(), state, controller.frame * 10_000_000)
    data, = (data for addr, data, bus in msgs if (addr, bus) == (0x249, 1))
    torque = int.from_bytes(data[:2], "big", signed=True)
    assert torque == out.torqueOutputCan == controller.apply_torque_last
    return sign * torque

  for last in (0, 1519, 1520, 2000, 2632, 2633, 7960):
    assert send(last, 8000) == last + 40
    if last:
      assert send(last, 100) == last - 80

  # Distinct lower rates prove the live CAN path selects by previous command.
  monkeypatch.setattr(interceptor_controller, "TI2_RATES", ((1519, 2, 6), (2632, 3, 7), (8000, 4, 8)))
  for last, up, down in ((1519, 20, 60), (1520, 30, 70), (2632, 30, 70), (2633, 40, 80)):
    assert send(last, 8000) == last + up
    assert send(last, 100) == last - down
  assert send(2000, 0) == 1920
  assert send(2000, -8000) == 1920
  state.out.steeringPressed = True
  state.out.steeringTorque = -sign * 1600
  assert send(2000, 8000) == 1920
  cc.latActive = False
  assert send(2000, 8000) == 0
