from pathlib import Path
from types import SimpleNamespace

import pytest

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.mazda import interceptor_controller
from opendbc.car.mazda.interface import CarInterface
from opendbc.car.mazda.values import CAR
from opendbc.car.mazda.ti2_rates import panda_rate_header
from opendbc.safety.tests.libsafety.libsafety_py import libsafety, make_CANPacket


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
    controller.ti2_command_history.clear()
    controller.ti2_command_history.append((controller.frame * 10_000_000, sign * last))
    cc.actuators.torque = sign * target / 8000
    out, msgs = controller.update(cc.as_reader(), state, controller.frame * 10_000_000)
    data, = (data for addr, data, bus in msgs if (addr, bus) == (0x249, 1))
    torque = int.from_bytes(data[:2], "big", signed=True)
    assert torque == out.torqueOutputCan == controller.apply_torque_last
    return sign * torque

  for last, up, down in ((0, 240, 240), (1519, 240, 240), (1520, 120, 200), (2000, 120, 200),
                         (2632, 120, 200), (2633, 40, 120), (4000, 40, 120), (4001, 40, 120), (7960, 40, 120)):
    assert send(last, 8000) == last + up
    if last:
      assert send(last, 100) == last - down

  # Distinct lower rates prove the live CAN path selects by previous command.
  monkeypatch.setattr(interceptor_controller, "TI2_RATES", ((1519, 2, 6), (2632, 3, 7), (8000, 4, 8)))
  for last, up, down in ((1519, 20, 60), (1520, 30, 70), (2632, 30, 70), (2633, 40, 80)):
    assert send(last, 8000) == last + up
    assert send(last, 100) == last - down
  assert send(2000, 0) == 1930
  assert send(2000, -8000) == 1930
  state.out.steeringPressed = True
  state.out.steeringTorque = -sign * 1600
  assert send(2000, 8000) == 1920
  cc.latActive = False
  assert send(2000, 8000) == 0


def test_panda_header_matches_csv():
  header = Path(interceptor_controller.__file__).parents[2] / "safety/modes/mazda_ti2_rates.h"
  assert header.read_text() == panda_rate_header()


@pytest.mark.parametrize("candidate", [CAR.MAZDA_3_2019, CAR.MAZDA_3_2023])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("pause", [False, True])
def test_ti2_command_stream_passes_panda_realtime(candidate, sign, pause):
  cp = CarInterface.get_params(candidate, gen_empty_fingerprint(), [], False, False, False)
  controller = CarInterface(cp).CC
  cc = structs.CarControl(latActive=True)
  state = SimpleNamespace(lkas_allowed_speed=True, cam_lkas={}, acc={"ACC_ENABLED": 0, "ACCEL_CMD": 2000},
                          out=SimpleNamespace(steeringTorque=0, steeringPressed=False, brakePressed=False, standstill=False))
  assert libsafety.set_safety_hooks(structs.CarParams.SafetyModel.mazda, int(cp.flags)) == 0
  libsafety.init_tests()
  libsafety.set_controls_allowed(True)
  history = []
  for step in range(500):
    now_us = step * 10_000 + (1_000_000 if pause and step >= 8 else 0)
    if step < 220:
      cc.actuators.torque = sign
    elif step < 470:
      cc.actuators.torque = -sign
    else:
      cc.latActive = False
    out, msgs = controller.update(cc.as_reader(), state, now_us * 1000)
    data, = (data for addr, data, bus in msgs if (addr, bus) == (0x249, 1))
    libsafety.set_timer(now_us)
    assert libsafety.safety_tx_hook(make_CANPacket(0x249, 1, data)), (step, out.torqueOutputCan)
    history.append(sign * out.torqueOutputCan)
  assert history[:7] == [240, 480, 720, 960, 1200, 1440, 1680]
  assert history[7] == 1688
  if pause:
    assert history[8] == 1688
  assert history[219] == 8000
  assert history[469] == -8000
  assert history[470:] == [0] * 30
