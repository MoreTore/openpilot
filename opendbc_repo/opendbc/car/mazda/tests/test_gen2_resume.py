import pytest

from opendbc.can import CANParser
from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.mazda.interface import CarInterface
from opendbc.car.mazda.values import CAR
from openpilot.cereal import messaging
from openpilot.common.params import Params
from openpilot.common.prefix import OpenpilotPrefix
from openpilot.selfdrive.controls.controlsd import Controls
from openpilot.selfdrive.controls.lib.longcontrol import LongControl, LongCtrlState


def test_gen2_releases_hold_from_the_plan_with_longitudinal_active(monkeypatch):
  monkeypatch.setenv("SIMULATION", "1")
  with OpenpilotPrefix():
    cp = CarInterface.get_params(CAR.MAZDA_3_2019, gen_empty_fingerprint(), [], False, False, False)
    Params().put("CarParams", cp.to_bytes(), block=True)
    controls = Controls()
    ci = CarInterface(cp)
    controller, cs = ci.CC, ci.CS
    parser = CANParser("mazda_2019", [("ACC", 0)], 2)
    now = 3_000_000_000
    monkeypatch.setattr("openpilot.starpilot.longitudinal.inputs.clock_pair_ns", lambda: (now, now))
    controls.longitudinal_inputs.resume_sources_current()  # Establish the current clock pair.
    longitudinal_control = LongControl(cp)
    out = structs.CarState(canValid=True, standstill=True, gearShifter="drive")
    out.cruiseState.available = out.cruiseState.enabled = True
    assert cp.openpilotLongitudinalControl and not out.cruiseState.standstill

    def frame(*, stop=False, throttle=True, fcw=False, brake=False, gas=False,
              longitudinal=True, fresh=True, stock_enabled=True, stock_resume=False):
      nonlocal now
      now += 20_000_000
      out.brakePressed, out.gasPressed = brake, gas
      cs.out = out.as_reader()
      cs.acc = {"ACCEL_CMD": 2000, "ACC_ENABLED": stock_enabled, "HOLD": 0, "RESUME": stock_resume}
      device = messaging.new_message("deviceState", valid=True, logMonoTime=now - 1_000_000)
      device.deviceState.started = True
      device.deviceState.startedMonoTime = 1_000_000_000
      state = messaging.new_message("carState", valid=True, logMonoTime=now - 1_000_000)
      state.carState = out
      plan = messaging.new_message("longitudinalPlan", valid=True,
                                   logMonoTime=now - (1_000_000 if fresh else 200_000_000))
      plan.longitudinalPlan.shouldStop = stop
      plan.longitudinalPlan.allowThrottle = throttle
      plan.longitudinalPlan.fcw = fcw
      controls.sm.update_msgs(now / 1e9, [msg.as_reader() for msg in (device, state, plan)])

      cc = structs.CarControl(enabled=True, longActive=longitudinal)
      cc.actuators.accel = float(longitudinal_control.update(longitudinal, out, -0.5 if stop else 0.3, stop, (-3.5, 2.0)))
      cc.actuators.longControlState = longitudinal_control.long_control_state
      controls.publish(cc, messaging.new_message("controlsState").controlsState.lateralControlState.init("torqueState"))
      _, messages = controller.update(cc.as_reader(), cs, now)
      controller.frame += 1  # Sample each 50 Hz ACC transmission.
      parser.update([(now, messages)])
      acc = parser.vl["ACC"]
      return bool(cc.cruiseControl.resume), int(acc["HOLD"]), int(acc["RESUME"])

    assert frame(stop=True) == (False, 0, 0)
    controller.frame = 200  # The hold delay has elapsed.
    assert frame(stop=True) == (False, 1, 0)
    assert frame() == (True, 0, 1)
    assert longitudinal_control.long_control_state == LongCtrlState.starting
    assert parser.vl["ACC"]["ACCEL_CMD"] == 2000
    assert frame() == (True, 0, 1)
    assert longitudinal_control.long_control_state == LongCtrlState.starting
    out.vEgo, out.standstill = 0.25, False
    assert frame() == (False, 0, 1)  # Keep the existing RESUME pulse while the car rolls.
    assert longitudinal_control.long_control_state == LongCtrlState.pid
    out.vEgo, out.standstill = 0.0, True
    controller.hold_delay_frame -= 50  # Restage a held stop.
    assert frame(stop=True) == (False, 1, 0)
    assert longitudinal_control.long_control_state == LongCtrlState.stopping
    assert frame(throttle=False) == (False, 1, 0)
    assert frame(fcw=True) == (False, 1, 0)
    assert frame(fresh=False) == (False, 1, 0)
    assert frame(longitudinal=False, stock_resume=True) == (False, 0, 0)
    assert frame(brake=True, stock_resume=True)[::2] == (False, 0)
    assert frame(stock_enabled=False, stock_resume=True) == (True, 0, 0)


@pytest.mark.parametrize("experience", [0, 32])
def test_gen2_panda_requires_longitudinal_permission_for_resume(experience):
  from opendbc.safety.tests.libsafety.libsafety_py import libsafety
  from opendbc.safety.tests.test_mazda_interceptor import setup_mode
  from opendbc.safety.tests.common import CANPackerSafety
  from opendbc.car.mazda.values import MazdaFlags

  setup_mode(MazdaFlags.GEN2, experience)
  make = CANPackerSafety("mazda_2019").make_can_msg_safety
  libsafety.set_aol_test_heartbeat(True)
  resume = make("ACC", 2, {"ACCEL_CMD": 2000, "ACC_ENABLED": 1, "RESUME": 1})

  for name, bus, fields in (
    ("BRAKE_PEDAL_SLOW", 0, {}), ("ENGINE_DATA", 2, {}), ("SPEED", 2, {}),
    ("TI_FEEDBACK", 1, {}), ("GEAR", 2, {"GEAR": 1}), ("CRUZE_STATE", 0, {"CRZ_STATE": 0}),
    ("CRUZE_STATE", 0, {"CRZ_STATE": 1}),
  ):
    assert libsafety.safety_rx_hook(make(name, bus, fields))
  libsafety.safety_tick()
  libsafety.aol_set_host_request(1)
  assert not libsafety.safety_tx_hook(resume)
  assert libsafety.safety_rx_hook(make("CRUZE_STATE", 0, {"CRZ_STATE": 2}))
  libsafety.aol_set_host_request(3)
  assert libsafety.safety_tx_hook(resume)
  assert libsafety.safety_rx_hook(make("BRAKE_PEDAL_SLOW", 0, {"BRAKE_PEDAL_PRESSED": 1}))
  assert not libsafety.safety_tx_hook(resume)
