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


@pytest.mark.parametrize("blended", [False, True])
def test_gen2_longitudinal_pid_does_not_carry_stock_acc_error_into_experimental(blended, monkeypatch):
  monkeypatch.setenv("SIMULATION", "1")
  with OpenpilotPrefix():
    params = Params()
    params.put_bool("BlendedACC", blended, block=True)
    cp = CarInterface.get_params(CAR.MAZDA_3_2019, gen_empty_fingerprint(), [], False, False, False)
    params.put("CarParams", cp.to_bytes(), block=True)
    controls = Controls()
    now = 1_000_000_000

    def frame(*, experimental, target, speed):
      nonlocal now
      now += 10_000_000
      state = messaging.new_message("selfdriveState", valid=True, logMonoTime=now)
      state.selfdriveState.enabled = True
      state.selfdriveState.experimentalMode = experimental
      car_state = messaging.new_message("carState", valid=True, logMonoTime=now)
      car_state.carState = structs.CarState(canValid=True, vEgo=speed, vCruise=72.)
      plan = messaging.new_message("longitudinalPlan", valid=True, logMonoTime=now)
      plan.longitudinalPlan.aTarget = target
      controls.sm.update_msgs(now / 1e9, [msg.as_reader() for msg in (state, car_state, plan)])
      cc, _ = controls.state_control()
      assert cc.longActive
      return cc.actuators.accel

    # Stock cruise can hold speed below the openpilot target without following its acceleration request.
    for _ in range(100):
      frame(experimental=False, target=.5, speed=19.5)

    accel = frame(experimental=True, target=0., speed=20.1)
    if blended:
      assert accel == 0.
      assert frame(experimental=True, target=.5, speed=19.5) > .5
    else:
      assert accel > 0.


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


@pytest.mark.parametrize("target,raw", [(0.0, 2000), (-1.0, 1800)])
def test_gen2_e2e_coast_or_brake_overrides_positive_stock_acc(target, raw):
  with OpenpilotPrefix():
    Params().put_bool("BlendedACC", True, block=True)
    cp = CarInterface.get_params(CAR.MAZDA_3_2019, gen_empty_fingerprint(), [], False, False, False)
    ci = CarInterface(cp)
    parser = CANParser("mazda_2019", [("ACC", 0)], 2)
    cc = structs.CarControl(longActive=True)
    cc.actuators.accel = target

    for frame in range(3):
      ci.CC.frame = frame * 2
      now = 1_000_000_000 + frame * 20_000_000
      ci.CS.acc = {"ACCEL_CMD": 2300, "ACC_ENABLED": 1, "HOLD": 0, "RESUME": 0}
      ci.CC.experimental_mode = frame > 0
      _, messages = ci.CC.update(cc.as_reader(), ci.CS, now)
      parser.update([(now, messages)])
      assert parser.vl["ACC"]["ACCEL_CMD"] == (2300 if frame == 0 else raw)


@pytest.mark.parametrize("gen1", [False, True])
def test_blended_acc_mode_changes_reset_outgoing_command(gen1):
  with OpenpilotPrefix():
    params = Params()
    params.put_bool("BlendedACC", True, block=True)
    params.put_bool("RadarInterceptorEnabled", gen1, block=True)
    model = CAR.MAZDA_CX5 if gen1 else CAR.MAZDA_3_2019
    cp = CarInterface.get_params(model, gen_empty_fingerprint(), [], False, False, False)
    ci = CarInterface(cp)
    ci.update([])
    ci.CS.out = structs.CarState(standstill=False, vEgo=15.)
    dbc, msg, bus, neutral, scale = (("mazda_interceptor_2017", "CRZ_INFO", 0, 0, 1150) if gen1 else
                                     ("mazda_2019", "ACC", 2, 2000, 200))
    parser = CANParser(dbc, [(msg, 0)], bus)
    cc = structs.CarControl(longActive=True)
    ci.CC.frame = 2

    def command(experimental, target, stock=300, stopping=False):
      cc.actuators.accel = target
      cc.actuators.longControlState = "stopping" if stopping else "pid"
      ci.CC.experimental_mode = experimental
      raw = neutral + stock
      if gen1:
        ci.CS.crz_info = {"ACCEL_CMD": raw}
      else:
        ci.CS.acc = {"ACCEL_CMD": raw, "ACC_ENABLED": 1, "HOLD": 0, "RESUME": 0}
      for tick in range(2):
        now = 1_000_000_000 + ci.CC.frame * 10_000_000
        _, messages = ci.CC.update(cc.as_reader(), ci.CS, now)
        if tick == 0:
          assert any(m[0] == parser.dbc.name_to_msg[msg].address and m[2] == bus for m in messages)
          parser.update([(now, messages)])
      assert (ci.CS.crz_info if gen1 else ci.CS.acc)["ACCEL_CMD"] == raw
      return parser.vl[msg]["ACCEL_CMD"] - neutral

    assert command(False, .1) == 300
    assert command(True, .1) == pytest.approx(.1 * scale, abs=1)
    assert command(False, .1, stock=-100) == -100
    assert command(True, -.5) == -.5 * scale
    for _ in range(25):
      assert command(False, -.5) == -.5 * scale
    for _ in range(25):
      assert command(False, .2, stopping=True) <= 0
    assert command(True, 0.) == 0
    for _ in range(25):
      assert command(False, 0.) == 0
    assert command(False, .2) > 0
    assert command(True, .1, stopping=True) == 0
    assert command(False, .1, stopping=True) == 0
    assert command(True, -.5) == -.5 * scale
    assert command(False, -.5, stock=-650) == -650
    assert command(True, -.5) == -.5 * scale
    # The Gen 2 wire command is bounded below by 1300 (neutral is 2000).
    assert command(False, -.5, stock=-800) == (-800 if gen1 else -700)
    params.put_bool("BlendedACC", False, block=True)
    assert command(False, .1) == pytest.approx(.1 * scale, abs=1)
    params.put_bool("BlendedACC", True, block=True)
    assert command(False, .1, stock=100) == 100
    cc.longActive = False
    assert command(False, .1) == 0
    cc.longActive = True
    assert command(False, .1, stock=150) == 150
