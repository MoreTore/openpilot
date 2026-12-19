import pytest

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.mazda.interface import CarInterface
from opendbc.car.mazda.values import CAR, MazdaFlags
from opendbc.car.structs import CarParams
from opendbc.safety.tests.common import CANPackerSafety
from opendbc.safety.tests.libsafety.libsafety_py import libsafety, make_CANPacket


def setup_mode(flags, experience=0):
  libsafety.set_alternative_experience(experience)
  assert libsafety.set_safety_hooks(CarParams.SafetyModel.mazda, int(flags)) == 0
  libsafety.init_tests()
  libsafety.set_timer(0)


def test_ti2_checks_steering_and_acceleration_authority():
  setup_mode(MazdaFlags.GEN2)
  packer = CANPackerSafety("mazda_2019")
  steer = packer.make_can_msg_safety("EPS_LKAS", 1, {"LKAS_REQUEST": 35})
  acc = packer.make_can_msg_safety("ACC", 2, {"ACCEL_CMD": 2020})
  hold = packer.make_can_msg_safety("ACC", 2, {"ACCEL_CMD": 2000, "HOLD": 1})
  neutral = packer.make_can_msg_safety("ACC", 2, {"ACCEL_CMD": 2000})
  assert not libsafety.safety_tx_hook(steer)
  assert not libsafety.safety_tx_hook(acc)
  assert not libsafety.safety_tx_hook(hold)
  assert libsafety.safety_tx_hook(neutral)

  libsafety.set_controls_allowed(True)
  assert libsafety.safety_tx_hook(steer)
  assert libsafety.safety_tx_hook(acc)
  assert libsafety.safety_tx_hook(hold)
  excessive = packer.make_can_msg_safety("ACC", 2, {"ACCEL_CMD": 2401})
  assert not libsafety.safety_tx_hook(excessive)


@pytest.mark.parametrize("candidate,gen,dbc", [
  (CAR.MAZDA_3_2019, MazdaFlags.GEN2, "mazda_2019"),
  (CAR.MAZDA_3_2023, MazdaFlags.GEN3, "mazda_2023"),
])
@pytest.mark.parametrize("direction", [-1, 1])
def test_ti2_yields_to_opposing_driver_at_the_panda_rates(candidate, gen, dbc, direction):
  setup_mode(gen)
  libsafety.set_controls_allowed(True)
  packer = CANPackerSafety(dbc)
  cp = CarInterface.get_params(candidate, gen_empty_fingerprint(), [], False, False, False)
  ci = CarInterface(cp)
  ci.update([])  # Register the signals the Mazda state reader needs.
  cc = structs.CarControl(latActive=True)
  cc.actuators.torque = direction * 0.045  # 360 CAN units, well below the static torque cap.
  step = 0

  def update(driver):
    nonlocal step
    step += 1
    libsafety.set_timer(step * 10_000)
    feedback = packer.make_can_msg("TI_FEEDBACK", 1, {"STEER_TORQUE_SENSOR": driver})
    assert libsafety.safety_rx_hook(make_CANPacket(feedback[0], feedback[2], feedback[1]))
    now_ns = step * 10_000_000
    ci.update([(now_ns, [feedback])])
    actuators, messages = ci.CC.update(cc.as_reader(), ci.CS, now_ns)
    steer, = (make_CANPacket(addr, bus, data) for addr, data, bus in messages if addr == 0x249)
    assert libsafety.safety_tx_hook(steer)
    return direction * actuators.torqueOutputCan

  assert [update(0) for _ in range(2)] == [240, 360]
  assert update(-direction * 1400) == 360
  assert [update(-direction * 1600) for _ in range(6)] == [280, 200, 120, 40, 0, 0]
  assert update(0) == 240
  assert update(direction * 1600) == 360


@pytest.mark.parametrize("gen,dbc", [(MazdaFlags.GEN2, "mazda_2019"), (MazdaFlags.GEN3, "mazda_2023")])
@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("last,cap", [(0, 240), (1519, 240), (1520, 120), (2632, 120), (2633, 40), (4000, 40), (4001, 40)])
def test_ti2_panda_build_cap(gen, dbc, direction, last, cap):
  packer = CANPackerSafety(dbc)
  for delta, allowed in ((cap, True), (cap+1, False)):
    setup_mode(gen)
    libsafety.set_controls_allowed(True)
    libsafety.set_desired_torque_last(direction * last)
    libsafety.set_rt_torque_last(direction * last)
    request = packer.make_can_msg_safety("EPS_LKAS", 1, {"LKAS_REQUEST": direction * (last + delta)})
    assert bool(libsafety.safety_tx_hook(request)) == allowed


def test_original_ti_requires_ready_feedback_and_disables_stock_torque():
  setup_mode(MazdaFlags.GEN1 | MazdaFlags.TORQUE_INTERCEPTOR)
  packer = CANPackerSafety("mazda_interceptor_2017")
  libsafety.set_controls_allowed(True)
  stock = packer.make_can_msg_safety("CAM_LKAS", 0, {"LKAS_REQUEST": 1})
  request = packer.make_can_msg_safety("CAM_LKAS2", 1, {"LKAS_REQUEST": 5, "CHKSUM": 5})
  assert not libsafety.safety_tx_hook(stock)
  assert not libsafety.safety_tx_hook(request)
  feedback = packer.make_can_msg_safety("TI_FEEDBACK", 1, {"STATE": 3})
  assert libsafety.safety_rx_hook(feedback)
  assert libsafety.safety_tx_hook(request)


def test_contradictory_generation_flags_fail_closed():
  setup_mode(MazdaFlags.GEN1 | MazdaFlags.GEN2)
  libsafety.set_controls_allowed(True)
  request = CANPackerSafety("mazda_2019").make_can_msg_safety("EPS_LKAS", 1, {"LKAS_REQUEST": 0})
  assert not libsafety.safety_tx_hook(request)


@pytest.mark.parametrize("gen,dbc,cruise_bus,off,ready,engaged", [
  (MazdaFlags.GEN2, "mazda_2019", 0, 0, 1, 2),
  (MazdaFlags.GEN3, "mazda_2023", 1, 1, 2, 3),
])
@pytest.mark.parametrize("manual", [False, True])
def test_ti2_aol_at_standstill(gen, dbc, cruise_bus, off, ready, engaged, manual):
  setup_mode(gen | (MazdaFlags.MANUAL_TRANSMISSION if manual else 0), experience=32)
  packer = CANPackerSafety(dbc)
  send = packer.make_can_msg_safety
  libsafety.set_aol_test_heartbeat(True)

  def receive(name, bus, **fields):
    assert libsafety.safety_rx_hook(send(name, bus, fields))

  receive("BRAKE_PEDAL_SLOW" if gen == MazdaFlags.GEN2 else "BRAKE_PEDAL", 0)
  receive("ENGINE_DATA", 2)
  if gen == MazdaFlags.GEN2:
    receive("SPEED", 2)
  else:
    receive("WHEEL_SPEEDS", 0)
  receive("TI_FEEDBACK", 1)
  gear_message = "MANUAL_GEAR" if manual else "GEAR"
  receive(gear_message, 2, GEAR=1)
  receive("CRUZE_STATE", cruise_bus, CRZ_STATE=off)
  libsafety.safety_tick()
  receive("CRUZE_STATE", cruise_bus, CRZ_STATE=off)
  libsafety.aol_set_host_request(3)
  steer = send("EPS_LKAS", 1, {"LKAS_REQUEST": 35})
  accel = send("ACC", 2, {"ACCEL_CMD": 2020})
  assert not libsafety.safety_tx_hook(steer)
  receive("CRUZE_STATE", 1 - cruise_bus, CRZ_STATE=ready)
  assert libsafety.aol_get_permission_mask() == 0

  receive("CRUZE_STATE", cruise_bus, CRZ_STATE=ready)
  assert not libsafety.get_controls_allowed()
  assert libsafety.aol_get_permission_mask() == 1
  assert libsafety.safety_tx_hook(steer)
  assert not libsafety.safety_tx_hook(accel)
  assert not libsafety.safety_tx_hook(send("EPS_LKAS", 1, {"LKAS_REQUEST": 8001}))
  receive("CRUZE_STATE", cruise_bus, CRZ_STATE=engaged)
  assert libsafety.get_controls_allowed()
  assert libsafety.aol_get_permission_mask() == (3 if gen == MazdaFlags.GEN2 else 1)
  assert bool(libsafety.safety_tx_hook(accel)) == (gen == MazdaFlags.GEN2)
  receive("CRUZE_STATE", cruise_bus, CRZ_STATE=ready)
  assert libsafety.aol_get_permission_mask() == 1
  assert not libsafety.safety_tx_hook(accel)
  receive(gear_message, 2, GEAR=2 if manual else 12)
  assert libsafety.aol_get_permission_mask() == 0
  assert not libsafety.safety_tx_hook(steer)
  receive(gear_message, 2, GEAR=1)
  assert libsafety.aol_get_permission_mask() == 1
  receive("CRUZE_STATE", cruise_bus, CRZ_STATE=off)
  assert not libsafety.safety_tx_hook(steer)


@pytest.mark.parametrize("flags", [
  MazdaFlags.GEN1 | MazdaFlags.TORQUE_INTERCEPTOR | MazdaFlags.NO_FSC,
  MazdaFlags.GEN1 | MazdaFlags.TORQUE_INTERCEPTOR | MazdaFlags.RADAR_INTERCEPTOR,
  MazdaFlags.GEN1 | MazdaFlags.RADAR_INTERCEPTOR,
  MazdaFlags.GEN1 | MazdaFlags.NO_MRCC,
])
def test_gen1_interceptor_aol_signal_sources(flags):
  setup_mode(flags, experience=32)
  packer = CANPackerSafety("mazda_interceptor_2017")
  send = packer.make_can_msg_safety
  libsafety.set_aol_test_heartbeat(True)
  has_ti = bool(flags & MazdaFlags.TORQUE_INTERCEPTOR)
  pedal_cruise = bool(flags & (MazdaFlags.RADAR_INTERCEPTOR | MazdaFlags.NO_MRCC))
  cruise = "PEDALS" if pedal_cruise else "CRZ_CTRL"

  def receive(name, bus=0, **fields):
    assert libsafety.safety_rx_hook(send(name, bus, fields))

  for name, fields in (("CRZ_BTNS", {}), ("ENGINE_DATA", {"SPEED": 60}),
                       ("STEER_TORQUE", {"STEER_TORQUE_SENSOR": 0}), ("PEDALS", {}),
                       ("GEAR", {"GEAR": 4}), ("STEER_RATE", {})):
    receive(name, **fields)
  if has_ti:
    receive("TI_FEEDBACK", 1, STATE=3)
  else:
    receive("CAM_LKAS", 2)
  receive(cruise)
  libsafety.safety_tick()
  receive(cruise)
  libsafety.aol_set_host_request(1)
  receive("CRZ_CTRL" if pedal_cruise else "PEDALS", 2 if pedal_cruise else 0, CRZ_AVAILABLE=1)
  assert libsafety.aol_get_permission_mask() == 0
  receive(cruise, CRZ_AVAILABLE=1)
  assert libsafety.aol_get_permission_mask() == 1
  steer = (send("CAM_LKAS2", 1, {"LKAS_REQUEST": 5, "CHKSUM": 5}) if has_ti else
           send("CAM_LKAS", 0, {"LKAS_REQUEST": 5}))
  assert libsafety.safety_tx_hook(steer)
  if has_ti:
    receive("TI_FEEDBACK", 1, STATE=3, ERROR=1)
  else:
    receive("STEER_RATE", LKAS_BLOCK=1)
  assert libsafety.aol_get_permission_mask() == 0
  assert not libsafety.safety_tx_hook(steer)


@pytest.mark.parametrize("gen,dbc,bus,off,available", [
  (MazdaFlags.GEN2, "mazda_2019", 0, 0, 1),
  (MazdaFlags.GEN3, "mazda_2023", 1, 1, 2),
])
def test_ti2_startup_can_grant_held_available_after_missing_gear(gen, dbc, bus, off, available):
  setup_mode(gen, experience=32)
  pack = CANPackerSafety(dbc).make_can_msg_safety

  def receive(name, src, **fields):
    assert libsafety.safety_rx_hook(pack(name, src, fields))

  receive("BRAKE_PEDAL_SLOW" if gen == MazdaFlags.GEN2 else "BRAKE_PEDAL", 0)
  receive("ENGINE_DATA", 2)
  if gen == MazdaFlags.GEN2:
    receive("SPEED", 2)
  else:
    receive("WHEEL_SPEEDS", 0)
  receive("TI_FEEDBACK", 1)
  receive("GEAR", 2, GEAR=1)
  receive("CRUZE_STATE", bus, CRZ_STATE=off)
  libsafety.safety_tick()
  receive("CRUZE_STATE", bus, CRZ_STATE=off)

  # The first AVAILABLE sample arrives before the gear receipt can authorize steering.
  libsafety.set_timer(310_000)
  receive("ENGINE_DATA", 2)
  receive("TI_FEEDBACK", 1)
  receive("CRUZE_STATE", bus, CRZ_STATE=available)
  assert libsafety.aol_get_permission_mask() == 0
  receive("GEAR", 2, GEAR=1)
  libsafety.set_aol_test_heartbeat(True)
  libsafety.aol_set_host_request(1)
  receive("CRUZE_STATE", bus, CRZ_STATE=available)
  assert libsafety.aol_get_permission_mask() == 0
  libsafety.set_timer(310_010)
  libsafety.aol_set_host_request(1)
  assert libsafety.aol_get_permission_mask() == 1
  assert not libsafety.get_controls_allowed()
