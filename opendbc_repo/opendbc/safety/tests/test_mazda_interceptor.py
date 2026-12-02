from opendbc.car.mazda.values import MazdaFlags
from opendbc.car.structs import CarParams
from opendbc.safety.tests.common import CANPackerSafety
from opendbc.safety.tests.libsafety.libsafety_py import libsafety


def setup_mode(flags):
  libsafety.set_alternative_experience(0)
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
