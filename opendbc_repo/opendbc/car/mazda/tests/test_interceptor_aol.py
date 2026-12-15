from unittest.mock import patch

import pytest

from opendbc.can import CANPacker
from opendbc.car import gen_empty_fingerprint
from opendbc.car.mazda.interface import CarInterface
from opendbc.car.mazda.stock_aol import qualified, temporary_restriction
from opendbc.car.mazda.values import CAR, interceptor_dbc
from openpilot.common.params import Params
from openpilot.starpilot.aol.runtime import ordinary_lateral_requested
from openpilot.starpilot.car.mazda.aol import native_accepts_cp, policy_for


def configured(candidate, *options):
  with patch.object(Params, "get_bool", side_effect=lambda option: option in options):
    cp = CarInterface.get_params(candidate, gen_empty_fingerprint(), [], False, False, False)
  cp.alternativeExperience = 32
  return cp


@pytest.mark.parametrize("candidate,bus,states", [
  (CAR.MAZDA_3_2019, 0, (0, 1, 2)),
  (CAR.MAZDA_3_2023, 1, (1, 2, 3)),
])
@pytest.mark.parametrize("manual", [False, True])
def test_ti2_main_ready_and_engaged_at_low_speed(candidate, bus, states, manual):
  cp = configured(candidate, *(("ManualTransmission",) if manual else ()))
  assert qualified(cp, marked_only=True)
  config = cp.safetyConfigs[0]
  assert native_accepts_cp(cp, int(config.safetyModel.raw), config.safetyParam)
  assert not native_accepts_cp(cp, int(config.safetyModel.raw), 0)
  assert policy_for(cp).full_axis_runtime_required == cp.openpilotLongitudinalControl
  assert cp.minSteerSpeed <= 0 and cp.steerAtStandstill
  ci = CarInterface(cp)
  ci.update([])  # Register the signals read by the stock-style parsers.
  pack = CANPacker(interceptor_dbc(cp)).make_can_msg
  ready = pack("CRUZE_STATE", 1 - bus, {"CRZ_STATE": states[1]})
  gear = pack("MANUAL_GEAR" if manual else "GEAR", 2, {"GEAR": 1})
  for tick, (mode, expected) in enumerate(zip(states, [(False, False), (True, False), (True, True)], strict=True), 1):
    cruise = pack("CRUZE_STATE", bus, {"CRZ_STATE": mode})
    feedback = pack("TI_FEEDBACK", 1, {"STEER_TORQUE_SENSOR": 100})
    state = ci.update([(tick * 10_000_000, [ready, gear, cruise, feedback])])
    assert (state.cruiseState.available, state.cruiseState.enabled) == expected
    assert state.steeringTorque == 100
    assert state.standstill
    assert not state.steerFaultTemporary
    assert not temporary_restriction(cp, state)
    assert ordinary_lateral_requested(True, state, cp)


@pytest.mark.parametrize("options,cruise", [
  (("TorqueInterceptorEnabled",), "CRZ_CTRL"),
  (("NoMRCC",), "PEDALS"),
  (("RadarInterceptorEnabled",), "PEDALS"),
  (("TorqueInterceptorEnabled", "RadarInterceptorEnabled", "NoFSC"), "PEDALS"),
])
def test_gen1_interceptor_cruise_and_steering_sources(options, cruise):
  cp = configured(CAR.MAZDA_CX5, *options)
  assert qualified(cp, marked_only=True)
  ci = CarInterface(cp)
  ci.update([])  # Register the signals read by the stock-style parsers.
  pack = CANPacker(interceptor_dbc(cp)).make_can_msg
  other = "PEDALS" if cruise == "CRZ_CTRL" else "CRZ_CTRL"
  active = "ACC_ACTIVE" if cruise == "PEDALS" else "CRZ_ACTIVE"
  for tick, engaged in enumerate((False, True), 1):
    frames = [
      pack(cruise, 0, {"CRZ_AVAILABLE": 1, active: engaged}),
      pack(other, 0, {"CRZ_AVAILABLE": 0}),
      pack("ENGINE_DATA", 0, {"SPEED": 60}),
      pack("CAM_LANEINFO", 2, {"LANE_LINES": 0}),
      pack("STEER_RATE", 0, {"LKAS_BLOCK": 1 if tick == 2 else 0}),
      pack("TI_FEEDBACK", 1, {"STATE": 3, "ERROR": 1 if tick == 2 else 0}),
    ]
    state = ci.update([(tick * 10_000_000, frames)])
    assert state.cruiseState.available and state.cruiseState.enabled == engaged
    assert state.steerFaultTemporary == engaged
    assert state.invalidLkasSetting == ("TorqueInterceptorEnabled" not in options)


def test_gen1_without_camera_or_interceptor_has_no_aol_actuator():
  assert not qualified(configured(CAR.MAZDA_CX5, "NoFSC"), marked_only=True)


def test_fixed_gen2_profile_uses_exact_native_generation():
  cp = configured(CAR.MAZDA_3_2019)
  cp.fingerprintSource = "fixed"
  assert qualified(cp, marked_only=True)
  cp.safetyConfigs[0].safetyParam = 4
  assert not qualified(cp, marked_only=True)
  cp.safetyConfigs[0].safetyParam = 2
  cp.carFingerprint = CAR.MAZDA_3_2023
  assert not qualified(cp, marked_only=True)


@pytest.mark.parametrize("torque,stock,pressed", [(8, 0, True), (-8, 0, True), (0, 25, False), (6, -25, False)])
def test_gen1_torque_feedback_is_not_overwritten_by_stock_sensor(torque, stock, pressed):
  # mazda-frogpilot f0526a2c13: stock STEER_TORQUE must not replace TI feedback.
  cp = configured(CAR.MAZDA_CX5, "TorqueInterceptorEnabled")
  ci = CarInterface(cp)
  ci.update([])
  pack = CANPacker(interceptor_dbc(cp)).make_can_msg
  frames = [pack("TI_FEEDBACK", 1, {"STATE": 3, "TI_TORQUE_SENSOR": torque}),
            pack("STEER_TORQUE", 0, {"STEER_TORQUE_SENSOR": stock})]
  state = ci.update([(10_000_000, frames)])
  assert state.steeringTorque == torque
  assert state.steeringPressed is pressed
