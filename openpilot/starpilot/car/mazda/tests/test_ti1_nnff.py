import math
from types import SimpleNamespace

import numpy as np
import pytest

from opendbc.car import gen_empty_fingerprint
from opendbc.car.mazda.interface import CarInterface
from opendbc.car.mazda.values import CAR, GEN1
from openpilot.common.params import Params
from openpilot.selfdrive.controls.lib.latcontrol_torque import LatControlTorque
from openpilot.selfdrive.controls.lib.lateral_controller_factory import create_lateral_controller
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.starpilot.car.mazda import interceptor_settings, ti1_nnff
from openpilot.starpilot.car.mazda.ti1 import mazda_ti1_nnff_mode, mazda_ti1_smoothing
from openpilot.starpilot.flm.runtime_adapter_registry import selected_descriptor
from openpilot.starpilot.lateral.controller_selection import ControllerMode


class _VehicleModel:
  def calc_curvature(self, angle, speed, roll):
    return angle / (10.0 + speed) + 0.0002 * roll


@pytest.fixture
def ti1_interface(monkeypatch):
  with monkeypatch.context() as config:
    config.setattr(Params, "get_bool", lambda _, key: key == "TorqueInterceptorEnabled")
    cp = CarInterface.get_params(CAR.MAZDA_CX5, gen_empty_fingerprint(), [], False, False, False).as_reader()
  return cp, CarInterface(cp)


@pytest.mark.parametrize("full,expected", [(False, -0.957040032), (True, -0.705929640)])
def test_legacy_nnff_reference(ti1_interface, full, expected):
  cp, ci = ti1_interface
  controller = ti1_nnff.MazdaTi1Nnff(cp, ci, 0.01, controller_mode=ControllerMode.STARPILOT, use_full_model=full)
  assert controller.nnff_loaded is full
  time = np.array(ModelConstants.T_IDXS)
  pose = SimpleNamespace(orientation=SimpleNamespace(xyz=(0.0, 0.02, 0.0)))
  for i in range(29):
    raw_delay = 0.31 + i * 0.001
    speed = 8.0 + 24.0 * i / 180
    curvature = math.sin(i / 31) * 0.007
    cs = SimpleNamespace(vEgo=speed, aEgo=0.18, steeringAngleDeg=0.3 * math.sin(i / 47), steeringRateDeg=0.04, steeringPressed=False)
    params = SimpleNamespace(angleOffsetDeg=0.025, roll=-0.05 + 0.01 * math.sin(i / 29))
    model = SimpleNamespace(acceleration=SimpleNamespace(y=curvature * speed ** 2 + 0.6 * time),
                            orientation=SimpleNamespace(x=0.06 * time, y=0.02 * time))
    output, _, state = controller.update(True, cs, _VehicleModel(), params, False, curvature, False, raw_delay + 0.1,
                                        calibrated_pose=pose, model_data=model, raw_lateral_delay=raw_delay)
    assert state.active

  # 6.7.9's LatControlNNFF at 42.24 km/h with its production Kp.
  assert output == pytest.approx(expected, abs=1e-6)
  output, _, state = controller.update(False, cs, _VehicleModel(), params, False, curvature, False, raw_delay + 0.1)
  assert output == 0.0 and not state.active


@pytest.mark.parametrize("asset_available", [False, True])
def test_full_nnff_falls_back_to_lite_without_model_inputs(ti1_interface, monkeypatch, tmp_path, asset_available):
  cp, ci = ti1_interface
  if not asset_available:
    monkeypatch.setattr(ti1_nnff, "MODEL_DIR", tmp_path)
  full = ti1_nnff.MazdaTi1Nnff(cp, ci, 0.01, controller_mode=ControllerMode.STARPILOT, use_full_model=True)
  lite = ti1_nnff.MazdaTi1Nnff(cp, ci, 0.01, controller_mode=ControllerMode.STARPILOT, use_full_model=False)
  assert full.nnff_loaded is asset_available
  cs = SimpleNamespace(vEgo=20.0, steeringAngleDeg=0.15, steeringPressed=False)
  params = SimpleNamespace(angleOffsetDeg=0.0, roll=0.01)
  args = (True, cs, _VehicleModel(), params, False, 0.001, False, 0.45)
  assert full.update(*args)[0] == lite.update(*args)[0]


@pytest.mark.parametrize("settings,mode", [(set(), None), ({"MazdaTi1NNFF"}, "full"), ({"MazdaTi1NNFFLite"}, "lite"),
                                           ({"MazdaTi1NNFF", "MazdaTi1NNFFLite"}, "full"), ({"SafeMode", "MazdaTi1NNFF"}, None)])
def test_startup_selects_only_the_requested_nnff_mode(ti1_interface, settings, mode, tmp_path):
  cp, ci = ti1_interface
  params = Params(str(tmp_path))
  for key in settings:
    params.put_bool(key, True, block=True)
  assert mazda_ti1_smoothing(cp) == 0.1
  assert interceptor_settings.capability(cp, "MazdaTi1NNFF") is not None
  assert mazda_ti1_nnff_mode(cp, params) == mode
  controller = create_lateral_controller(cp, ci, 0.01, mode=ControllerMode.STARPILOT, nnff_mode=mode)
  if mode is None:
    assert type(controller) is LatControlTorque
    assert selected_descriptor(cp, ci, controller) is not None
  else:
    assert isinstance(controller, ti1_nnff.MazdaTi1Nnff)
    assert controller.nnff_loaded is (mode == "full")
    assert selected_descriptor(cp, ci, controller) is None


@pytest.mark.parametrize("candidate,ti", [(CAR.MAZDA_CX5, False), (CAR.MAZDA_CX5_2022, False),
                                          (CAR.MAZDA_CX9_2021, False), (CAR.MAZDA_CX_30, True)])
def test_other_mazda_profiles_keep_existing_control(candidate, ti, monkeypatch):
  monkeypatch.setattr(Params, "get_bool", lambda _, key: ti and key == "TorqueInterceptorEnabled")
  cp = CarInterface.get_params(candidate, gen_empty_fingerprint(), [], False, False, False).as_reader()
  params = SimpleNamespace(get_bool=lambda _: True)
  assert mazda_ti1_smoothing(cp) == 0.0
  assert interceptor_settings.capability(cp, "MazdaTi1NNFF") is None
  assert mazda_ti1_nnff_mode(cp, params) is None
  controller = create_lateral_controller(cp, CarInterface(cp), 0.01, mode=ControllerMode.STANDARD, nnff_mode="full")
  assert type(controller) is LatControlTorque


@pytest.mark.parametrize("candidate", sorted(GEN1))
def test_all_gen1_ti1_profiles_use_legacy_model_when_toggled(candidate, monkeypatch):
  monkeypatch.setattr(Params, "get_bool", lambda _, key: key == "TorqueInterceptorEnabled")
  cp = CarInterface.get_params(candidate, gen_empty_fingerprint(), [], False, False, False).as_reader()
  params = SimpleNamespace(get_bool=lambda key: key == "MazdaTi1NNFF")
  expected = {
    CAR.MAZDA_3: "MAZDA_3.json",
    CAR.MAZDA_CX5_2022: "MAZDA_CX5_2022.json",
    CAR.MAZDA_CX9: "MAZDA_CX9.json",
  }.get(candidate, "MAZDA_CX9_2021.json")
  original = ti1_nnff._TorqueModel
  paths = []

  def load_model(path):
    paths.append(path.name)
    return original(path)

  monkeypatch.setattr(ti1_nnff, "_TorqueModel", load_model)
  controller = create_lateral_controller(cp, CarInterface(cp), 0.01, mode=ControllerMode.STARPILOT,
                                         nnff_mode=mazda_ti1_nnff_mode(cp, params))
  assert mazda_ti1_smoothing(cp) == 0.1
  assert interceptor_settings.capability(cp, "MazdaTi1NNFF") is not None
  assert interceptor_settings.capability(cp, "MazdaTi1NNFFLite") is not None
  assert isinstance(controller, ti1_nnff.MazdaTi1Nnff)
  assert controller.nnff_loaded
  assert paths == [expected]
