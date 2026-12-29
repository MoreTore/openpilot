from dataclasses import replace
from pathlib import Path

import pytest

from opendbc.car.mazda.interface import CarInterface
from opendbc.car.mazda.values import CAR
from openpilot.common.params import Params, ParamKeyType
from openpilot.starpilot.car.mazda import centered_feedforward_settings as setting
from openpilot.starpilot.lateral.controller_selection import ControllerMode
from openpilot.starpilot.ui.feature_settings_owner import FeatureSettingsOwner
from openpilot.starpilot.ui.feature_settings_state import row_change
from openpilot.starpilot.ui.vehicle_bool import VEHICLE_BOOL_KEYS, confirmation_question


@pytest.fixture
def context(tmp_path, monkeypatch):
  params = Params(str(tmp_path))
  cp = CarInterface.get_non_essential_params(CAR.MAZDA_3_2019)
  permissions = {"parked_preferences": True}
  owner = FeatureSettingsOwner(params, lambda key: permissions.get(key, False), vehicle_params=lambda: cp,
                               vehicle_fingerprint=lambda: cp.carFingerprint)
  monkeypatch.setattr(setting, "_boot_id", lambda: b"boot-one")
  return params, cp, permissions, owner


def option(owner, parked=True):
  snapshot = owner.snapshot("vehicle", parked=parked, system_long=False, lateral_context=True, metric=False)
  return next(row for row in snapshot.rows if row.key == setting.KEY)


def selected(params, cp, mode=ControllerMode.STARPILOT):
  return setting.enabled_for_drive(params, cp, mode)


def test_registered_default_and_parked_owner(context):
  params, cp, permissions, owner = context
  assert params.get_type(setting.PREFERENCE_KEY) == ParamKeyType.BOOL
  assert params.get_default_value(setting.PREFERENCE_KEY) is False
  assert setting.KEY in VEHICLE_BOOL_KEYS and not params.get_bool(setting.PREFERENCE_KEY)
  assert not selected(params, cp)
  assert row_change(option(owner, parked=False)) is None
  row = option(owner)
  assert row.label == "Mazda3 Centered Feedforward"
  assert row.available and row.value == row.default_value == "Off"
  request = row_change(row)
  assert "next drive" in confirmation_question(request)
  assert not owner.apply(request)
  request = replace(request, confirmation=True)
  permissions["parked_preferences"] = False
  assert not owner.apply(request)
  permissions["parked_preferences"] = True
  assert not owner.apply(replace(request, vehicle_fingerprint=CAR.MAZDA_CX_30))
  assert not owner.apply(replace(request, capability=(CAR.MAZDA_3_2019, 0)))
  assert owner.apply(request)
  assert not owner.apply(request)  # stale source
  assert params.get_bool(setting.PREFERENCE_KEY) and option(owner).value == "On"
  off = replace(row_change(option(owner)), confirmation=True)
  permissions["parked_preferences"] = False
  assert not owner.apply(off)
  permissions["parked_preferences"] = True
  assert owner.apply(off)
  assert not params.get_bool(setting.PREFERENCE_KEY)


def test_drive_latch_survives_controller_and_manager_restart(context, monkeypatch):
  params, cp, _, owner = context
  setting.freeze_drive_selection(params)
  assert not selected(params, cp)
  assert owner.apply(replace(row_change(option(owner)), confirmation=True))
  setting.freeze_drive_selection(params)
  assert not selected(params, cp)
  params.remove(setting.DRIVE_KEY)  # manager-confirmed offroad
  setting.freeze_drive_selection(params)
  assert selected(params, cp)
  assert owner.apply(replace(row_change(option(owner)), confirmation=True))
  setting.freeze_drive_selection(params)
  assert selected(params, cp)
  monkeypatch.setattr(setting, "_boot_id", lambda: b"boot-two")
  assert not selected(params, cp)
  setting.freeze_drive_selection(params)
  assert not selected(params, cp)


def test_fingerprint_mode_and_invalid_inputs(context):
  params, cp, _, owner = context
  Path(params.get_param_path(setting.PREFERENCE_KEY)).write_bytes(b"1\n")
  setting.freeze_drive_selection(params)
  assert not selected(params, cp)
  assert not option(owner).available
  params.put_bool(setting.PREFERENCE_KEY, True, block=True)
  params.remove(setting.DRIVE_KEY)
  setting.freeze_drive_selection(params)
  assert selected(params, cp)
  assert not selected(params, cp, ControllerMode.STANDARD)
  for platform in (CAR.MAZDA_3, CAR.MAZDA_3_2023, CAR.MAZDA_CX_30):
    other = CarInterface.get_non_essential_params(platform)
    assert not selected(params, other)
    owner.vehicle_params = lambda other=other: other
    assert not setting.rows(owner, parked=True)
  for flag in ("notCar", "passive", "dashcamOnly"):
    other = cp.as_reader().as_builder()
    setattr(other, flag, True)
    assert not selected(params, other)


def test_v1_confirmation_and_snapshot_do_not_migrate(context):
  params, cp, _, owner = context
  params.put_bool(setting.KEY, True, block=True)
  params.put(setting.DRIVE_KEY, "boot-one:1", block=True)
  assert option(owner).value == "Off"
  assert not selected(params, cp)
  row = option(owner)
  legacy_request = replace(row_change(row), confirmation=True, capability=row.capability[:2])
  assert not owner.apply(legacy_request)
  assert not params.get_bool(setting.PREFERENCE_KEY)
  assert owner.apply(replace(row_change(row), confirmation=True))
  setting.freeze_drive_selection(params)
  assert params.get(setting.DRIVE_KEY) == "boot-one:1"
  assert not selected(params, cp)
  params.remove(setting.DRIVE_KEY)
  setting.freeze_drive_selection(params)
  assert selected(params, cp)
