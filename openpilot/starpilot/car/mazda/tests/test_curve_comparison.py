from dataclasses import replace
import json
import math

import pytest

from opendbc.car.car_helpers import interfaces
from opendbc.car.mazda.values import CAR
from openpilot.common.params import Params
from openpilot.starpilot.car.mazda import curve_comparison as compare
from openpilot.starpilot.car.mazda.curve_shadow import Shadow
from openpilot.starpilot.car.mazda.tests.test_curve_blend import Samples
from openpilot.starpilot.ui.feature_settings_owner import FeatureSettingsOwner
from openpilot.starpilot.ui.feature_settings_state import row_change
from openpilot.starpilot.ui.vehicle_bool import VEHICLE_BOOL_KEYS, confirmation_question


@pytest.fixture
def context(tmp_path):
  params = Params(str(tmp_path))
  cp = interfaces[CAR.MAZDA_3_2019].get_non_essential_params(CAR.MAZDA_3_2019)
  can_change = {"parked_preferences": True, "vehicle": True}
  owner = FeatureSettingsOwner(params, lambda k: can_change.get(k, True), vehicle_params=lambda: cp,
                               vehicle_fingerprint=lambda: cp.carFingerprint)
  return owner, cp, can_change


def rows(owner, parked=True):
  return owner.snapshot("vehicle", parked=parked, system_long=True, lateral_context=True, metric=False).rows


def option(owner, parked=True):
  return next(r for r in rows(owner, parked) if r.key == compare.KEY)


def test_parked_toggle(context):
  owner, cp, can_change = context
  params = owner.params
  assert compare.KEY in VEHICLE_BOOL_KEYS
  assert not compare.should_run(True, params, cp)
  assert not option(owner, False).available
  assert row_change(option(owner, False)) is None
  row = option(owner)
  assert row.available and row.value == row.default_value == "Off"
  request = row_change(row)
  assert request is not None and request.value == "On"
  assert "existing tune" in confirmation_question(request)
  assert not owner.apply(request)
  request = replace(request, confirmation=True)
  for permission in can_change:
    can_change[permission] = False
    assert not owner.apply(request)
    can_change[permission] = True
  assert not owner.apply(replace(request, vehicle_fingerprint="MAZDA_CX_30"))
  assert owner.apply(request)
  assert not owner.apply(request)  # stale source
  assert not compare.should_run(False, params, cp)
  assert compare.should_run(True, params, cp)
  assert option(owner).value == "On"
  assert not option(owner, False).available
  assert owner.apply(replace(row_change(option(owner)), confirmation=True))
  assert not compare.should_run(True, params, cp)


def test_exact_vehicle_and_preference(context):
  owner, cp, _ = context
  store = compare.Store(owner.params)
  for value in (b"true", b"1\n", b"1" * 10):
    store.get_param_path(compare.KEY).write_bytes(value)
    assert not compare.should_run(True, owner.params, cp)
    assert not option(owner).available
  store.get_param_path(compare.KEY).write_bytes(b"1")
  for platform in (CAR.MAZDA_CX_30, CAR.MAZDA_CX_50, CAR.MAZDA_CX5_2022):
    other = interfaces[platform].get_non_essential_params(platform)
    assert not compare.should_run(True, owner.params, other)
    owner.vehicle_params = lambda other=other: other
    assert not any(r.key == compare.KEY for r in rows(owner))
  cp.passive = True
  assert not compare.should_run(True, owner.params, cp)
  assert not compare.should_run(True, owner.params, None)


def test_observer_skips_invalid_comparisons():
  for key, attr, value in (("carParams", "brand", "other"), ("carParams", "notCar", True), ("carParams", "passive", True)):
    sm = Samples()
    setattr(sm[key], attr, value)
    assert Shadow().sample(sm, 10**9) is None
  sm = Samples()
  sm["carOutput"].actuatorsOutput.torque = math.nan
  assert Shadow().sample(sm, 10**9) is None


def test_summary_after_warmup_only(context):
  owner, _, _ = context
  store = compare.Store(owner.params)
  stats = compare.Comparison()
  for second in (0., 3.):
    for i in range(110):
      stats.add((second + .01 * i, 20., 0., 0., 0., 0., .1, .25, -.25 if i < 105 else .25, .15))
    stats.add(None)
  assert stats.samples == 20 and stats.opposite == 10
  stats.save(store)
  path = store.get_param_path(compare.RESULT)
  assert path.stat().st_size < compare.MAX_BYTES and not path.stat().st_mode & 0o077
  data = json.loads(path.read_bytes())
  assert set(data) == {"samples", "opposite", "command_rmse", "pooled_rmse", "blended_rmse"}
  assert data["pooled_rmse"] == pytest.approx(.15)
  assert data["blended_rmse"] == pytest.approx(.05)
  assert data["command_rmse"] == pytest.approx(math.sqrt(.125))
  assert any(r.label == "Opposite requests" and r.value == "50.0%" for r in rows(owner))
  assert not any(r.label == "Opposite requests" for r in rows(owner, False))
  path.write_bytes(b"bad result")
  assert not compare.last_result(store)
  assert option(owner).available


def test_managed_session_flushes_on_stop(context, monkeypatch, capsys):
  from openpilot.cereal import messaging
  from openpilot.common import params
  from openpilot.system.manager.process_config import managed_processes

  owner, cp, _ = context
  process = managed_processes["mazda3_compare"]
  assert not process.should_run(True, owner.params, cp)
  assert owner.apply(replace(row_change(option(owner)), confirmation=True))
  assert process.should_run(True, owner.params, cp)
  assert not process.should_run(False, owner.params, cp)
  clock = [10**9]

  class Subscriber(Samples):
    updated = {"carState": True}

    def update(self, timeout):
      if clock[0] >= 2_500_000_000:
        raise KeyboardInterrupt
      clock[0] += 10_000_000
      self["deviceMotion"].timestamp = clock[0]
      self.logMonoTime = dict.fromkeys(self.logMonoTime, clock[0])

  monkeypatch.setattr(messaging, "SubMaster", lambda services, poll: Subscriber())
  monkeypatch.setattr(messaging, "PubMaster", lambda *a, **kw: pytest.fail("shadow may not publish"))
  monkeypatch.setattr(params, "Params", lambda: owner.params)
  monkeypatch.setattr(compare.os, "nice", lambda _: None)
  monkeypatch.setattr(compare.time, "monotonic_ns", lambda: clock[0])
  with pytest.raises(KeyboardInterrupt):
    compare.main()
  assert not capsys.readouterr().out
  assert any(r.label == "Last curve comparison" and r.value == "50 samples" for r in rows(owner))
  owner.params.put_bool("JoystickDebugMode", True, block=True)
  assert not process.should_run(True, owner.params, cp)
