from dataclasses import replace
from types import SimpleNamespace

import pytest
from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.mazda.interface import CarInterface
from opendbc.car.mazda.values import CAR
from openpilot.starpilot.aol.intent import AOL_TOGGLE, AolSettings
from openpilot.starpilot.aol.runtime import decide_axes
from openpilot.starpilot.car.mazda.stock_intent import MazdaStockCardIntent


@pytest.fixture(params=[CAR.MAZDA_CX5_2022, CAR.MAZDA_CX9_2021, CAR.MAZDA_3_2019, CAR.MAZDA_3_2023])
def mazda(request):
  cp = CarInterface.get_params(request.param, gen_empty_fingerprint(), [], False, False, False)
  cp.alternativeExperience = 32
  owner = MazdaStockCardIntent(cp, AolSettings(True, 0., 0, 0, (0, 0, 0), (0, 0, 0)))
  cs = structs.CarState(canValid=True, gearShifter='drive', vEgo=20.)
  cs.cruiseState.available = True
  return owner, cs


@pytest.mark.parametrize('action', [0, AOL_TOGGLE])
@pytest.mark.parametrize('engaged,braking', [(False, False), (True, False), (False, True)])
def test_first_frame_and_settings_change_follow_held_main(mazda, action, engaged, braking):
  owner, cs = mazda
  cs.cruiseState.enabled, cs.brakePressed = engaged, braking
  for tick, enabled in enumerate((True, False, True), 1):
    owner.settings = replace(owner.settings, enabled=enabled, main_action=action, lkas_action=action)
    owner.update(cs.as_reader(), now_ns=tick)
    assert owner.output(cs) == (enabled, False, False)


@pytest.mark.parametrize('blocker', ['can', 'timeout', 'steering', 'acc', 'fault', 'native'])
def test_current_fault_blocks_request_without_remembering_main_off(mazda, blocker):
  owner, cs = mazda
  cs.canValid = blocker != 'can'
  cs.canTimeout = blocker == 'timeout'
  cs.steerFaultPermanent = blocker == 'steering'
  cs.accFaulted = blocker == 'acc'
  for tick in (1, 2):
    owner.update(cs, now_ns=tick, fault_active=blocker == 'fault', native_rejection_ns=1 if blocker == 'native' else 0)
    assert not owner.output(cs)[0]
  cs.canValid = True
  cs.canTimeout = cs.steerFaultPermanent = cs.accFaulted = False
  owner.update(cs, now_ns=3, fault_active=False)
  assert owner.output(cs)[0]


@pytest.mark.parametrize('gear', ['park', 'reverse', 'neutral', 'unknown', 'drive'])
@pytest.mark.parametrize('grant', [None, False, True])
def test_main_cannot_supply_steering_permission(mazda, gear, grant):
  owner, cs = mazda
  cs.gearShifter = gear
  owner.update(cs, now_ns=1)
  request, pause_lat, pause_long = owner.output(cs)
  native = None if grant is None else SimpleNamespace(requestedLateral=True, lateralAllowed=grant,
                                                     requestedLongitudinal=False, longitudinalAllowed=False)
  axes = decide_axes(standard_lateral=False, standard_longitudinal=False,
    intent=SimpleNamespace(allowedLatch=request, pauseLateral=pause_lat, pauseLongitudinal=pause_long),
    native=native, car_state=cs, initialized=True, model_ready=True, no_entry=False,
    immediate_disable=False, dm_lockout=False, pause_brake_mps=0.)
  assert axes.lateral_active == (gear == 'drive' and grant is True)
  assert not axes.desired_longitudinal and not axes.longitudinal_active
