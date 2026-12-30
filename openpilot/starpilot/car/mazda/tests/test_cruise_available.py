from dataclasses import replace

import pytest

from opendbc.car.mazda.values import CAR
from openpilot.starpilot.aol.intent import AOL_TOGGLE, AolSettings
from openpilot.starpilot.aol.tests.test_mazda_eps_recovery import setup, set_events
from openpilot.starpilot.car.mazda.stock_intent import MazdaStockCardIntent
from openpilot.starpilot.tests.test_ford_reverse_intent import NOW, PRODUCER, change, native_change, sample


@pytest.mark.parametrize("profile", [CAR.MAZDA_CX5, CAR.MAZDA_3_2019, CAR.MAZDA_3_2023])
@pytest.mark.parametrize("standard_enabled", [False, True])
def test_available_is_not_a_toggle(profile, standard_enabled):
  cp, cs, _ = setup(profile)
  owner = MazdaStockCardIntent(cp, AolSettings(True, 0., 0, 0, (0, 0, 0), (0, 0, 0)))
  for tick, (main, engaged, brake) in enumerate([
    (False, False, False), (True, True, False), (True, False, True), (True, False, True),
    (True, False, False), (False, False, False), (True, False, False),
  ]):
    cs.cruiseState.available, cs.cruiseState.enabled, cs.brakePressed = main, engaged, brake
    owner.update(cs.as_reader(), now_ns=NOW + tick * 10_000_000, fault_active=False,
                 standard_enabled=standard_enabled and engaged)
    assert owner.output(cs) == (main, False, False)
  owner.settings = replace(owner.settings, enabled=False)
  owner.update(cs.as_reader(), now_ns=NOW + 100_000_000, fault_active=False)
  assert not owner.output(cs)[0]


@pytest.mark.parametrize('release_during_fault', [True, False])
@pytest.mark.parametrize('fault', ['native', 'steering', 'acc'])
def test_fault_discards_pending_cancel_without_latching_main_off(fault, release_during_fault):
  cp, cs, _ = setup()
  owner = MazdaStockCardIntent(cp, AolSettings(True, 0., 0, 0, (0, 0, 0), (AOL_TOGGLE, 0, 0)))
  cs.cruiseState.available = False
  owner.update(cs, now_ns=1)
  cs.cruiseState.available = True
  owner.update(cs, now_ns=2)
  cs.buttonEvents = [{'type': 'cancel', 'pressed': True}]
  owner.update(cs, now_ns=3)
  assert owner.allowed_latch
  release = [{'type': 'cancel', 'pressed': False}]
  cs.buttonEvents = release if release_during_fault else []
  cs.accFaulted = fault == 'acc'
  owner.update(cs, now_ns=4, fault_active=fault == 'steering', native_rejection_ns=4 if fault == 'native' else 0)
  assert not owner.allowed_latch
  cs.accFaulted = False
  cs.buttonEvents = [] if release_during_fault else release
  owner.update(cs, now_ns=5, fault_active=False)
  assert owner.output(cs) == (True, False, False)


def combined(axis):
  axis.mode = 'combined'
  axis.desiredLongitudinal = axis.longitudinalActive = True


@pytest.mark.parametrize('order', ['native_first', 'panda_first', 'events_first', 'cruise_off_first'])
@pytest.mark.parametrize('fault', [None, 'steering_denied', 'panda_fault', 'stale', 'new_session', 'cancel'])
def test_brake_withdraws_only_speed_control(order, fault):
  cp, cs, feedback = setup(CAR.MAZDA_3_2019, acc=True)
  assert cp.openpilotLongitudinalControl
  for tick in range(2, 6):
    now = NOW + tick * 10_000_000
    cs.brakePressed = tick >= 3 and not (order == 'cruise_off_first' and tick == 3)
    cs.cruiseState.enabled = tick < 3
    sm, native = sample(cp, now, now, tick, event_stamp=now)
    if tick == 2 or tick == 3 and order != 'events_first':
      change(sm, 'aolAxisState', combined)
      set_events(sm)
    else:
      set_events(sm, {'name': 'pedalPressed', 'userDisable': True}, {'name': 'pcmDisable', 'userDisable': True})
    # Panda can withdraw LONG before the host stops requesting it. Its health
    # message can also arrive one frame before the corresponding safety wire.
    change(sm, 'pandaStates', lambda pandas: setattr(pandas[0], 'controlsAllowed', cs.cruiseState.enabled))
    old_grant = tick == 3 and order == 'panda_first'
    long_allowed = tick == 2 or old_grant
    native = native_change(sm, native, requestedLongitudinal=tick <= 3, longitudinalAllowed=long_allowed,
                           sourcePandaStatesMonoTime=now - (10_000_000 if old_grant else 0),
                           pandaInventory=(replace(native.pandaInventory[0], controlsAllowed=long_allowed),))
    if tick == 3:
      if fault == 'steering_denied':
        native_change(sm, native, lateralAllowed=False)
      elif fault == 'panda_fault':
        change(sm, 'pandaStates', lambda pandas: setattr(pandas[0], 'safetyRxChecksInvalid', True))
      elif fault == 'stale':
        now += 31_000_000
      elif fault == 'new_session':
        native_change(sm, native, axisSessionId='other')
      elif fault == 'cancel':
        set_events(sm, {'name': 'buttonCancel', 'userDisable': True})
    lost = feedback.observe(sm, cp, cs, now, latched=True, intent_producer_session=PRODUCER)
    if tick == 3 and fault:
      assert lost
      return
    assert not lost and not feedback.failed
  assert feedback.lateral_only_baseline
