from collections import deque
from types import SimpleNamespace

import pytest

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.mazda.interceptor_can import decode_ti2_command
from opendbc.car.mazda.interface import CarInterface
from opendbc.car.mazda.ti2_steering import Ti2SteeringReplay
from opendbc.car.mazda.values import CAR


def _controller(platform):
  cp = CarInterface.get_params(platform, gen_empty_fingerprint(), [], False, False, False)
  return CarInterface(cp).CC


def _compare_step(controller, replay, now, requested, *, driver=0., pressed=False, active=True, allowed=True):
  cc = structs.CarControl(latActive=active)
  cc.actuators.torque = requested
  state = SimpleNamespace(lkas_allowed_speed=allowed, cam_lkas={}, acc={'ACC_ENABLED': 0, 'ACCEL_CMD': 2000},
                          out=SimpleNamespace(steeringTorque=driver, steeringPressed=pressed, brakePressed=False, standstill=False))
  modeled = replay.step(frame=controller.frame, now_nanos=now, requested=cc.actuators.torque, driver_torque=driver,
                        steering_pressed=pressed, steering_active=active and allowed)
  actuators, packets = controller.update(cc.as_reader(), state, now)
  (packet,) = [p for p in packets if (p[0], p[2]) == (0x249, 1)]
  assert modeled == actuators.torqueOutputCan == decode_ti2_command(packet)
  return modeled


@pytest.mark.parametrize('platform', (CAR.MAZDA_3_2019, CAR.MAZDA_3_2023))
@pytest.mark.parametrize('sign', (-1, 1))
def test_ti2_replay_matches_card_through_pause_reversal_override_and_loss_of_authority(platform, sign):
  controller = _controller(platform)
  replay = Ti2SteeringReplay(controller.ccp, next_frame=0, previous_raw=0, history=())
  results = []
  for frame in range(480):
    now = 1_000_000_000 + frame * 10_000_000 + (1_000_000_000 if frame >= 8 else 0)
    raw = _compare_step(controller, replay, now, sign if frame < 230 else -sign,
                        driver=-(sign * 1600) if 215 <= frame <= 220 else 0., pressed=215 <= frame <= 220,
                        active=frame != 226, allowed=frame != 227)
    results.append(sign * raw)
  assert results[7:10] == [1688, 1688, 1808]  # The first post-pause tick keeps the old anchor.
  assert results[214] == 8000
  assert results[215] == 7920
  assert results[226:228] == [0, 0]
  assert results[-1] == -8000


def test_ti2_replays_independent_candidate_history_from_original_checkpoint():
  original = _controller(CAR.MAZDA_3_2019)
  source = Ti2SteeringReplay(original.ccp, next_frame=0, previous_raw=0, history=())
  for frame in range(30):
    _compare_step(original, source, 1_000_000_000 + frame * 10_000_000, .2)
  history = tuple(original.ti2_command_history)
  previous = original.apply_torque_last
  candidate = Ti2SteeringReplay(original.ccp, next_frame=30, previous_raw=previous, history=history)
  expected = _controller(CAR.MAZDA_3_2019)
  expected.frame = 30
  expected.apply_torque_last = previous
  expected.ti2_command_history = deque(history)
  for frame in range(30, 140):
    _compare_step(expected, candidate, 1_000_000_000 + frame * 10_000_000, -.42 if frame < 85 else .88)
  assert tuple(original.ti2_command_history) == history
  assert original.frame == source.next_frame == 30
  assert candidate.previous_raw != source.previous_raw


def test_ti2_replay_rejects_gaps_rewound_time_and_inconsistent_checkpoints():
  controller = _controller(CAR.MAZDA_3_2019)
  with pytest.raises(ValueError, match='checkpoint'):
    Ti2SteeringReplay(controller.ccp, next_frame=1, previous_raw=200, history=((1_000_000_000, 100),))
  with pytest.raises(ValueError, match='checkpoint'):
    Ti2SteeringReplay(controller.ccp, next_frame=1, previous_raw=0, history=())
  with pytest.raises(ValueError, match='history row'):
    Ti2SteeringReplay(controller.ccp, next_frame=1, previous_raw=0, history=((1_000_000_000,),))
  replay = Ti2SteeringReplay(controller.ccp, next_frame=0, previous_raw=0, history=())
  _compare_step(controller, replay, 1_000_000_000, .2)
  row = {'requested': .2, 'driver_torque': 0., 'steering_pressed': False, 'steering_active': True}
  with pytest.raises(ValueError, match='tick'):
    replay.step(frame=2, now_nanos=1_020_000_000, **row)
  with pytest.raises(ValueError, match='tick'):
    replay.step(frame=1, now_nanos=1_000_000_000, **row)
  assert replay.next_frame == 1
  _compare_step(controller, replay, 1_010_000_000, .2)
