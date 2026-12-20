from struct import pack

import pytest

from opendbc.can import CANPacker
from openpilot.cereal import messaging
from openpilot.starpilot.flm.ti2_qualification_source import ConfirmedTi2Command, Ti2Segment, read_ti2_segment


MS = 1_000_000
SEND = 10_000_000_000
CONTROL = SEND - 2 * MS
STATE = SEND - 3 * MS
ENCODER = SEND - MS


def eps_packet(torque, counter=42):
  _, data, _ = CANPacker('mazda_2019').make_can_msg('EPS_LKAS', 1, {
    'LKAS_REQUEST': torque, 'STEER_FEEL': 10000, 'COUNTER': counter,
  })
  return data


def can_event(time, frames, *, valid=True, kind='can'):
  event = messaging.new_message(kind, len(frames), valid=valid, logMonoTime=time)
  for i, (address, data, bus) in enumerate(frames):
    getattr(event, kind)[i] = {'address': address, 'dat': data, 'src': bus}
  return event


def card_source(data, *, version=2, **source):
  fields = {
    'version': version, 'frame': 31, 'controlMonoTime': CONTROL, 'consumedStateMonoTime': STATE,
    'sendMonoTime': SEND, 'encoderMonoTime': ENCODER, 'previousRaw': -200, 'driverTorque': 16.,
    'requested': -.2, 'limited': True, 'packet': data,
  }
  fields.update(source)
  event = messaging.new_message('starpilotCarState', valid=True, logMonoTime=SEND + 10 * MS)
  event.starpilotCarState.ti2SteeringCommand = fields
  return event


def panda(time, *, tx, **overrides):
  event = messaging.new_message('pandaStates', 1, valid=True, logMonoTime=time)
  fields = {
    'safetyModel': 'mazda', 'pandaType': 'dos', 'safetyParam': 2, 'controlsAllowed': True, 'uptime': 50,
    'canState1': {'canSpeed': 500, 'totalTxCnt': tx, 'totalRxCnt': 200, 'totalErrorCnt': 4, 'canCoreResetCnt': 7},
  }
  for name, value in overrides.items():
    if name == 'canState1':
      fields[name].update(value)
    else:
      fields[name] = value
  event.pandaStates[0] = fields
  return event


def legacy(counter, *, faults=(0, 0, 0, 0), modes=0x3333, resets=0):
  return [
    (0x24B, pack('>h4BH', 0, *faults, modes), 1),
    (0x74B, pack('>hhhBB', 0, 0, 0, resets, counter), 1),
    (0x74C, pack('>hhhh', -180, 181, 185, -184), 1),
  ]


def original(*, source_version=2, raw=-247, returns=(129,), **panda_overrides):
  data = eps_packet(raw)
  return [
    panda(SEND - 30 * MS, tx=100),
    can_event(SEND - 4 * MS, legacy(24)),
    can_event(SEND, [(0x249, data, 1)], kind='sendcan'),
    can_event(SEND + 6 * MS, legacy(25) + [(0x249, data, src) for src in returns]),
    card_source(data, version=source_version),
    can_event(SEND + 16 * MS, legacy(26)),
    can_event(SEND + 26 * MS, legacy(27)),
    can_event(SEND + 36 * MS, legacy(28)),
    panda(SEND + 45 * MS, tx=106, **panda_overrides),
  ]


def read(events, ranges=((CONTROL, CONTROL + MS),)):
  return read_ti2_segment(tuple(event.as_reader() for event in events), ranges)


def test_retains_original_card_command_and_separate_stock_observations():
  segment = read(original())
  assert segment.commands == (ConfirmedTi2Command(31, CONTROL, STATE, SEND, ENCODER, -.2, -200, 16., True,
                                                 -247, SEND + 6 * MS, SEND + 10 * MS),)
  assert segment.feedback[0].observed_ns == SEND + 6 * MS
  assert segment.feedback[0].offsets == (-180, -181, -185, -184)
  assert segment.feedback_fault_ns == ()


@pytest.mark.parametrize('source_version', [0, 1, 3])
def test_older_or_unknown_card_wire_is_never_backfilled(source_version):
  segment = read(original(source_version=source_version))
  assert not segment.commands and segment.feedback


@pytest.mark.parametrize('returns', [(), (193,), (129, 193), (129, 129)])
def test_missing_rejected_or_duplicate_panda_return_cannot_confirm(returns):
  assert not read(original(returns=returns)).commands


def test_wrong_panda_bytes_do_not_match_even_when_torque_is_identical():
  events = original(returns=())
  events[3] = can_event(SEND + 6 * MS, legacy(25) + [(0x249, eps_packet(-247, counter=43), 129)])
  assert not read(events).commands


def test_rejects_an_out_of_range_native_command():
  assert not read(original(raw=-8001)).commands


@pytest.mark.parametrize('scenario', ['bad_bytes', 'duplicate', 'competing', 'overlapping_identical_send', 'multiple_sources', 'stale'])
def test_original_send_and_carrier_both_have_to_be_unambiguous(scenario):
  events = original()
  if scenario == 'bad_bytes':
    events[2].sendcan[0].dat = eps_packet(-248)
  elif scenario == 'duplicate':
    events.append(events[2])
  elif scenario == 'competing':
    events.append(can_event(SEND, [(0x249, eps_packet(-358), 1)], kind='sendcan'))
  elif scenario == 'overlapping_identical_send':
    events.append(can_event(SEND + 12 * MS, [(0x249, eps_packet(-247), 1)], kind='sendcan'))
  elif scenario == 'multiple_sources':
    events.append(card_source(eps_packet(-247), frame=32))
  else:
    events[4].logMonoTime = SEND + 31 * MS
  assert not read(events).commands


@pytest.mark.parametrize('scenario', ['invalid', 'gap', 'missing_end_can', 'duplicate', 'missing_panda_before', 'missing_panda_after', 'old_panda',
                                    'duplicate_panda', 'health_gap'])
def test_requires_closed_consistent_can_and_panda_clock_brackets(scenario):
  events = original()
  if scenario == 'invalid':
    events[5].valid = False
  elif scenario == 'gap':
    del events[5:7]
    events[5].logMonoTime = SEND + 37 * MS
  elif scenario == 'missing_end_can':
    del events[7]
  elif scenario == 'duplicate':
    events.append(events[5])
  elif scenario == 'missing_panda_before':
    del events[0]
  elif scenario == 'missing_panda_after':
    del events[-1]
  elif scenario == 'old_panda':
    events[0].logMonoTime = SEND - 250 * MS
  elif scenario == 'health_gap':
    events[-1].logMonoTime = SEND + 251 * MS
  else:
    events.append(events[0])
  assert not read(events).commands


@pytest.mark.parametrize('bad', [
  {'canState1': {'totalTxLostCnt': 1}}, {'canState1': {'totalRxLostCnt': 1}}, {'canState1': {'totalTxCnt': 100}},
  {'canState1': {'busOff': True}}, {'canState1': {'lastError': 'ackError'}}, {'canState1': {'totalErrorCnt': 5}},
  {'canState1': {'canCoreResetCnt': 8}}, {'txBufferOverflow': 1}, {'rxBufferOverflow': 1}, {'safetyTxBlocked': 1},
  {'safetyRxChecksInvalid': True}, {'heartbeatLost': True}, {'safetyModel': 'silent'}, {'safetyParam': 1}, {'uptime': 1},
])
def test_refuses_unhealthy_transport_or_changed_counters(bad):
  assert not read(original(**bad)).commands


@pytest.mark.parametrize('bad', [
  legacy(26, faults=(0, 0, 1, 0))[:1],
  legacy(26, modes=0x3332),
  legacy(26, resets=1),
  [(0x74B, bytes(7), 1)],
])
def test_explicit_legacy_fault_is_preserved_even_when_the_rest_of_the_cycle_is_missing(bad):
  events = original()
  events[5] = can_event(SEND + 16 * MS, bad)
  segment = read(events)
  assert not segment.commands
  assert segment.feedback_fault_ns == (SEND + 16 * MS,)
  assert segment.feedback and all(a.observed_ns != SEND + 16 * MS for a in segment.feedback)


def test_only_selected_windows_plus_roll_are_returned():
  events = original()
  assert read(events, ()) == Ti2Segment()
  assert read(events, ((CONTROL + 1_001 * MS, CONTROL + 1_001 * MS),)).commands == ()
  assert read(events, ((CONTROL + 999 * MS, CONTROL + 999 * MS),)).commands
  assert read(events, ((CONTROL - 250 * MS, CONTROL - 250 * MS),)).commands
  assert read(events, ((CONTROL - 251 * MS, CONTROL - 251 * MS),)).commands == ()
