"""Read original TI2 host delivery and independent stock Hall feedback."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import NamedTuple

from opendbc.car.mazda.ti2_legacy_feedback import LegacyFeedback, LegacyFeedbackDecoder
from opendbc.car.mazda.values import MazdaFlags
from openpilot.starpilot.flm.ti2_command_source import (
  EPS_LKAS, MAX_SOURCE_AGE_NS, PANDA_REJECTED, PANDA_RETURNED, TI2_BUS, read_command_publication, verify_panda_command,
)

TI2_RETAIN = frozenset({'can', 'sendcan', 'pandaStates'})
_PRE_ROLL_NS = 1_000_000_000
_POST_ROLL_NS = 250_000_000
_PANDA_MAX_GAP_NS = 250_000_000
_LEGACY_ADDRESSES = frozenset({0x24B, 0x74B, 0x74C})


@dataclass(frozen=True)
class ConfirmedTi2Command:
  """Original Card source with a Panda return, in the native command domain."""

  frame: int
  control_ns: int
  state_ns: int
  send_ns: int
  encoder_ns: int
  requested: float
  previous_raw: int
  driver_torque: float
  limited: bool
  raw: int
  panda_return_ns: int
  observed_ns: int


class Ti2Segment(NamedTuple):
  commands: tuple[ConfirmedTi2Command, ...] = ()
  feedback: tuple[LegacyFeedback, ...] = ()
  feedback_fault_ns: tuple[int, ...] = ()


class _PandaHealth(NamedTuple):
  uptime: int
  total_tx: int
  total_rx: int
  context: tuple


def _panda_health(event):
  if not event.valid or len(event.pandaStates) < 1:
    return None
  # Panda 0 owns CAN 0–2. Additional Panda devices use a different bus offset.
  row = event.pandaStates[0]
  generation = int(row.safetyParam) & int(MazdaFlags.GEN1 | MazdaFlags.GEN2 | MazdaFlags.GEN3)
  if (
    str(row.safetyModel) != 'mazda' or generation not in (MazdaFlags.GEN2, MazdaFlags.GEN3)
    or str(row.pandaType) == 'unknown' or not row._has('canState1')
    or not row.controlsAllowed or row.heartbeatLost or row.safetyRxChecksInvalid
    or row.nmiReset or row.hardfaultReset or str(row.faultStatus) != 'none' or len(row.faults)
  ):
    return None
  bus = row.canState1
  if (
    not bus.canSpeed or bus.busOff or bus.errorWarning or bus.errorPassive
    or bus.receiveErrorCnt or bus.transmitErrorCnt
    or str(bus.lastError) not in ('noError', 'noChange')
    or str(bus.lastDataError) not in ('noError', 'noChange')
  ):
    return None
  # Counters can reflect earlier events. Any change inside the bracket refuses it.
  context = (
    str(row.pandaType), int(row.safetyParam), int(row.alternativeExperience),
    int(bus.canSpeed), int(bus.canDataSpeed), bool(bus.canfdEnabled), bool(bus.brsEnabled), bool(bus.canfdNonIso),
    int(bus.busOffCnt), int(bus.canCoreResetCnt), int(bus.totalErrorCnt), int(bus.totalTxLostCnt), int(bus.totalRxLostCnt),
    int(row.rxBufferOverflow), int(row.txBufferOverflow), int(row.spiErrorCount), int(row.safetyTxBlocked), int(row.safetyRxInvalid),
  )
  return _PandaHealth(int(row.uptime), int(bus.totalTxCnt), int(bus.totalRxCnt), context)


def _panda_covers(stamp, times, health):
  first = bisect_right(times, stamp) - 1
  last = bisect_left(times, stamp + MAX_SOURCE_AGE_NS)
  if first < 0 or last == len(times):
    return False
  context = health[times[first]]
  previous = context
  for a, b in zip(times[first:last], times[first + 1:last + 1], strict=True):
    after = health[b]
    if (
      previous is None or after is None or b - a > _PANDA_MAX_GAP_NS
      or after.context != previous.context or after.uptime < previous.uptime
      or after.total_tx < previous.total_tx or after.total_rx < previous.total_rx
    ):
      return False
    previous = after
  return context is not None and previous is not None and previous.total_tx > context.total_tx


def _can_covers(stamp, valid, invalid):
  first = bisect_right(valid, stamp) - 1
  last = bisect_left(valid, stamp + MAX_SOURCE_AGE_NS)
  if first < 0 or last == len(valid):
    return False
  if bisect_left(valid, valid[first]) != first or bisect_right(valid, valid[last]) != last + 1:
    return False
  if bisect_right(invalid, valid[last]) != bisect_left(invalid, valid[first]):
    return False
  return all(0 < b - a <= MAX_SOURCE_AGE_NS for a, b in zip(valid[first:last], valid[first + 1:last + 1], strict=True))


def _legacy_fault(address, data):
  if len(data) != 8:
    return True
  if address == 0x24B:
    return any(data[2:6]) or data[6:] != b'\x33\x33'
  return address == 0x74B and bool(data[6])


def read_ti2_segment(events, wanted_ranges):
  """Read originals from one complete retained rlog segment.

  Wanted ranges use recorded control or CAN observation time. Expand selected
  results by one second of pre-roll and 250 ms of post-roll. Read the complete
  segment for transport and health bookends. Never infer a cross-segment bond.
  """
  ranges = tuple(wanted_ranges)
  if not ranges or any(type(a) is not int or type(b) is not int or not 0 < a <= b for a, b in ranges):
    return Ti2Segment()
  spans = tuple((max(0, a - _PRE_ROLL_NS), b + _POST_ROLL_NS) for a, b in ranges)

  def wanted(stamp):
    return any(a <= stamp <= b for a, b in spans)

  feedback_decoder = LegacyFeedbackDecoder()
  feedback, feedback_fault_ns = [], []
  sources, sends, returns = [], defaultdict(list), defaultdict(list)
  source_frames, source_sends = Counter(), Counter()
  valid_can, invalid_can = [], []
  send_times, panda = defaultdict(list), {}
  for event in sorted(events, key=lambda row: row.logMonoTime):
    stamp, kind = int(event.logMonoTime), event.which()
    if kind == 'pandaStates':
      panda[stamp] = None if stamp in panda else _panda_health(event)
    elif kind == 'starpilotCarState':
      raw_source = event.starpilotCarState.ti2SteeringCommand
      if raw_source.version:
        source_frames[int(raw_source.frame)] += 1
        source_sends[int(raw_source.sendMonoTime)] += 1
        if raw_source.version == 2 and wanted(int(raw_source.controlMonoTime)):
          source = read_command_publication(event)
          if source is not None:
            sources.append((source, stamp))
    elif kind == 'sendcan':
      for frame in event.sendcan:
        if (frame.address, frame.src) == (EPS_LKAS, TI2_BUS):
          data = bytes(frame.dat)
          sends[stamp].append(data if event.valid else None)
          send_times[data].append(stamp)
    elif kind == 'can':
      (valid_can if event.valid else invalid_can).append(stamp)
      legacy = []
      for frame in event.can:
        if frame.src == TI2_BUS and frame.address in _LEGACY_ADDRESSES:
          legacy.append((frame.address, bytes(frame.dat), frame.src))
        elif event.valid and frame.address == EPS_LKAS and frame.src in (PANDA_RETURNED, PANDA_REJECTED):
          returns[bytes(frame.dat)].append((stamp, frame.src))
      if legacy and (not event.valid or any(_legacy_fault(address, data) for address, data, _ in legacy)):
        feedback_fault_ns.append(stamp)
      sample = feedback_decoder.observe_batch(stamp, legacy, valid=bool(event.valid))
      if sample is not None and wanted(stamp):
        feedback.append(sample)

  commands = []
  times = sorted(panda)
  for row, observed_ns in sorted(sources, key=lambda pair: pair[0].sendMonoTime):
    stamp, data = int(row.sendMonoTime), bytes(row.packet)
    if (
      source_frames[int(row.frame)] != 1 or source_sends[stamp] != 1 or sends[stamp] != [data]
      or bisect_right(send_times[data], stamp + MAX_SOURCE_AGE_NS) - bisect_left(send_times[data], stamp - MAX_SOURCE_AGE_NS) != 1
      or bisect_right(feedback_fault_ns, stamp + MAX_SOURCE_AGE_NS) != bisect_left(feedback_fault_ns, stamp)
      or not _can_covers(stamp, valid_can, invalid_can) or not _panda_covers(stamp, times, panda)
    ):
      continue
    proof = verify_panda_command(row, send_ns=stamp, send_packet=(EPS_LKAS, data, TI2_BUS),
                                 returned=sorted(returns[data]), observed_through_ns=valid_can[-1])
    if proof is not None and abs(proof.raw) <= 8000:
      commands.append(ConfirmedTi2Command(
        int(row.frame), int(row.controlMonoTime), int(row.consumedStateMonoTime), stamp, int(row.encoderMonoTime),
        float(row.requested), int(row.previousRaw), float(row.driverTorque), bool(row.limited), proof.raw, proof.panda_return_ns, observed_ns,
      ))
  return Ti2Segment(tuple(commands), tuple(feedback), tuple(ns for ns in feedback_fault_ns if wanted(ns)))
