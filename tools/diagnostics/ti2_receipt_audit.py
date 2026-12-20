"""Audit Mazda TI2 command replay and stock feedback from local logs."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
from pathlib import Path

from opendbc.car.mazda.ti2_legacy_feedback import LegacyFeedbackDecoder
from opendbc.car.mazda.ti2_steering import Ti2SteeringReplay
from opendbc.car.mazda.values import InterceptorControllerParams, MazdaFlags
from opendbc.car.mazda.ti2_receipt import BUS, COMMAND_ADDRESS, RECEIPT_ADDRESS, ReceiptMatcher
from openpilot.starpilot.flm.ti2_command_source import (
  MAX_SOURCE_AGE_NS, PANDA_REJECTED, PANDA_RETURNED, read_command_publication, verify_panda_command,
)
from openpilot.tools.lib.logreader import LogReader


def verify_original_limiter(records, params):
  """Score original raw commands only after a full recorded real-time window."""
  preroll = deque(maxlen=64)
  replay = None
  verified = refused = 0
  for source, command in records:
    frame, stamp = int(source.frame), int(source.encoderMonoTime)
    if preroll:
      last_frame, last_stamp, last_raw = preroll[-1]
      if (frame != last_frame + 1 or not 0 < stamp - last_stamp <= MAX_SOURCE_AGE_NS
          or last_raw != source.previousRaw):
        preroll.clear()
        replay = None
    if replay is None and preroll and stamp - preroll[0][1] >= 300_000_000:
      replay = Ti2SteeringReplay(params, next_frame=frame, previous_raw=int(source.previousRaw),
                                 history=tuple((ns, raw) for _, ns, raw in preroll))
    if replay is not None:
      raw = replay.step(frame=frame, now_nanos=stamp, requested=float(source.requested), driver_torque=float(source.driverTorque),
                        steering_pressed=False, steering_active=True)
      if raw == command.raw:
        verified += 1
      else:
        refused += 1
        preroll.clear()
        replay = None
    preroll.append((frame, stamp, command.raw))
  return verified, refused


def _can_coverage(stamp, valid, invalid):
  # Require an unbroken recorded CAN interval around the whole echo lease.
  end = stamp + MAX_SOURCE_AGE_NS
  first = bisect_right(valid, stamp) - 1
  last = bisect_left(valid, end)
  if first < 0 or last == len(valid):
    return False
  if bisect_right(invalid, valid[last]) != bisect_left(invalid, valid[first]):
    return False
  return all(after - before <= MAX_SOURCE_AGE_NS for before, after in zip(valid[first:last], valid[first + 1:last + 1], strict=True))


def audit(paths):
  matcher = ReceiptMatcher()
  legacy = LegacyFeedbackDecoder()
  stats = Counter(commands=0, receipt_frames=0, matched=0, different_offset=0, card_command_sources=0, matched_card_sources=0,
                  stock_feedback=0, panda_accepted_sources=0, limiter_reconstructed=0, limiter_mismatch=0)
  params = None
  # Allow a receipt from the prior segment to meet a Card carrier at the boundary.
  pending = {}
  for path in paths:
    sources, sends, returns = defaultdict(list), Counter(), defaultdict(list)
    valid_can, invalid_can = [], []
    events = sorted((event for event in LogReader(str(path)) if event.which() in ("can", "sendcan", "starpilotCarState", "carParams")),
                    key=lambda event: event.logMonoTime)
    for event in events:
      stamp = int(event.logMonoTime)
      kind = event.which()
      if not event.valid:
        if kind == "can":
          invalid_can.append(stamp)
          legacy.observe_batch(stamp, [], valid=False)
        continue
      for key in tuple(pending):
        if stamp - key[0] > 30_000_000:
          del pending[key]
      if kind == "carParams":
        cp = event.carParams
        params = InterceptorControllerParams(cp) if cp.brand == "mazda" and cp.flags & (MazdaFlags.GEN2 | MazdaFlags.GEN3) else None
      elif kind == "starpilotCarState":
        source = read_command_publication(event)
        if source is not None:
          stats["card_command_sources"] += 1
          key = int(source.sendMonoTime), bytes(source.packet)
          pending[key] = pending.get(key, 0) | 1
          sources[key].append(source)
      elif kind == "sendcan":
        for frame in event.sendcan:
          if (frame.address, frame.src) == (COMMAND_ADDRESS, BUS):
            stats["commands"] += 1
            data = bytes(frame.dat)
            sends[stamp, data] += 1
            matcher.record_command(stamp, (frame.address, data, frame.src))
      else:
        valid_can.append(stamp)
        packets = [(frame.address, bytes(frame.dat), frame.src) for frame in event.can
                   if frame.address in (COMMAND_ADDRESS, RECEIPT_ADDRESS, 0x24B, 0x74B, 0x74C)]
        stats["stock_feedback"] += legacy.observe_batch(stamp, packets, valid=True) is not None
        for address, data, bus in packets:
          if address == COMMAND_ADDRESS and bus in (PANDA_RETURNED, PANDA_REJECTED):
            returns[data].append((stamp, bus))
        stats["receipt_frames"] += sum(address == RECEIPT_ADDRESS and bus == BUS for address, _, bus in packets)
        for output in matcher.record_batch(stamp, packets):
          stats["matched"] += 1
          stats["different_offset"] += output.sample.sent_offset != output.sample.accepted_raw
          key = output.command.publish_ns, output.command.data
          pending[key] = pending.get(key, 0) | 2
      for key in tuple(pending):
        if pending[key] == 3:
          stats["matched_card_sources"] += 1
          pending[key] = 4
    native = []
    for (send_ns, data), rows in sorted(sources.items()):
      if len(rows) != 1 or sends[send_ns, data] != 1 or not _can_coverage(send_ns, valid_can, invalid_can):
        continue
      source, = rows
      proof = verify_panda_command(source, send_ns=send_ns, send_packet=(COMMAND_ADDRESS, data, BUS),
                                   returned=sorted(returns.get(data, ())), observed_through_ns=valid_can[-1])
      if proof is not None:
        stats["panda_accepted_sources"] += 1
        if source.version == 2:
          native.append((source, proof))
    if params is not None:
      verified, refused = verify_original_limiter(native, params)
      stats["limiter_reconstructed"] += verified
      stats["limiter_mismatch"] += refused
  return stats


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("rlog", type=Path, nargs="+")
  args = parser.parse_args()
  paths = [path.resolve(strict=True) for path in args.rlog]
  if any(not path.is_file() for path in paths):
    parser.error("each input must be a local rlog file")
  print(dict(audit(paths)))
