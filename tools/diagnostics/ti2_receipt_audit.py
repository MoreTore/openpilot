"""Audit command-linked TI2 diagnostic receipts from local logs without creating learner evidence."""

import argparse
from collections import Counter
from pathlib import Path

from opendbc.car.mazda.ti2_receipt import BUS, COMMAND_ADDRESS, RECEIPT_ADDRESS, ReceiptMatcher
from openpilot.starpilot.flm.ti2_command_source import read_command_publication
from openpilot.tools.lib.logreader import LogReader


def audit(paths):
  matcher = ReceiptMatcher()
  stats = Counter(commands=0, receipt_frames=0, matched=0, different_offset=0, card_command_sources=0, matched_card_sources=0)
  # Allow a receipt from the prior segment to meet a Card carrier at the boundary.
  pending = {}
  for path in paths:
    events = sorted((event for event in LogReader(str(path)) if event.which() in ("can", "sendcan", "starpilotCarState")),
                    key=lambda event: event.logMonoTime)
    for event in events:
      if not event.valid:
        continue
      stamp = int(event.logMonoTime)
      for key in tuple(pending):
        if stamp - key[0] > 30_000_000:
          del pending[key]
      if event.which() == "starpilotCarState":
        source = read_command_publication(event)
        if source is not None:
          stats["card_command_sources"] += 1
          key = int(source.sendMonoTime), bytes(source.packet)
          pending[key] = pending.get(key, 0) | 1
      elif event.which() == "sendcan":
        for frame in event.sendcan:
          if (frame.address, frame.src) == (COMMAND_ADDRESS, BUS):
            stats["commands"] += 1
            matcher.record_command(stamp, (frame.address, bytes(frame.dat), frame.src))
      else:
        packets = [(frame.address, bytes(frame.dat), frame.src) for frame in event.can
                   if frame.address in (COMMAND_ADDRESS, RECEIPT_ADDRESS)]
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
  return stats


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("rlog", type=Path, nargs="+")
  args = parser.parse_args()
  paths = [path.resolve(strict=True) for path in args.rlog]
  if any(not path.is_file() for path in paths):
    parser.error("each input must be a local rlog file")
  print(dict(audit(paths)))
