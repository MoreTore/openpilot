"""Audit command-linked TI2 diagnostic receipts from local logs without creating learner evidence."""

import argparse
from collections import Counter
from pathlib import Path

from opendbc.car.mazda.ti2_receipt import BUS, COMMAND_ADDRESS, RECEIPT_ADDRESS, ReceiptMatcher
from openpilot.tools.lib.logreader import LogReader


def audit(paths):
  matcher = ReceiptMatcher()
  stats = Counter(commands=0, receipt_frames=0, matched=0, different_offset=0)
  for path in paths:
    events = sorted((event for event in LogReader(str(path)) if event.which() in ("can", "sendcan")),
                    key=lambda event: event.logMonoTime)
    for event in events:
      if not event.valid:
        continue
      stamp = int(event.logMonoTime)
      if event.which() == "sendcan":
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
  return stats


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("rlog", type=Path, nargs="+")
  args = parser.parse_args()
  paths = [path.resolve(strict=True) for path in args.rlog]
  if any(not path.is_file() for path in paths):
    parser.error("each input must be a local rlog file")
  print(dict(audit(paths)))
