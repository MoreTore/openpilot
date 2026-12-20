"""Offline witness for the TI2 diagnostic build's primary SENT output."""

from dataclasses import dataclass
from struct import unpack

from opendbc.car.mazda.interceptor_can import decode_ti2_command


COMMAND_ADDRESS = 0x249
RECEIPT_ADDRESS = 0x74D
BUS = 1
PANDA_TX_BUS = 0x80 | BUS
PANDA_REJECTED_BUS = 0xC0 | BUS
RECEIPT_VERSION = 1
MAX_RECEIPT_NS = 30_000_000
MS_NS = 1_000_000


@dataclass(frozen=True)
class SentSample:
  counter: int
  accepted_raw: int
  sent_offset: int
  command_to_sample_ms: int
  sample_to_receipt_ms: int


def decode_sent_sample(data: bytes) -> SentSample:
  if len(data) != 8 or (0xA5 + sum(data[:-1])) & 0xFF != data[-1]:
    raise ValueError("TI2 receipt length or checksum")
  version, counter, request, offset, ages, _ = unpack(">BBhhBB", data)
  if version != RECEIPT_VERSION or abs(request) > 8000 or abs(offset) > 8000:
    raise ValueError("TI2 receipt version or torque bounds")
  return SentSample(counter, request, offset, ages >> 4, ages & 0xF)


@dataclass(frozen=True)
class Command:
  publish_ns: int
  data: bytes


@dataclass(frozen=True)
class OutputObservation:
  command: Command
  echo_ns: int
  observed_ns: int
  sample_earliest_ns: int
  sample_latest_ns: int
  sample: SentSample


class ReceiptMatcher:
  """Match original send bytes, Panda acceptance and a bounded TI2 sample.

  A matching receipt can report a different offset. Its time bounds use the
  published send and CAN receipt clocks and the firmware's 1 ms tick ages.
  Each CAN event's timestamp is a batch observation time.
  """

  def __init__(self):
    self.commands: dict[tuple[int, int], Command] = {}
    self.echoes: dict[tuple[int, int], int] = {}
    self.now_ns = 0

  def _advance(self, stamp: int):
    if not 0 < self.now_ns <= stamp:
      self.commands.clear()
      self.echoes.clear()
    self.now_ns = stamp
    for key, command in tuple(self.commands.items()):
      if stamp - command.publish_ns > MAX_RECEIPT_NS:
        del self.commands[key]
        self.echoes.pop(key, None)

  def record_command(self, stamp: int, packet: tuple[int, bytes, int]):
    self._advance(stamp)
    raw = decode_ti2_command(packet)
    if stamp <= 0 or raw is None:
      return
    data = packet[1]
    key = data[6], raw
    if key in self.commands:
      # Ambiguous counter reuse cannot identify an original command.
      self.commands[key] = Command(stamp, b"")
      self.echoes.pop(key, None)
    else:
      self.commands[key] = Command(stamp, data)

  def record_batch(self, stamp: int, packets: list[tuple[int, bytes, int]]) -> tuple[OutputObservation, ...]:
    self._advance(stamp)
    # Scan echoes before receipts because Panda can aggregate them into one event.
    for address, data, bus in packets:
      if bus not in (PANDA_TX_BUS, PANDA_REJECTED_BUS):
        continue
      raw = decode_ti2_command((address, data, BUS))
      if raw is None:
        continue
      key = data[6], raw
      command = self.commands.get(key)
      if command is None or data != command.data:
        continue
      if bus == PANDA_REJECTED_BUS or key in self.echoes:
        self.commands[key] = Command(command.publish_ns, b"")
        self.echoes.pop(key, None)
      elif stamp > command.publish_ns:
        self.echoes[key] = stamp

    samples: dict[tuple[int, int], list[SentSample]] = {}
    for address, data, bus in packets:
      if address == RECEIPT_ADDRESS and bus == BUS:
        try:
          sample = decode_sent_sample(data)
        except ValueError:
          continue
        key = sample.counter, sample.accepted_raw
        samples.setdefault(key, []).append(sample)

    observations = []
    for key, rows in samples.items():
      command = self.commands.get(key)
      echo = self.echoes.get(key)
      if command is None or echo is None:
        continue
      # Consume at most once, including duplicate or contradictory receipts.
      self.commands[key] = Command(command.publish_ns, b"")
      del self.echoes[key]
      if len(rows) != 1:
        continue
      sample, = rows
      earliest = command.publish_ns + max(0, sample.command_to_sample_ms - 1) * MS_NS
      latest = stamp - max(0, sample.sample_to_receipt_ms - 1) * MS_NS
      if command.publish_ns < echo <= stamp and earliest <= latest:
        observations.append(OutputObservation(command, echo, stamp, earliest, latest, sample))
    return tuple(observations)
