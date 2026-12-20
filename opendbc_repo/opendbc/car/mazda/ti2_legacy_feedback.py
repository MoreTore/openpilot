"""Observations of the signed Hall offsets reported by shipped TI2 firmware."""

from dataclasses import dataclass
from struct import unpack


_STATUS = 0x24B
_INPUT = 0x74B
_OUTPUT = 0x74C
_REPORT = (_STATUS, _INPUT, _OUTPUT)
_BUS = 1
_ALL_DRIVE = 0x3333
_MAX_OFFSET = 8000
_MAX_GAP_NS = 30_000_000


@dataclass(frozen=True)
class LegacyFeedback:
  """Reported offsets in TI2 counts, stamped at reception of the CAN batch.

  Firmware reads CPU 0's input and output separately. CPU 1–3 are periodic
  I2C snapshots. This gives neither the sampled command nor SENT completion.
  """

  observed_ns: int
  counter: int
  offsets: tuple[int, int, int, int]


class LegacyFeedbackDecoder:
  """Accept a complete, ordered triplet only in a continuous healthy stream."""

  def __init__(self):
    self._last_batch_ns = 0
    self._previous: LegacyFeedback | None = None

  def observe_batch(self, observed_ns: int, packets: list[tuple[int, bytes, int]], *, valid: bool) -> LegacyFeedback | None:
    increasing = observed_ns > self._last_batch_ns
    self._last_batch_ns = max(0, observed_ns)
    if not valid or not increasing:
      self._previous = None
      return None

    frames = [(address, data) for address, data, bus in packets if bus == _BUS and address in _REPORT]
    if not frames:
      return None

    previous, self._previous = self._previous, None
    if tuple(address for address, _ in frames) != _REPORT or any(len(data) != 8 for _, data in frames):
      return None

    primary, fault0, fault1, fault2, fault3, modes = unpack(">h4BH", frames[0][1])
    input1, input2, input3, resets, counter = unpack(">hhhBB", frames[1][1])
    output0, output1, output2, output3 = unpack(">hhhh", frames[2][1])
    if modes != _ALL_DRIVE or (fault0 | fault1 | fault2 | fault3 | resets):
      return None

    # CPU 1 and CPU 2 report with the opposite LKAS polarity.
    offsets = (output0 - primary, input1 - output1, input2 - output2, output3 - input3)
    if any(abs(offset) > _MAX_OFFSET for offset in offsets):
      return None

    sample = LegacyFeedback(observed_ns, counter, offsets)
    if previous is None:
      self._previous = sample
      return None
    if not 0 < observed_ns - previous.observed_ns <= _MAX_GAP_NS or (counter - previous.counter) % 256 != 1:
      return None

    self._previous = sample
    return sample
