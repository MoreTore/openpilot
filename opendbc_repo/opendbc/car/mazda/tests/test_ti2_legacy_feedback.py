from struct import pack

import pytest

from opendbc.car.mazda.ti2_legacy_feedback import LegacyFeedback, LegacyFeedbackDecoder


START = 1_000_000_000
MS = 1_000_000


def group(counter, *, bus=1, faults=(0, 0, 0, 0), modes=0x3333, reset=0, output=(225, 220, -60, -250)):
  return [
    (0x24B, pack(">h4BH", 100, *faults, modes), bus),
    (0x74B, pack(">hhhBB", 400, -100, -250, reset, counter), bus),
    (0x74C, pack(">hhhh", *output), bus),
  ]


def test_reports_signed_offsets_and_recognizes_counter_wrap():
  decoder = LegacyFeedbackDecoder()
  assert decoder.observe_batch(START, group(255), valid=True) is None
  next_tick = START + 10 * MS
  packets = [(0x249, bytes(8), 129), *group(0), *group(80, bus=2)]
  assert decoder.observe_batch(next_tick, packets, valid=True) == LegacyFeedback(next_tick, 0, (125, 180, -40, 0))


def test_unrelated_can_batch_can_be_between_telemetry_cycles():
  decoder = LegacyFeedbackDecoder()
  assert decoder.observe_batch(START, group(10), valid=True) is None
  assert decoder.observe_batch(START + MS, [(0x249, bytes(8), 1)], valid=True) is None
  assert decoder.observe_batch(START + 10 * MS, group(11), valid=True) is not None


@pytest.mark.parametrize("bad", [
  group(2)[:2],
  group(2)[2:],
  group(2)[::-1],
  [*group(2), group(2)[2]],
  [*group(2), group(2, output=(225, 221, -60, -250))[2]],
  [*group(2)[:2], (0x74C, bytes(7), 1)],
  group(2, faults=(0, 0, 0, 5)),
  group(2, modes=0x3323),
  group(2, reset=1),
  group(2, output=(8101, 220, -60, -250)),
])
def test_missing_or_unhealthy_source_cannot_produce_observation(bad):
  decoder = LegacyFeedbackDecoder()
  assert decoder.observe_batch(START, group(1), valid=True) is None
  assert decoder.observe_batch(START + 10 * MS, bad, valid=True) is None
  assert decoder.observe_batch(START + 20 * MS, group(3), valid=True) is None
  assert decoder.observe_batch(START + 30 * MS, group(4), valid=True) is not None


@pytest.mark.parametrize(("stamp", "counter", "valid"), [
  (START + 10 * MS, 2, False),
  (START + 10 * MS, 3, True),
  (START + 10 * MS, 1, True),
  (START + 10 * MS, 0, True),
  (START, 2, True),
  (START - MS, 2, True),
  (START + 31 * MS, 2, True),
])
def test_counter_clock_or_validity_break_requires_a_new_continuous_pair(stamp, counter, valid):
  decoder = LegacyFeedbackDecoder()
  assert decoder.observe_batch(START, group(1), valid=True) is None
  assert decoder.observe_batch(stamp, group(counter), valid=valid) is None
  assert decoder.observe_batch(stamp + 10 * MS, group(7), valid=True) is None
  assert decoder.observe_batch(stamp + 20 * MS, group(8), valid=True) is not None


def test_ignores_echo_frames_and_other_buses():
  decoder = LegacyFeedbackDecoder()
  assert decoder.observe_batch(START, group(1, bus=129) + group(1, bus=2), valid=True) is None
  assert decoder.observe_batch(START + 10 * MS, group(2), valid=True) is None
  assert decoder.observe_batch(START + 20 * MS, group(3), valid=True) is not None


def test_does_not_reassemble_a_report_across_can_batches():
  decoder = LegacyFeedbackDecoder()
  assert decoder.observe_batch(START, group(1), valid=True) is None
  packets = group(2)
  assert decoder.observe_batch(START + 10 * MS, packets[:2], valid=True) is None
  assert decoder.observe_batch(START + 11 * MS, packets[2:], valid=True) is None
  assert decoder.observe_batch(START + 20 * MS, group(3), valid=True) is None
  assert decoder.observe_batch(START + 30 * MS, group(4), valid=True) is not None
