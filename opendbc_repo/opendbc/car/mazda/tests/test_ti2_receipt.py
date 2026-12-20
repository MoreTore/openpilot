import struct

import pytest

from opendbc.can import CANPacker
from opendbc.car.mazda.ti2_receipt import BUS, PANDA_TX_BUS, PANDA_REJECTED_BUS, RECEIPT_ADDRESS, ReceiptMatcher, decode_sent_sample

START = 1_000_000_000
MS = 1_000_000


def command(counter=22, raw=-1850):
  packer = CANPacker("mazda_2019")
  return packer.make_can_msg("EPS_LKAS", BUS, {"COUNTER": counter, "LKAS_REQUEST": raw, "STEER_FEEL": 10000})


def receipt(counter=22, raw=-1850, offset=-1720, ages=0x42, version=1, bus=BUS):
  data = struct.pack(">BBhhB", version, counter, raw, offset, ages)
  return RECEIPT_ADDRESS, data + bytes([(0xA5 + sum(data)) & 0xFF]), bus


def test_receipt_keeps_command_and_observed_sent_offset_distinct():
  matcher = ReceiptMatcher()
  packet = command()
  matcher.record_command(START, packet)
  address, data, _ = packet
  assert not matcher.record_batch(START + 2 * MS, [(address, data, PANDA_TX_BUS)])
  observation, = matcher.record_batch(START + 9 * MS, [receipt()])
  assert observation.sample.accepted_raw == -1850
  assert observation.sample.sent_offset == -1720
  assert observation.command.publish_ns == START
  assert observation.sample_earliest_ns == START + 3 * MS
  assert observation.sample_latest_ns == START + 8 * MS
  assert observation.observed_ns == START + 9 * MS
  assert not matcher.record_batch(START + 10 * MS, [receipt()])


def test_echo_and_receipt_in_same_batch_are_distinct_frames():
  matcher = ReceiptMatcher()
  packet = command(counter=255, raw=8000)
  matcher.record_command(START, packet)
  address, data, _ = packet
  pair, = matcher.record_batch(START + 8 * MS, [receipt(255, 8000, 8000), (address, data, PANDA_TX_BUS)])
  assert pair.sample.sent_offset == pair.sample.accepted_raw == 8000


@pytest.mark.parametrize("scenario", (
  "no_echo", "rejected", "duplicate_echo", "wrong_counter", "wrong_command", "wrong_bus", "wrong_version", "bad_crc",
  "expired", "bad_clock_bounds", "out_of_range", "regressed_clock", "ambiguous_receipt", "ambiguous_send", "legacy_telemetry",
))
def test_incomplete_or_invalid_source_produces_no_observation(scenario):
  matcher = ReceiptMatcher()
  packet = command()
  matcher.record_command(START, packet)
  address, data, _ = packet
  feedback = receipt()
  echo = (address, data, PANDA_TX_BUS)
  echoes = [echo]
  report_ns = START + 9 * MS
  if scenario == "no_echo":
    echoes = []
  elif scenario == "rejected":
    echoes = [(address, data, PANDA_REJECTED_BUS), echo]
  elif scenario == "duplicate_echo":
    echoes = [echo, echo]
  elif scenario == "wrong_counter":
    feedback = receipt(counter=23)
  elif scenario == "wrong_command":
    feedback = receipt(raw=-1851)
  elif scenario == "wrong_bus":
    feedback = receipt(bus=2)
  elif scenario == "wrong_version":
    feedback = receipt(version=0)
  elif scenario == "bad_crc":
    feedback = (feedback[0], feedback[1][:-1] + bytes([feedback[1][-1] ^ 1]), feedback[2])
  elif scenario == "expired":
    report_ns = START + 31 * MS
  elif scenario == "bad_clock_bounds":
    feedback = receipt(ages=0xFF)
  elif scenario == "out_of_range":
    feedback = receipt(offset=-8001)
  elif scenario == "regressed_clock":
    report_ns = START + MS
  elif scenario == "ambiguous_send":
    matcher.record_command(START + MS, command())
  elif scenario == "legacy_telemetry":
    feedback = 0x74C, feedback[1], BUS
  assert not matcher.record_batch(START + 2 * MS, echoes)
  receipts = [feedback, feedback] if scenario == "ambiguous_receipt" else [feedback]
  assert not matcher.record_batch(report_ns, receipts)


def test_decode_rejects_short_payload():
  with pytest.raises(ValueError, match="length"):
    decode_sent_sample(receipt()[1][:-1])
