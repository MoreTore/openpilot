from dataclasses import replace
from types import SimpleNamespace

import pytest

from opendbc.car.mazda.ti2_legacy_feedback import LegacyFeedback
from openpilot.starpilot.flm.ti2_qualification_feedback import check_stock_ti2_feedback


START = 1_000_000_000
END = 3_000_000_000
TICK = 10_000_000


def _inputs(command=1200):
  commands = [
    SimpleNamespace(send_ns=t - 2_000_000, panda_return_ns=t + 1_000_000, raw=command)
    for t in range(START - 10 * TICK, END + 30 * TICK, TICK)
  ]
  # A 100 Hz legacy counter crosses zero during the scored window.
  feedback = [LegacyFeedback(t, (180 + i) % 256, (command - 14, command + 13, command - 5, command + 35))
              for i, t in enumerate(range(START, END + TICK, TICK))]
  return commands, feedback


@pytest.mark.parametrize('command', [1200, -1200])
def test_shipped_feedback_checks_both_polarities_without_command_ids(command):
  records, feedback = _inputs(command)
  feedback = [row for i, row in enumerate(feedback) if i % 11 not in (6, 7)]
  result = check_stock_ti2_feedback(records, feedback, START, END)
  assert result['qualified'] and result['informative_samples'] == len(feedback)


def test_feedback_distinct_from_panda_receipt():
  records, feedback = _inputs()
  assert check_stock_ti2_feedback(records, [], START, END)['reason'] == 'stock_ti2_feedback_insufficient_coverage'
  assert check_stock_ti2_feedback([], feedback, START, END)['reason'] == 'stock_ti2_feedback_missing_causal_context'


@pytest.mark.parametrize(('offset', 'reason'), [
  (-1200, 'stock_ti2_feedback_opposing_command_range'),
  (0, 'stock_ti2_feedback_inconsistent_response'),
  (4000, 'stock_ti2_feedback_inconsistent_response'),
])
def test_feedback_rejects_wrong_direction_stuck_or_oversized(offset, reason):
  records, feedback = _inputs()
  output = [replace(row, offsets=(offset,) * 4) for row in feedback]
  result = check_stock_ti2_feedback(records, output, START, END)
  assert not result['qualified'] and result['reason'] == reason


def test_transient_noisy_measurement_does_not_exclude_a_healthy_window():
  records, feedback = _inputs()
  feedback[50] = replace(feedback[50], offsets=(1200, 1700, 1200, 1200))
  result = check_stock_ti2_feedback(records, feedback, START, END)
  assert result['qualified'] and result['consistent_samples'] == len(feedback) - 1


def test_sustained_loss_of_agreement_cannot_hide_in_long_window():
  records, feedback = _inputs()
  feedback[100:110] = [replace(row, offsets=(0,) * 4) for row in feedback[100:110]]
  result = check_stock_ti2_feedback(records, feedback, START, END)
  assert not result['qualified'] and result['reason'] == 'stock_ti2_feedback_inconsistent_response'


def test_feedback_fault_takes_precedence_over_healthy_samples():
  records, feedback = _inputs()
  for fault in (START - TICK, START, END):
    result = check_stock_ti2_feedback(records, feedback, START, END, fault_ns=(fault,))
    assert not result['qualified'] and result['reason'] == 'stock_ti2_feedback_reported_fault'
  assert check_stock_ti2_feedback(records, feedback, START, END, fault_ns=(START - 90 * TICK, END + TICK))['qualified']


def test_feedback_with_zero_command_is_not_qualifying_excitation():
  records, feedback = _inputs(0)
  result = check_stock_ti2_feedback(records, feedback, START, END)
  assert not result['qualified'] and result['reason'] == 'stock_ti2_feedback_insufficient_excitation'


def test_rejects_duplicate_or_reordered_samples():
  records, feedback = _inputs()
  bad = [*feedback[:20], feedback[19], *feedback[20:]]
  assert check_stock_ti2_feedback(records, bad, START, END)['reason'] == 'stock_ti2_feedback_clock_or_counter_gap'
  assert check_stock_ti2_feedback(records, list(reversed(feedback)), START, END)['reason'] == 'stock_ti2_feedback_clock_or_counter_gap'


def test_feedback_is_not_matched_to_a_future_command():
  records, feedback = _inputs()
  early = [SimpleNamespace(send_ns=row.send_ns, panda_return_ns=row.panda_return_ns, raw=-row.raw)
           for row in records if row.panda_return_ns < END + 2 * TICK]
  all_records = early + [row for row in records if row.panda_return_ns >= END + 2 * TICK]
  assert check_stock_ti2_feedback(all_records, feedback, START, END)['reason'] == 'stock_ti2_feedback_opposing_command_range'


def test_causal_interval_includes_the_whole_predecessor_panda_batch():
  records, feedback = _inputs()
  records[1].panda_return_ns = records[2].panda_return_ns = START - 8 * TICK
  records[1].raw = -1200
  feedback[0] = replace(feedback[0], offsets=(-1200,) * 4)
  result = check_stock_ti2_feedback(records, feedback, START, END)
  assert result['qualified']
  assert result['consistent_samples'] == len(feedback)
  assert result['informative_samples'] < len(feedback)
