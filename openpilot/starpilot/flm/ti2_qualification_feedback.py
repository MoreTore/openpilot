"""Independent consistency gate for the Hall offsets shipped TI2 firmware reports."""

from bisect import bisect_left, bisect_right

from opendbc.car.mazda.ti2_legacy_feedback import LegacyFeedback


# The 100 Hz debug stream can omit reports when CAN batches split the triplet.
# Cover the whole scored span at >=50 Hz, with no blind interval over 100 ms.
_MIN_COVERAGE_HZ = 50
_MAX_FEEDBACK_GAP_NS = 100_000_000
_COMMAND_LOOKBACK_NS = 80_000_000
_MAX_COMMAND_GAP_NS = 30_000_000
_MAX_ROWS = 24_000

_MAX_RAW = 8000
_MIN_EXCITATION = 384
_WRONG_DIRECTION = 256
_MAX_HALL_SPREAD = 600


def _valid_feedback(row):
  return (
    type(row) is LegacyFeedback
    and type(row.observed_ns) is int
    and row.observed_ns > 0
    and type(row.counter) is int
    and 0 <= row.counter < 256
    and type(row.offsets) is tuple
    and len(row.offsets) == 4
    and all(type(raw) is int and abs(raw) <= _MAX_RAW for raw in row.offsets)
  )


def _covered(stamps, start_ns, end_ns):
  return (
    len(stamps) * 1_000_000_000 >= (end_ns - start_ns) * _MIN_COVERAGE_HZ
    and max(b - a for a, b in zip([start_ns, *stamps], [*stamps, end_ns], strict=True)) <= _MAX_FEEDBACK_GAP_NS
  )


def check_stock_ti2_feedback(records, feedback, start_ns, end_ns, *, fault_ns=()):
  """Compare measured Hall offsets with a causal range of native command values.

  The original CAN receive clock orders these observations. A Panda return
  shows command acceptance alone. The lag interval bounds a consistency test
  across this window, with no inference of which raw packet a Hall report used.
  """
  result = {
    'qualified': False,
    'reason': 'stock_ti2_feedback_invalid_source',
    'feedback_samples': 0,
    'compared_samples': 0,
    'consistent_samples': 0,
    'informative_samples': 0,
  }
  if (
    type(start_ns) is not int or type(end_ns) is not int or not 0 < start_ns < end_ns
    or not 500_000_000 <= end_ns - start_ns <= 120_000_000_000
    or not all(type(rows) in (list, tuple) and len(rows) <= _MAX_ROWS for rows in (records, feedback, fault_ns))
    or any(type(stamp) is not int or stamp <= 0 for stamp in fault_ns)
    or not all(_valid_feedback(row) for row in feedback)
  ):
    return result

  if any(start_ns - _COMMAND_LOOKBACK_NS <= stamp <= end_ns for stamp in fault_ns):
    return {**result, 'reason': 'stock_ti2_feedback_reported_fault'}

  observed = [row for row in feedback if start_ns <= row.observed_ns <= end_ns]
  stamps = [row.observed_ns for row in observed]
  result['feedback_samples'] = len(observed)
  if any(b <= a for a, b in zip(stamps, stamps[1:], strict=False)) or any(
    not 1 <= (b.counter - a.counter) % 256 <= 16 for a, b in zip(observed, observed[1:], strict=False)
  ):
    return {**result, 'reason': 'stock_ti2_feedback_clock_or_counter_gap'}
  if not _covered(stamps, start_ns, end_ns):
    return {**result, 'reason': 'stock_ti2_feedback_insufficient_coverage'}

  clock, raw = [], []
  previous_send_ns = 0
  for row in records:
    try:
      send_ns, accepted_ns, command = row.send_ns, row.panda_return_ns, row.raw
    except AttributeError:
      return result
    if (
      type(send_ns) is not int or type(accepted_ns) is not int or type(command) is not int
      or not 0 <= previous_send_ns < send_ns
      or not 0 < send_ns < accepted_ns <= send_ns + _MAX_COMMAND_GAP_NS
      or clock and accepted_ns < clock[-1]
      or abs(command) > _MAX_RAW
    ):
      return result
    clock.append(accepted_ns)
    raw.append(command)
    previous_send_ns = send_ns

  agreeing_stamps = []
  wrong_direction = False
  for sample in observed:
    stamp = sample.observed_ns
    first = bisect_right(clock, stamp - _COMMAND_LOOKBACK_NS) - 1
    if first >= 0:
      # A return batch can contain both sides of a command change.
      first = bisect_left(clock, clock[first], hi=first)
    end = bisect_right(clock, stamp)
    if (
      first < 0 or end <= first + 1
      or stamp - clock[end - 1] > _MAX_COMMAND_GAP_NS
      or any(clock[j + 1] - clock[j] > _MAX_COMMAND_GAP_NS for j in range(first, end - 1))
    ):
      continue
    result['compared_samples'] += 1
    preceding = raw[first:end]
    low, high = min(preceding), max(preceding)
    measured_low, measured_high = min(sample.offsets), max(sample.offsets)
    tolerance = 96 + max(abs(low), abs(high)) // 16
    agrees = (
      low - tolerance <= measured_low and measured_high <= high + tolerance
      and measured_high - measured_low <= _MAX_HALL_SPREAD
    )
    if agrees:
      agreeing_stamps.append(stamp)
    if low >= _MIN_EXCITATION or high <= -_MIN_EXCITATION:
      result['informative_samples'] += agrees
      wrong_direction |= (
        low >= _MIN_EXCITATION and measured_low < -_WRONG_DIRECTION
        or high <= -_MIN_EXCITATION and measured_high > _WRONG_DIRECTION
      )

  compared = result['compared_samples']
  result['consistent_samples'] = len(agreeing_stamps)
  if wrong_direction:
    return {**result, 'reason': 'stock_ti2_feedback_opposing_command_range'}
  if compared * 10 < len(observed) * 9:
    return {**result, 'reason': 'stock_ti2_feedback_missing_causal_context'}
  if len(agreeing_stamps) * 20 < compared * 19 or not _covered(agreeing_stamps, start_ns, end_ns):
    return {**result, 'reason': 'stock_ti2_feedback_inconsistent_response'}
  if result['informative_samples'] < max(25, (len(observed) + 3) // 4):
    return {**result, 'reason': 'stock_ti2_feedback_insufficient_excitation'}
  return {**result, 'qualified': True, 'reason': 'stock_ti2_feedback_consistent'}
