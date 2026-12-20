"""Offline TI2 Card-side replay on immutable Panda-accepted commands.

The returned CAN frame confirms Panda custody. This module neither measures
TI2 SENT output nor grants on-road authority.
"""

from bisect import bisect_left, bisect_right
from dataclasses import replace
from math import isfinite

from opendbc.car.mazda.ti2_steering import TI2_RT_WINDOW_NS, Ti2SteeringReplay
from opendbc.car.mazda.values import InterceptorControllerParams, MazdaFlags
from openpilot.starpilot.flm.clipping_quality import RECORDED_DEBT, debt_is_admitted
from openpilot.starpilot.flm.route_recording import schema_base
from openpilot.starpilot.flm.ti2_qualification_source import ConfirmedTi2Command
from openpilot.starpilot.flm.torque_eligibility import asynchronous_hint

MAX_SOURCE_AGE_NS = 30_000_000
MIN_WARM_NS = 300_000_000
MAX_NATIVE_GAP_NS = 50_000_000
MAX_ROWS = 12000
STEER_MAX = 8000
_SCHEMAS = ('torque-selected-stage-snapshot-v1', 'pid-selected-stage-snapshot-v2')
_CONTEXT = ('identity', 'baseline_revision', 'controller_revision', 'controller_mode', 'source_epoch', 'native_identity')


def _source_lease(control, send_ns):
  if not 0 < control.source_receipt_ns <= control.control_ns <= send_ns <= control.source_receipt_ns + 500_000_000:
    return False
  if not control.native_required:
    return True
  return (control.native_allowed and len(control.native_identity) == 64
          and 0 < control.native_observed_ns <= control.control_ns <= send_ns <= control.native_expires_ns
          and control.native_expires_ns <= control.native_observed_ns + 200_000_000)


def _control_ready(control):
  return bool(control.domain == 'normalized_torque' and control.enabled and control.valid and control.active
              and not (control.manual or control.override or control.fault or control.saturated)
              and 0 < control.state_ns <= control.control_ns <= control.state_ns + MAX_SOURCE_AGE_NS)


def _record_ready(record):
  return (
    type(record) is ConfirmedTi2Command
    and type(record.frame) is int and record.frame >= 0
    and all(type(ns) is int and ns > 0 for ns in (record.control_ns, record.state_ns, record.send_ns,
                                                 record.encoder_ns, record.panda_return_ns, record.observed_ns))
    and max(record.control_ns, record.state_ns) <= record.encoder_ns <= record.send_ns
    and record.send_ns - min(record.control_ns, record.state_ns) <= MAX_SOURCE_AGE_NS
    and record.send_ns < record.panda_return_ns <= record.send_ns + MAX_SOURCE_AGE_NS
    and record.send_ns <= record.observed_ns <= record.send_ns + MAX_SOURCE_AGE_NS
    and type(record.requested) is float and isfinite(record.requested) and abs(record.requested) <= 1
    and type(record.driver_torque) in (float, int) and -32768 <= record.driver_torque <= 32767
    and type(record.raw) is int and abs(record.raw) <= STEER_MAX
    and type(record.previous_raw) is int and abs(record.previous_raw) <= STEER_MAX
    and type(record.limited) is bool and record.limited == (record.raw != round(record.requested * STEER_MAX))
  )


def _pair_ready(control, record):
  return (
    _record_ready(record)
    and record.control_ns == control.control_ns
    and record.requested == control.requested
    and control.state_ns <= record.state_ns
    and _source_lease(control, record.send_ns)
  )


def ti2_delivery_context(control, records_for_control):
  """Resolve an original clipping hint with exact Card and Panda provenance."""
  try:
    schema = schema_base(control.stage_schema_revision) or control.stage_schema_revision
    if schema not in _SCHEMAS or not records_for_control or not _control_ready(control):
      return None
    if any(not _pair_ready(control, row) for row in records_for_control):
      return None
    if any(row.limited for row in records_for_control):
      return 'clipped_context'
    if control.limited and not asynchronous_hint(replace(control, stage_schema_revision=schema)):
      return None
    return 'unclipped'
  except (AttributeError, TypeError, ValueError, OverflowError):
    return None


def _consecutive(before, after):
  return (
    after.frame == before.frame + 1
    and after.control_ns >= before.control_ns
    and 0 < after.encoder_ns - before.encoder_ns <= MAX_NATIVE_GAP_NS
    and after.send_ns > before.send_ns
    and after.observed_ns > before.observed_ns
    and after.panda_return_ns >= before.panda_return_ns
    and after.previous_raw == before.raw
  )


def _context(control):
  return tuple(getattr(control, field) for field in _CONTEXT)


def ti2_nonemitted_control(control, records, originals):
  """Require an exact consecutive Card bracket for a skipped Controls publication."""
  try:
    if not _control_ready(control):
      return False
    at = bisect_left(records, control.control_ns, key=lambda row: row.control_ns)
    if at == 0 or at == len(records):
      return False
    before, after = records[at - 1:at + 1]
    if (
      not before.control_ns < control.control_ns < after.control_ns
      or not control.control_ns - MAX_SOURCE_AGE_NS <= before.send_ns <= control.control_ns
      or not control.control_ns < after.send_ns <= control.control_ns + MAX_SOURCE_AGE_NS
      or not _consecutive(before, after)
      or not _source_lease(control, after.send_ns)
    ):
      return False
    context = _context(control)
    for row in (before, after):
      source = originals.get(row.control_ns)
      if source is None or _context(source) != context or ti2_delivery_context(source, (row,)) is None:
        return False
    return True
  except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
    return False


def _qualified_platform(cp):
  flags = MazdaFlags(cp.flags)
  gen = flags & (MazdaFlags.GEN1 | MazdaFlags.GEN2 | MazdaFlags.GEN3)
  return (cp.brand == 'mazda' and str(cp.steerControlType) == 'torque'
          and gen in (MazdaFlags.GEN2, MazdaFlags.GEN3) and not flags & MazdaFlags.TORQUE_INTERCEPTOR)


def _score_span(records, start, end):
  if any(type(row) is not ConfirmedTi2Command for row in records) or any(
    left.control_ns > right.control_ns for left, right in zip(records, records[1:], strict=False)
  ):
    raise ValueError('original TI2 command source order')
  at = bisect_left(records, start, key=lambda row: row.control_ns)
  end_at = bisect_right(records, end, key=lambda row: row.control_ns)
  return at, end_at


def _warm_precursor(records, at, end_at):
  if at == 0:
    raise ValueError('original TI2 warm precursor missing')
  cutoff = min(records[at].encoder_ns - MIN_WARM_NS, records[at - 1].encoder_ns - TI2_RT_WINDOW_NS - 1)
  first = at - 1
  while first > 0 and records[first].encoder_ns > cutoff:
    first -= 1
  if records[first].encoder_ns > cutoff:
    raise ValueError('original TI2 warm precursor too short')
  chain = records[first:end_at]
  if any(not _record_ready(row) for row in chain) or any(
    not _consecutive(a, b) for a, b in zip(chain, chain[1:], strict=False)
  ):
    raise ValueError('original TI2 Card continuity missing')
  return tuple((row.encoder_ns, row.raw) for row in records[first:at])


def _advance(replay, row, requested):
  # Card publishes a source row only while lateral is actively emitting and
  # its own consumed state reports no manual override.
  return replay.step(frame=row.frame, now_nanos=row.encoder_ns, requested=requested,
                     driver_torque=row.driver_torque, steering_pressed=False, steering_active=True)


def _candidate_checks(cp, records, commands, unchanged, seed):
  params = InterceptorControllerParams(cp)
  origin = records[0]
  old = Ti2SteeringReplay(params, next_frame=origin.frame, previous_raw=origin.previous_raw, history=seed)
  new = Ti2SteeringReplay(params, next_frame=origin.frame, previous_raw=origin.previous_raw, history=seed)
  replayed = changed = 0
  for row in records:
    reference, candidate = commands[row.control_ns]
    if reference != row.requested or old.previous_raw != row.previous_raw:
      raise ValueError('original TI2 request or limiter state mismatch')
    before = _advance(old, row, reference)
    if before != row.raw:
      raise ValueError('original TI2 native encoder reconstruction mismatch')
    after = _advance(new, row, candidate)
    if row.control_ns in unchanged and (candidate != reference or before != after):
      return {'qualified': False, 'reason': 'candidate_changed_inhibited_native_output'}
    if not debt_is_admitted(round(reference * STEER_MAX) - before, round(reference * STEER_MAX) - before,
                            round(candidate * STEER_MAX) - after, RECORDED_DEBT):
      raise ValueError('candidate encoder clipping regression')
    replayed += 1
    changed += before != after
  return {'original_decoded_emissions': replayed, 'candidate_changed_emissions': changed}


def check_ti2_native(cp, controls, records, commands, *, require_change=True, unchanged_inhibited=(), context_controls=()):
  """Replay every accepted original command and its candidate on the same immutable inputs."""
  if (
    not _qualified_platform(cp)
    or type(controls) is not tuple or not 50 <= len(controls) <= MAX_ROWS
    or type(records) is not tuple or len(records) > MAX_ROWS
    or type(context_controls) is not tuple or len(context_controls) > MAX_ROWS
    or type(commands) is not tuple or len(commands) != len(controls)
    or tuple(row[0] for row in commands) != tuple(c.control_ns for c in controls)
    or any(left.control_ns >= right.control_ns for left, right in zip(controls, controls[1:], strict=False))
  ):
    raise ValueError('complete bounded TI2 controller and native history required')
  first = controls[0]
  context = _context(first)
  if any(_context(control) != context or not _control_ready(control) for control in controls):
    return {'qualified': False, 'reason': 'original_native_source_not_eligible'}
  start, end = first.control_ns, controls[-1].control_ns
  originals = {}
  for control in (*context_controls, *controls):
    if control.control_ns in originals and control != originals[control.control_ns]:
      return {'qualified': False, 'reason': 'conflicting_original_native_delivery'}
    originals[control.control_ns] = control
  by_command = {stamp: (reference, candidate) for stamp, reference, candidate in commands}
  unchanged = set(unchanged_inhibited)
  try:
    at, end_at = _score_span(records, start, end)
    active = records[at:end_at]
    if len(active) < 25:
      return {'qualified': False, 'reason': 'insufficient_original_native_delivery'}
    seed = _warm_precursor(records, at, end_at)
    consumed = set()
    for row in active:
      if row.control_ns not in by_command or ti2_delivery_context(originals[row.control_ns], (row,)) is None:
        return {'qualified': False, 'reason': 'original_native_source_not_eligible'}
      consumed.add(row.control_ns)
    for control in controls:
      if control.control_ns not in consumed and not ti2_nonemitted_control(control, records, originals):
        return {'qualified': False, 'reason': 'original_native_source_not_eligible'}
    counts = _candidate_checks(cp, active, by_command, unchanged, seed)
  except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as error:
    return {'qualified': False, 'reason': 'original_encoder_or_candidate_quality_refused', 'detail': str(error)[:160]}
  if counts.get('qualified') is False:
    return counts
  return {
    'qualified': bool(counts['candidate_changed_emissions'] or not require_change),
    'reason': 'registered_encoder_trial_only' if require_change else 'original_registered_encoder_observed',
    **counts,
    'limiter_policy': RECORDED_DEBT,
    'native_output': 'card_command_accepted_by_panda',
    'physical_improvement_proven': False,
    'hardware_current_permission': False,
    'full_closed_loop_counterfactual_proven': False,
  }
