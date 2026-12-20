from dataclasses import replace

import pytest

from opendbc.car.mazda.interface import CarInterface
from opendbc.car.mazda.ti2_steering import Ti2SteeringReplay
from opendbc.car.mazda.values import CAR, InterceptorControllerParams
from opendbc.car.steering_projection import float32
from openpilot.starpilot.flm.fullrate_collector import ControlEvidence
from openpilot.starpilot.flm.ti2_qualification_replay import check_ti2_native, ti2_delivery_context, ti2_nonemitted_control
from openpilot.starpilot.flm.ti2_qualification_source import ConfirmedTi2Command

MS = 1_000_000


@pytest.fixture
def original():
  cp = CarInterface.get_non_essential_params(CAR.MAZDA_3_2019)
  encoder = Ti2SteeringReplay(InterceptorControllerParams(cp), next_frame=0, previous_raw=0, history=())
  controls = []
  records = []
  requested = float32(.05)
  for frame in range(100):
    tick = (1000 + 10 * frame) * MS
    control = ControlEvidence(
      identity='1' * 64, generation=1, control_ns=tick - MS, state_ns=tick - 4 * MS,
      domain='normalized_torque', stage_revision='test', response_revision='test',
      requested=requested, features=(), baseline_prediction=0., enabled=True, manual=False,
      active=True, valid=True, override=False, fault=False, saturated=False, limited=False,
      model_wobble=False, controller_chatter=False, stage_schema_revision='torque-selected-stage-snapshot-v1',
      source_epoch='2' * 64, source_receipt_ns=tick - 8 * MS, controller_mode='torque',
      baseline_revision='3' * 64, controller_revision='4' * 64, replay_inputs=(('curvature_limited', 0.),),
    )
    previous = encoder.previous_raw
    raw = encoder.step(frame=frame, now_nanos=tick, requested=requested,
                       driver_torque=0., steering_pressed=False, steering_active=True)
    record = ConfirmedTi2Command(frame, control.control_ns, tick - 3 * MS, tick + MS, tick,
                                 requested, previous, 0., raw != round(requested * 8000), raw, tick + 2 * MS, tick + 9 * MS)
    controls.append(control)
    records.append(record)
  return cp, tuple(controls), tuple(records)


def _commands(controls, candidate=.04):
  return tuple((control.control_ns, control.requested, float32(candidate)) for control in controls)


def test_ti2_native_replays_both_branches_and_never_claims_ti2_output(original):
  cp, controls, records = original
  controls = controls[32:92]
  result = check_ti2_native(cp, controls, records, _commands(controls))
  assert result['qualified']
  assert result['original_decoded_emissions'] == result['candidate_changed_emissions'] == 60
  assert result['native_output'] == 'card_command_accepted_by_panda'
  assert result['hardware_current_permission'] is False
  assert result['physical_improvement_proven'] is False
  same = _commands(controls, candidate=controls[0].requested)
  assert not check_ti2_native(cp, controls, records, same)['qualified']
  assert check_ti2_native(cp, controls, records, same, require_change=False)['qualified']


@pytest.mark.parametrize('scenario', ('no_warm', 'warm_gap', 'original_raw_mismatch', 'missing_frame', 'invalid_return'))
def test_ti2_native_rejects_unproved_original_commands(original, scenario):
  cp, controls, records = original
  controls = controls[32:92]
  if scenario == 'no_warm':
    records = records[12:]
  elif scenario == 'warm_gap':
    records = records[:13] + records[14:]
  elif scenario == 'original_raw_mismatch':
    one = replace(records[50], raw=399, limited=True)
    after = replace(records[51], previous_raw=399)
    records = records[:50] + (one, after) + records[52:]
  elif scenario == 'missing_frame':
    records = records[:51] + records[52:]
  else:
    records = records[:51] + (replace(records[51], panda_return_ns=records[51].send_ns),) + records[52:]
  assert not check_ti2_native(cp, controls, records, _commands(controls))['qualified']


def test_ti2_native_rejects_new_clipping_and_changed_inhibited_outputs(original):
  cp, controls, records = original
  controls = controls[32:92]
  debt = check_ti2_native(cp, controls, records, _commands(controls, candidate=.20))
  assert debt['detail'] == 'candidate encoder clipping regression'
  inhibited = check_ti2_native(cp, controls, records, _commands(controls), unchanged_inhibited=(controls[45].control_ns,))
  assert inhibited['reason'] == 'candidate_changed_inhibited_native_output'


def test_ti2_delivery_context_checks_exact_health_and_time(original):
  _, controls, records = original
  assert ti2_delivery_context(controls[0], (records[0],)) == 'clipped_context'
  hinted = replace(controls[30], limited=True)
  assert ti2_delivery_context(hinted, (records[30],)) == 'unclipped'
  assert ti2_delivery_context(hinted, ()) is None
  assert ti2_delivery_context(replace(hinted, requested=-.05), (records[30],)) is None
  assert ti2_delivery_context(replace(hinted, native_required=True), (records[30],)) is None
  assert ti2_delivery_context(replace(hinted, source_receipt_ns=1), (records[30],)) is None
  assert ti2_delivery_context(replace(hinted, override=True), (records[30],)) is None
  assert ti2_delivery_context(replace(hinted, replay_inputs=(('curvature_limited', 1.),)), (records[30],)) is None


def test_nonemitted_control_needs_real_adjacent_context_even_at_score_boundary(original):
  cp, controls, records = original
  skipped = replace(controls[91], control_ns=controls[91].control_ns + 5 * MS)
  originals = {row.control_ns: row for row in controls}
  assert ti2_nonemitted_control(skipped, records, originals)
  assert not ti2_nonemitted_control(skipped, records[:92] + records[93:], originals)
  assert not ti2_nonemitted_control(skipped, records, {**originals, controls[92].control_ns: replace(controls[92], source_epoch='5' * 64)})
  selected = controls[32:92] + (skipped,)
  assert not check_ti2_native(cp, selected, records, _commands(selected))['qualified']
  assert check_ti2_native(cp, selected, records, _commands(selected), context_controls=(controls[92],))['qualified']
