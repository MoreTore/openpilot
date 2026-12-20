"""Exercise the parked path with the registered Mazda lateral and CAN controllers."""

from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

from opendbc.car import structs
from opendbc.car.mazda.values import CAR
from openpilot.starpilot.flm.controller_replay import (
  SelectedControllerFactory, _run, capture_snapshot, final_command, frame_input,
)
from openpilot.starpilot.flm.fullrate_collector import ControlEvidence
from openpilot.starpilot.flm.offroad_controller_checks import check_candidate
from openpilot.starpilot.flm.offroad_surface import ROUTE_NAMES
from openpilot.starpilot.flm.tests.test_mazda_ti2_projection import make_ti2
from openpilot.starpilot.flm.ti2_qualification_replay import check_ti2_native
from openpilot.starpilot.flm.ti2_qualification_source import ConfirmedTi2Command
from openpilot.starpilot.flm.torque_adapter import Objective
from openpilot.starpilot.flm.torque_observation import TorqueObservation


def _fixture():
  ci = make_ti2(CAR.MAZDA_3_2019)
  cp = ci.CP
  actual, vm = SelectedControllerFactory(cp, 'starpilot').create()
  observation = TorqueObservation()
  actual.automatic_flm_observation = observation
  cs = structs.CarState.new_message(vEgo=25.0, steeringAngleDeg=0.0, gearShifter='drive')
  params = SimpleNamespace(angleOffsetDeg=0.0, roll=0.0)
  objective = Objective('feedforward', 'high', 'steady')
  captured, records = [], []
  for tick in range(160):
    stamp = 1_000_000_000 + tick * 10_000_000
    before = capture_snapshot(actual, vm)
    inputs = frame_input(cs, vm, params, active=True, safety_limited=False, desired_curvature=0.00018,
                         curvature_limited=False, lat_delay=0.1) + (('control_frame', float(tick + 1)),)
    observation.begin_frame()
    output, log = _run(actual, vm, inputs, objective, (0.0, 0.0))
    schema, stage, coordinates = observation.finish_frame(actual, log, selected_command=output)
    requested = final_command(output)
    captured.append(ControlEvidence(
      identity='a' * 64, generation=1, control_ns=stamp, state_ns=stamp - 2_000_000, domain='normalized_torque',
      stage_revision='declared-selected-controller', response_revision='declared-no-plant',
      requested=requested, features=(0., 0.), baseline_prediction=requested, enabled=True, manual=False,
      active=True, valid=True, override=False, fault=False, saturated=bool(log.saturated), limited=False,
      model_wobble=False, controller_chatter=False, stage_schema_revision=schema,
      stage_values=stage + (('actual_delta_ff', 0.0), ('actual_delta_threshold', 0.0)), applied_coordinates=coordinates,
      source_epoch='b' * 64, source_receipt_ns=stamp, controller_mode='starpilot',
      baseline_revision='c' * 64, controller_revision='declared-component-controller',
      replay_inputs=inputs, replay_snapshot=before.values, snapshot_sequence=tick + 1,
    ))
    cc = structs.CarControl.new_message(latActive=True)
    cc.actuators.torque = requested
    previous_raw = ci.CC.apply_torque_last
    encoder_ns = stamp + 1_000_000
    result, _ = ci.apply(cc.as_reader(), encoder_ns)
    raw = int(result.torqueOutputCan)
    records.append(ConfirmedTi2Command(
      frame=tick, control_ns=stamp, state_ns=stamp - 1_000_000, send_ns=encoder_ns + 100_000,
      encoder_ns=encoder_ns, requested=requested, previous_raw=previous_raw, driver_torque=0.,
      limited=raw != round(requested * 8000), raw=raw, panda_return_ns=stamp + 3_000_000, observed_ns=stamp + 7_000_000,
    ))

  # Checkpoint pre-roll is still original. Only the scored tail may supply a change.
  controls = tuple(captured)
  data = tuple(records)
  start, end = controls[60].control_ns, controls[-1].control_ns
  values = dict.fromkeys(ROUTE_NAMES, 0.)
  values.update(ff_gain_left=.025, ff_gain_right=.025)
  return cp, controls, data, values, start, end


def test_stock_ti2_can_qualify_a_bound_candidate_after_exact_replay():
  cp, controls, data, values, start, end = _fixture()
  result = check_candidate(cp, controls, values, score_start_ns=start, score_end_ns=end, ti2_commands=data)
  assert result['qualified'], result
  assert result['changed_frames'] > 0
  checked = check_ti2_native(cp, controls[60:], data, result['commands'], context_controls=controls)
  assert checked['qualified'], checked
  assert checked['candidate_changed_emissions'] > 0
  # Even an original accepted command is context-only if the exact source tie breaks.
  altered = data[:61] + (replace(data[61], requested=0.),) + data[62:]
  broken = check_candidate(cp, controls, values, score_start_ns=start, score_end_ns=end, ti2_commands=altered)
  assert not broken['qualified']
  assert broken['reason'] == 'original_ti2_command_source_not_eligible'


def test_parked_ti2_window_requires_stock_feedback_before_candidate_qualification(monkeypatch):
  from opendbc.car.mazda.ti2_legacy_feedback import LegacyFeedback
  from openpilot.starpilot.flm import learning_wire, offroad_checks, ti2_qualification_source as source

  cp, controls, data, values, start, end = _fixture()
  by_stamp = {row.control_ns: row for row in controls}
  events = tuple(SimpleNamespace(
    valid=True, which=lambda: 'starpilotLateralState', logMonoTime=row.control_ns,
    starpilotLateralState=SimpleNamespace(learningEvidence=SimpleNamespace(version=1, controlMonoTime=row.control_ns)),
  ) for row in controls)
  # This is a simulated well-behaved stock response for this fixture only.
  # Its four reported channels are built separately from the Card evidence rows.
  feedback = tuple(LegacyFeedback(row.send_ns + 8_000_000, row.frame % 256,
                                   tuple(data[max(0, i - 2)].raw + error for error in (1, -2, 3, -1)))
                   for i, row in enumerate(data))
  raw = b'fixture for parked stock TI2 dispatch'
  route = SimpleNamespace(receipt=SimpleNamespace(route_id='fixture', segments=(('seg', sha256(raw).hexdigest(), len(raw)),)),
                          source_inventory={'segments': [{'files': {}}]}, cp=cp)
  windows = [{'identity': 'selected', 'segment': 0, 'start_ns': start, 'end_ns': end}]

  @contextmanager
  def original_file(*args, **kwargs):
    yield raw, 'zst', lambda: True, None

  def decode(*args, retain, **kwargs):
    assert {'can', 'sendcan', 'pandaStates'} <= retain
    return events

  monkeypatch.setattr(offroad_checks, '_closed_source', original_file)
  monkeypatch.setattr(offroad_checks, 'decode_full_rlog_segment', decode)
  monkeypatch.setattr(learning_wire, 'read_control', lambda event: by_stamp[event.logMonoTime])

  monkeypatch.setattr(source, 'read_ti2_segment', lambda *_: source.Ti2Segment(data, feedback))
  result, = offroad_checks._read_original_results(route, windows, ('selected',), values, '.', permitted=lambda: True, source_batch=True)
  assert result['stock_ti2_feedback']['qualified'], result
  assert result['registered_encoder']['candidate_changed_emissions'] > 0
  assert result['registered_encoder']['hardware_current_permission'] is False
  assert result['qualified']

  monkeypatch.setattr(source, 'read_ti2_segment', lambda *_: source.Ti2Segment(data, ()))
  refused, = offroad_checks._read_original_results(route, windows, ('selected',), values, '.', permitted=lambda: True, source_batch=True)
  assert not refused['qualified']
  assert refused['reason'] == 'stock_ti2_feedback_insufficient_coverage'
  assert offroad_checks._original_input_refusal([refused])
