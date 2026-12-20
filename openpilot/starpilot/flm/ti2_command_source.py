"""Read-only provenance for the command Card published to a Mazda TI2."""

from math import isfinite

from opendbc.car.mazda.interceptor_can import decode_ti2_command
from opendbc.car.steering_projection import inspect_projection

MAX_SOURCE_AGE_NS = 30_000_000


def _valid_times(control_ns, state_ns, send_ns):
  return all(0 < stamp <= send_ns and send_ns - stamp <= MAX_SOURCE_AGE_NS for stamp in (control_ns, state_ns))


def command_publication(ci, cc, output, projection, control_ns, state_ns, send_ns):
  exact = inspect_projection(ci, cc, output, projection)
  if (
    exact is None
    or not projection.steer_requested
    or projection.frame + 1 != ci.CC.frame
    or projection.final_raw != output.torqueOutputCan
    or not _valid_times(control_ns, state_ns, send_ns)
  ):
    return None
  return {
    'version': 1,
    'frame': projection.frame,
    'controlMonoTime': control_ns,
    'consumedStateMonoTime': state_ns,
    'sendMonoTime': send_ns,
    'requested': projection.requested_torque,
    'packet': projection.can_data,
    'limited': not exact,
  }


def read_command_publication(event):
  """Return the command source only after validating the recorded wire row."""
  if not event.valid:
    return None
  row = event.starpilotCarState.ti2SteeringCommand
  if row.version != 1 or len(row.packet) != 8 or not isfinite(row.requested) or abs(row.requested) > 1:
    return None
  if not _valid_times(row.controlMonoTime, row.consumedStateMonoTime, row.sendMonoTime):
    return None
  if not 0 <= int(event.logMonoTime) - row.sendMonoTime <= MAX_SOURCE_AGE_NS:
    return None
  if decode_ti2_command((0x249, bytes(row.packet), 1)) is None:
    return None
  return row
