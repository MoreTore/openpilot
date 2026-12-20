"""Read-only provenance for the command Card published to a Mazda TI2."""

from bisect import bisect_left
from dataclasses import dataclass
from math import isfinite

from opendbc.car.mazda.interceptor_can import decode_ti2_command
from opendbc.car.steering_projection import inspect_projection

MAX_SOURCE_AGE_NS = 30_000_000
EPS_LKAS = 0x249
TI2_BUS = 1
PANDA_RETURNED = 0x81
PANDA_REJECTED = 0xc1


def _valid_times(control_ns, state_ns, send_ns):
  return all(0 < stamp <= send_ns and send_ns - stamp <= MAX_SOURCE_AGE_NS for stamp in (control_ns, state_ns))


def command_publication(ci, cc, output, projection, control_ns, state_ns, send_ns, encoder_ns=0):
  exact = inspect_projection(ci, cc, output, projection)
  if (
    exact is None
    or not projection.steer_requested
    or projection.frame + 1 != ci.CC.frame
    or projection.final_raw != output.torqueOutputCan
    or not _valid_times(control_ns, state_ns, send_ns)
  ):
    return None
  if encoder_ns < 0:
    return None
  return {
    'version': 2 if encoder_ns else 1,
    'frame': projection.frame,
    'controlMonoTime': control_ns,
    'consumedStateMonoTime': state_ns,
    'sendMonoTime': send_ns,
    'requested': projection.requested_torque,
    'packet': projection.can_data,
    'limited': not exact,
    'encoderMonoTime': encoder_ns,
    'previousRaw': int(projection.previous_torque),
    'driverTorque': projection.measured_torque,
  }


def read_command_publication(event):
  """Return the command source only after validating the recorded wire row."""
  if not event.valid:
    return None
  row = event.starpilotCarState.ti2SteeringCommand
  if row.version not in (1, 2) or len(row.packet) != 8 or not isfinite(row.requested) or abs(row.requested) > 1:
    return None
  if not _valid_times(row.controlMonoTime, row.consumedStateMonoTime, row.sendMonoTime):
    return None
  if not 0 <= int(event.logMonoTime) - row.sendMonoTime <= MAX_SOURCE_AGE_NS:
    return None
  if decode_ti2_command((EPS_LKAS, bytes(row.packet), TI2_BUS)) is None:
    return None
  if row.version == 2 and (
    row.encoderMonoTime <= 0
    or abs(row.previousRaw) > 8000
    or not isfinite(row.driverTorque)
    or not -32768 <= row.driverTorque <= 32767
  ):
    return None
  return row


@dataclass(frozen=True)
class PandaAcceptedCommand:
  """Native command custody only. Panda FDCAN can report before bus completion."""
  raw: int
  packet: bytes
  send_ns: int
  panda_return_ns: int


def verify_panda_command(source, *, send_ns, send_packet, returned, observed_through_ns):
  """Verify original source bytes and one Panda return over a closed time span.

  returned is the time-ordered list of (event time, Panda bus) for this packet's
  exact bytes. A rejection or duplicate inside the span makes it ambiguous.
  """
  address, data, bus = send_packet
  raw = decode_ti2_command((address, data, bus))
  deadline = send_ns + MAX_SOURCE_AGE_NS
  if raw is None or source.sendMonoTime != send_ns or bytes(source.packet) != data or observed_through_ns < deadline:
    return None
  lo = bisect_left(returned, (send_ns, 0))
  hi = bisect_left(returned, (deadline + 1, 0))
  if hi != lo + 1 or returned[lo][0] <= send_ns or returned[lo][1] != PANDA_RETURNED:
    return None
  return PandaAcceptedCommand(raw, data, send_ns, returned[lo][0])
