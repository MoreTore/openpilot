"""Parked preference and manager-owned per-drive snapshot for Mazda3."""
from pathlib import Path

from opendbc.car.mazda.values import CAR, MazdaFlags
from opendbc.car.structs import CarParams
from openpilot.common.swaglog import cloudlog
from openpilot.starpilot.lateral.controller_selection import ControllerMode
from openpilot.starpilot.saved_document import commit_exact
from openpilot.starpilot.saved_source import read_saved

KEY = "Mazda3CenteredFeedforward"
PREFERENCE_KEY = "Mazda3DirectionalFeedforward"
REVISION = "split-fixed"
DRIVE_KEY = "Mazda3CenteredFeedforwardDrive"
LABEL = "Mazda3 Centered Feedforward"


def supported(cp):
  return (cp is not None and cp.brand == "mazda" and cp.carFingerprint == CAR.MAZDA_3_2019 and
          cp.flags & (MazdaFlags.GEN2 | MazdaFlags.GEN3 | MazdaFlags.TORQUE_INTERCEPTOR) == MazdaFlags.GEN2 and
          not (cp.notCar or cp.passive or cp.dashcamOnly) and
          cp.steerControlType == CarParams.SteerControlType.torque and cp.lateralTuning.which() == "torque")


def _boot_id():
  try:
    return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip().encode("ascii")
  except OSError:
    return b""


def freeze_drive_selection(params):
  """Called by manager before starting onroad services."""
  boot_id = _boot_id()
  if not boot_id:
    return
  snapshot, readable = read_saved(params, DRIVE_KEY, 64)
  if not readable or (snapshot is not None and snapshot.startswith(boot_id + b":")):
    return
  enabled = read_saved(params, PREFERENCE_KEY, 8) == (b"1", True)
  try:
    params.put(DRIVE_KEY, f"{boot_id.decode('ascii')}:{REVISION}:{int(enabled)}", block=True)
  except (OSError, RuntimeError):
    cloudlog.warning("Could not snapshot the Mazda3 feedforward preference")


def enabled_for_drive(params, cp, mode):
  if not supported(cp) or mode != ControllerMode.STARPILOT:
    return False
  boot_id = _boot_id()
  return bool(boot_id and read_saved(params, DRIVE_KEY, 64) == (boot_id + f":{REVISION}:1".encode("ascii"), True))


def _capability(cp):
  return (str(cp.carFingerprint), int(cp.flags), REVISION) if supported(cp) else None


def rows(owner, parked):
  from openpilot.starpilot.ui.feature_settings_state import FeatureRow

  capability = _capability(owner.vehicle_params())
  if capability is None:
    return []
  raw, readable = read_saved(owner.params, PREFERENCE_KEY, 8)
  valid = readable and raw in (None, b"0", b"1")
  reason = "Experimental build-up and let-down curves for the next drive." if parked else "Park to change this setting."
  if not valid:
    reason = "Could not read the saved preference."
  return [FeatureRow(KEY, LABEL, "On" if raw == b"1" else "Off" if valid else "Invalid saved value", raw,
                     ("Off", "On") if valid else (), available=valid and parked and owner.authority("parked_preferences"),
                     reason=reason, default_value="Off", vehicle_fingerprint=capability[0], capability=capability)]


def apply(owner, request):
  if (request.key != KEY or not request.confirmation or request.value not in ("Off", "On") or request.dependencies or
      request.expected not in (None, b"0", b"1") or request.related_source is not None or request.display_unit or request.direction):
    return False

  def authorized():
    return (owner.authority("parked_preferences") and request.capability is not None and
            request.capability == _capability(owner.vehicle_params()) and
            request.vehicle_fingerprint == owner.vehicle_fingerprint() == CAR.MAZDA_3_2019)

  return commit_exact(owner.params, key=PREFERENCE_KEY, max_bytes=8, expected=request.expected, raw=b"1" if request.value == "On" else b"0",
                      authorized=authorized, temp_prefix=".mazda3-centered-").verified
