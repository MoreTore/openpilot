"""Parked-only Mazda interceptor and cruise preferences."""

from dataclasses import replace

from opendbc.car.mazda.values import MazdaFlags
from openpilot.starpilot.car.mazda.ti1 import cx5_ti1_supported
from openpilot.starpilot.saved_document import commit_exact


LABELS = {
  "TorqueInterceptorEnabled": ("Torque Interceptor", "Enable for a fitted original Torque Interceptor."),
  "MazdaTi1NNFF": ("Neural Network Feedforward", "Use the 6.7.9 steering controller and Mazda neural feedforward model after the next startup."),
  "MazdaTi1NNFFLite": ("NNFF Lite", "Use the 6.7.9 torque-space controller after the next startup when Neural Network Feedforward is off."),
  "RadarInterceptorEnabled": ("Radar Interceptor", "Enable for a fitted Radar Interceptor."),
  "NoMRCC": ("No Factory Radar Cruise", "Enable when Mazda Radar Cruise Control is absent."),
  "NoFSC": ("No Forward Camera", "Enable when the factory forward sensing camera is absent."),
  "ManualTransmission": ("Manual Transmission", "Use the manual transmission signal definitions."),
  "BlendedACC": ("Blended ACC", "Use stock acceleration in Chill and StarPilot acceleration in Experimental."),
}
GEN1_SETTINGS = frozenset(("TorqueInterceptorEnabled", "RadarInterceptorEnabled", "NoMRCC", "NoFSC"))


def capability(cp, key):
  if cp is None or cp.brand != "mazda" or cp.notCar:
    return None
  if key in ("MazdaTi1NNFF", "MazdaTi1NNFFLite") and not cx5_ti1_supported(cp):
    return None
  flags = MazdaFlags(cp.flags)
  if key in GEN1_SETTINGS and not flags & MazdaFlags.GEN1:
    return None
  if key == "BlendedACC" and not cp.openpilotLongitudinalControl:
    return None
  return str(cp.carFingerprint), int(flags), int(cp.safetyConfigs[0].safetyParam)


def available(cp):
  return any(capability(cp, key) is not None for key in LABELS)


def rows(owner, parked):
  cp = owner.vehicle_params()
  editable = parked and owner.authority("vehicle") and owner.authority("parked_preferences")
  return [replace(owner._bool_row(key, label, editable, description), capability=cap)
          for key, (label, description) in LABELS.items() if (cap := capability(cp, key)) is not None]


def apply(owner, request):
  if not request.confirmation or request.value not in ("Off", "On") or request.dependencies:
    return False

  def authorized():
    return (owner.authority("vehicle") and owner.authority("parked_preferences") and
            request.expected in (None, b"0", b"1") and request.vehicle_fingerprint == owner.vehicle_fingerprint() and
            request.capability is not None and request.capability == capability(owner.vehicle_params(), request.key))

  return commit_exact(owner.params, key=request.key, max_bytes=8, expected=request.expected,
                      raw=b"1" if request.value == "On" else b"0", authorized=authorized,
                      temp_prefix=".mazda-interceptor-").verified
