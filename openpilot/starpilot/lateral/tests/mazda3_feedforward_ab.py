"""Host-only Mazda3 A/B regression test. No control-loop, messaging or CAN connections.

Replays precomputed features, measured PID errors, friction and limit flags.
The two PID instances evolve independently, with identical recorded inputs.
No alternative yaw, actual road response or new safety flags are inferred.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from opendbc.car import gen_empty_fingerprint
from opendbc.car.mazda.interface import CarInterface
from opendbc.car.mazda.values import CAR
from openpilot.selfdrive.controls.lib.latcontrol_torque import LatControlTorque
from openpilot.starpilot.car.mazda.centered_feedforward import adjust_feedforward, bounded_correction
from openpilot.starpilot.lateral.controller_selection import ControllerMode
from openpilot.starpilot.lateral.torque_shaping import UNWIND_D_DES_THRESHOLD, UNWIND_LAT_ACCEL_NEAR_ZERO

# Frozen offline study 79f21703841f1f016f3f255b47090371f95d3686f79f51650cb27634e84a937e.
# Ordered feature columns: planned acceleration, fast/slow roll, fast/delta
# steering offset, offset x speed, roll magnitude term and its speed interaction.
BETA = (0.2814988998652855, -0.24532706378404032, 0.34512086438551504, 0.14369171127610503,
        -0.04136142711831925, 0.20499599515894568, 0.20214765494379403, 0.26305385840101303)
DT = 0.01


def validate(data):
  t = data["t"]
  if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any((np.diff(t) <= 0.) | (np.diff(t) > .035)):
    raise ValueError("Replay requires one contiguous recording")
  for key in ("ff", "speed", "error", "limited", "target", "request", "integral", "weight", "expected"):
    if data[key].shape != t.shape or not np.isfinite(data[key]).all():
      raise ValueError(f"Invalid column {key}")
  if data["inputs"].shape != (len(t), len(BETA)) or not np.isfinite(data["inputs"]).all():
    raise ValueError("Invalid feature matrix")
  if np.any((data["weight"] < 0.) | (data["weight"] > 1.)) or data["limited"].dtype.kind != "b":
    raise ValueError("Invalid study weight or safety flag")
  if np.any(data["speed"] < 10.0):
    raise ValueError("Outside the study speed range")
  if data["marker"].shape != () or data["marker"].dtype.kind not in "iu" or not 1 <= int(data["marker"]) < len(t):
    raise ValueError("Invalid event marker")
  delta = data["weight"] * np.array([bounded_correction(row) for row in data["inputs"]])
  if not np.allclose(delta, data["expected"], atol=1e-10, rtol=0):
    raise ValueError("Mismatch with the frozen offline calculation")
  return delta


def _replay(data, delta):
  cp = CarInterface.get_params(CAR.MAZDA_3_2019, gen_empty_fingerprint(), [], False, False, False).as_reader()
  ctrl = LatControlTorque(cp, CarInterface(cp), DT, controller_mode=ControllerMode.STARPILOT)
  # Initial integral is the value after the first recorded tick. Never
  # overwrite it during the replay. Windows exclude disengagement and overrides.
  ctrl.pid.i = float(data["integral"][0])
  result = np.empty((len(delta)-1, 2))
  for j in range(1, len(delta)):
    ref = data["target"][j]
    unwind = (ref - data["target"][j-1]) / DT < UNWIND_D_DES_THRESHOLD and abs(ref) < UNWIND_LAT_ACCEL_NEAR_ZERO
    # The controller's internal sign is opposite the left-positive fit.
    pid = ctrl.pid.update(float(data["error"][j]), speed=float(data["speed"][j]),
                          feedforward=adjust_feedforward(float(data["ff"][j]), float(delta[j])), freeze_integrator=bool(data["limited"][j] or unwind))
    result[j-1] = ctrl.pid.i, -ctrl.torque_from_lateral_accel(pid, ctrl.torque_params)
  return result


def compare(data, tune="original"):
  if tune not in ("original", "centered", "both"):
    raise ValueError("Unknown replay tune")
  delta = validate(data)
  original = _replay(data, np.zeros_like(delta))
  recorded = np.column_stack((data["integral"][1:], data["request"][1:]))
  if not np.allclose(original, recorded, atol=1e-5, rtol=0):
    raise ValueError("Original PID or output does not reproduce the recorded window")
  j = int(data["marker"])-1
  out = {"tick": float(data["t"][j+1]), "ticks": len(original), "tune": tune,
         "max_original_error": float(np.max(np.abs(original-recorded)))}
  if tune in ("original", "both"):
    out["original"] = float(original[j, 1])
  if tune in ("centered", "both"):
    trial = _replay(data, delta)
    if not np.isfinite(trial).all():
      raise ValueError("Nonfinite result")
    out.update(centered=float(trial[j, 1]), max_integral_change=float(np.max(abs(trial[:, 0]-original[:, 0]))),
               opposite_at_marker=bool(trial[j, 1]*original[j, 1] < 0.))
  return out


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("windows", type=Path, nargs="+")
  parser.add_argument("--tune", choices=("original", "centered", "both"), default="original")
  args = parser.parse_args()
  for path in args.windows:
    with np.load(path, allow_pickle=False) as arrays:
      print(json.dumps({"case": path.name, **compare(dict(arrays), args.tune)}, allow_nan=False))
