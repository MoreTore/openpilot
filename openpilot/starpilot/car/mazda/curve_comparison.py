"""Parked opt-in comparison for Mazda3. The manager starts only a subscriber."""
import json
import math
import os
import time
from pathlib import Path

from openpilot.starpilot.car.mazda.curve_blend import POOLED, speed_curve
from openpilot.starpilot.saved_document import commit_exact
from openpilot.starpilot.saved_source import read_saved

KEY = "Mazda3CurveComparison"
RESULT = "Mazda3CurveSummary"
PLATFORM = "MAZDA_3_2019"
MAX_BYTES = 1024


class Store:
  """Private, namespace-specific files beside Params. No change to the device's compiled Params schema."""
  def __init__(self, params):
    namespace = Path(params.get_param_path()).absolute()
    self.root = namespace.parent
    self.prefix = "." + namespace.name + "-"

  def get_param_path(self, key):
    if key not in (KEY, RESULT):
      raise ValueError("Unknown comparison file")
    return self.root / (self.prefix + key)


def supported(cp):
  return (cp is not None and cp.brand == "mazda" and not cp.notCar and
          cp.carFingerprint == PLATFORM and cp.lateralTuning.which() == "torque")


def should_run(started, params, CP):
  return bool(started and supported(CP) and not CP.passive and read_saved(Store(params), KEY, 8) == (b"1", True))


def rows(owner, parked):
  from openpilot.starpilot.ui.feature_settings_state import FeatureRow

  cp = owner.vehicle_params()
  if not supported(cp):
    return []
  store = Store(owner.params)
  raw, readable = read_saved(store, KEY, 8)
  valid = readable and raw in (None, b"0", b"1")
  editable = parked and valid and owner.authority("vehicle") and owner.authority("parked_preferences")
  reason = "The current tune keeps steering. Compare blended commands on the next drive and review the results when parked."
  if not valid:
    reason = "Comparison unavailable. Could not read the saved preference."
  elif not parked:
    reason = "Change this while parked. The current tune keeps steering."
  options = [FeatureRow(KEY, "Compare blended curves", "On" if raw == b"1" else "Off", raw,
                        ("Off", "On") if valid else (), available=editable, reason=reason, default_value="Off",
                        capability=(PLATFORM, int(cp.flags)))]
  if parked:
    options.extend(last_result(store))
  return options


def apply(owner, request):
  if (request.key != KEY or not request.confirmation or request.value not in ("Off", "On") or request.dependencies or
      request.expected not in (None, b"0", b"1") or request.related_source is not None or request.direction):
    return False

  def authorized():
    cp = owner.vehicle_params()
    return (owner.authority("vehicle") and owner.authority("parked_preferences") and supported(cp) and
            request.vehicle_fingerprint == owner.vehicle_fingerprint() == PLATFORM and request.capability == (PLATFORM, int(cp.flags)))

  store = Store(owner.params)
  return commit_exact(store, key=KEY, max_bytes=8, expected=request.expected, raw=b"1" if request.value == "On" else b"0",
                      authorized=authorized, lock_root=store.root, temp_prefix=".mazda3-option-").verified


def last_result(store):
  from openpilot.starpilot.ui.feature_settings_state import FeatureRow

  raw, ok = read_saved(store, RESULT, MAX_BYTES)
  if not ok or not raw:
    return []
  try:
    data = json.loads(raw)
    n, disagreements = data["samples"], data["opposite"]
    if type(n) is not int or type(disagreements) is not int or not 0 <= disagreements <= n:
      return []
    if not n:
      return [FeatureRow("", "Last curve comparison", "No valid samples")]
    difference = float(data["command_rmse"])
    pooled, blended = float(data["pooled_rmse"]), float(data["blended_rmse"])
    if not all(0. <= value <= 2. for value in (difference, pooled, blended)):
      return []
    return [FeatureRow("", "Last curve comparison", f"{n:,} samples",
                       reason="The Mazda tune steered throughout. These numbers measure command differences, not tracking accuracy."),
            FeatureRow("", "Prediction error", f"{pooled:.3f} / {blended:.3f}",
                       reason="Speed-only / blended RMSE against recorded steering after limits. Lower is closer."),
            FeatureRow("", "Command difference", f"{difference:.3f} RMS",
                       reason="Root mean square difference between blended and current steering requests on a normalized scale."),
            FeatureRow("", "Opposite requests", f"{100 * disagreements / n:.1f}%",
                       reason="Share of samples where requests had opposite signs and both exceeded 0.05 in magnitude.")]
  except (TypeError, KeyError, ValueError, OverflowError, RecursionError):
    return []


class Comparison:
  def __init__(self):
    self.samples = self.opposite = 0
    self.squared = self.pooled = self.blended = 0.
    self.last = self.start = None

  def add(self, row):
    if row is None:
      self.last = self.start = None
      return
    t, speed, observed, _, _, _, prediction, proposed, requested, output, *_ = row
    if self.last is None or not 0. < t - self.last <= .075:
      self.start = t
    self.last = t
    if t - self.start < 1.:  # Warm up again after every gap or disengagement.
      return
    self.samples += 1
    self.squared += (proposed - requested) ** 2
    self.pooled += (speed_curve(POOLED, speed, observed) - output) ** 2
    self.blended += (prediction - output) ** 2
    self.opposite += int(proposed * requested < 0. and min(abs(proposed), abs(requested)) > .05)

  def save(self, store):
    n = max(1, self.samples)
    raw = json.dumps({"samples": self.samples, "opposite": self.opposite, "command_rmse": math.sqrt(self.squared / n),
                      "pooled_rmse": math.sqrt(self.pooled / n), "blended_rmse": math.sqrt(self.blended / n)}, allow_nan=False).encode()
    previous, ok = read_saved(store, RESULT, MAX_BYTES)
    if ok and previous != raw:
      commit_exact(store, key=RESULT, max_bytes=MAX_BYTES, expected=previous, raw=raw,
                   authorized=lambda: True, lock_root=store.root, temp_prefix=".mazda3-result-")


def main():
  from openpilot.cereal import messaging
  from openpilot.common.params import Params
  from openpilot.starpilot.car.mazda.curve_shadow import MAX_AGE_MS, Shadow

  # Keep CSV from the standalone CLI out of manager logs. Only the last aggregate survives.
  os.nice(10)
  store = Store(Params())
  sm = messaging.SubMaster(list(MAX_AGE_MS), poll="carState")
  shadow, stats = Shadow(), Comparison()
  deadline = time.monotonic() + 60.
  try:
    while True:
      sm.update(100)
      if not sm.updated["carState"]:
        shadow.model.reset()
        stats.add(None)
      else:
        stats.add(shadow.sample(sm, time.monotonic_ns()))
      if time.monotonic() >= deadline:
        stats.save(store)
        deadline = time.monotonic() + 60.
  finally:
    stats.save(store)
