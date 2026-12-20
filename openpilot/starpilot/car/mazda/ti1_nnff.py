"""Twilsonco's legacy NNFF controller for first-generation Mazda Torque Interceptors."""

import json
import math
from collections import deque
from pathlib import Path

import numpy as np

from opendbc.car.mazda.values import CAR, GEN1
from openpilot.cereal import log
from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.pid import PIDController
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.controls.lib.latcontrol_torque import LatControlTorque
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.starpilot.lateral.torque_shaping import KP


# 6.7.9 prefers an exact model and uses the CX-9 2021 model as the Gen 1 substitute.
MODEL_DIR = Path(__file__).parent
PLAN_TIMES = np.asarray(ModelConstants.T_IDXS)
PLAN_TIME_STEPS = np.diff(PLAN_TIMES)
FRICTION_LOOKAHEAD_JERK_GAIN = 0.4


class _TorqueModel:
  def __init__(self, path):
    with path.open(encoding="utf-8") as handle:
      model = json.load(handle)
    self.mean = np.asarray(model["input_mean"], dtype=np.float32).reshape(-1)
    self.std = np.asarray(model["input_std"], dtype=np.float32).reshape(-1)
    if (model["input_size"] != 18 or model["output_size"] != 1 or self.mean.shape != (18,) or self.std.shape != (18,) or
        not np.isfinite(self.mean).all() or not np.isfinite(self.std).all() or np.any(self.std <= 0.0)):
      raise ValueError("Invalid Mazda TI1 NNFF normalization")

    self.layers = []
    input_width = self.mean.size
    for layer in model["layers"]:
      weights = np.asarray(layer[next(key for key in layer if key.endswith("_W"))], dtype=np.float32).T
      bias = np.asarray(layer[next(key for key in layer if key.endswith("_b"))], dtype=np.float32).reshape(-1)
      activation = layer["activation"]
      if (weights.shape != (input_width, bias.size) or not np.isfinite(weights).all() or
          not np.isfinite(bias).all() or activation not in ("σ", "identity")):
        raise ValueError("Invalid Mazda TI1 NNFF layer")
      self.layers.append((weights, bias, activation))
      input_width = bias.size
    if input_width != 1:
      raise ValueError("Invalid Mazda TI1 NNFF output")
    self.friction_override = self.evaluate((10.0, 0.0, 0.2)) < 0.1

  def evaluate(self, inputs):
    features = np.zeros(self.mean.size, dtype=np.float32)
    features[:len(inputs)] = inputs
    output = (features - self.mean) / self.std
    for weights, bias, activation in self.layers:
      output = output @ weights + bias
      if activation == "σ":
        with np.errstate(over="ignore"):
          output = 1.0 / (1.0 + np.exp(-output))
    return float(output[0])


def _model_plan(model_data):
  if model_data is None:
    return None
  axes = tuple(np.asarray(values, dtype=float) for values in (model_data.acceleration.y, model_data.orientation.x, model_data.orientation.y))
  if any(axis.shape != PLAN_TIMES.shape or not np.isfinite(axis).all() for axis in axes):
    return None
  return axes


class MazdaTi1Nnff(LatControlTorque):
  def __init__(self, CP, CI, dt, *, controller_mode, use_full_model: bool):
    super().__init__(CP, CI, dt, controller_mode=controller_mode)
    self.starpilot_extension = None
    # 6.7.9's controls process applied the configured legacy Kp (default 0.6)
    # to both NNFF modes after construction. Their PI runs in torque units.
    self.pid = PIDController(KP, 0.3, pos_limit=self.steer_max, neg_limit=-self.steer_max, rate=1 / dt)
    self.use_full_model = use_full_model
    self._model = None
    if use_full_model:
      try:
        model = MODEL_DIR / f"{CP.carFingerprint}.json" if CP.carFingerprint in GEN1 else None
        if model is None or not model.is_file():
          model = MODEL_DIR / f"{CAR.MAZDA_CX9_2021}.json"
        self._model = _TorqueModel(model)
      except (OSError, ValueError, KeyError, TypeError, StopIteration) as error:
        cloudlog.warning(f"Mazda TI1 NNFF model unavailable: {error}")
    self.nnff_loaded = self._model is not None
    self.lat_accel_friction_factor = 0.7
    self.pitch = FirstOrderFilter(0.0, 0.5, dt)
    self.actuator_delay = float(CP.steerActuatorDelay)
    self.history = deque(maxlen=round(0.3 / dt))
    self.history_offsets = (0, round(0.1 / dt), round(0.2 / dt))

    from openpilot.starpilot.flm.runtime_adapter_registry import baseline_values

    self.native_learning_baseline = baseline_values(self)

  def update_limits(self):
    self.pid.set_limits(self.steer_max, -self.steer_max)

  def _neural_terms(self, cs, vm, roll, setpoint, measurement, desired_accel, delay, raw_delay, pose, plan):
    model_accel, model_roll, model_pitch = plan
    lookahead = np.interp(cs.vEgo, (9.0, 30.0), (1.4, 2.0))
    end = next((i for i, time in enumerate(PLAN_TIMES) if time > lookahead), 16)
    future_jerk = (np.diff(model_accel) / PLAN_TIME_STEPS)[5:end]
    desired_jerk = (np.interp(delay, PLAN_TIMES, model_accel) - desired_accel) / delay
    lookahead_jerk = 0.0
    measured_jerk = 0.0
    if future_jerk.size and np.all(np.sign(future_jerk) == np.sign(desired_jerk)):
      lookahead_jerk = float(min((*future_jerk, desired_jerk), key=abs))
    if lookahead_jerk != 0.0:
      measured_jerk = -vm.calc_curvature(math.radians(cs.steeringRateDeg), cs.vEgo, 0.0) * cs.vEgo ** 2
    else:
      self.lat_accel_friction_factor = 1.0

    pitch = 0.0
    if pose is not None:
      pitch_sample = float(pose.orientation.xyz[1])
      if math.isfinite(pitch_sample):
        pitch = self.pitch.update(pitch_sample)
        roll *= math.cos(pitch)

    self.history.append((desired_accel, roll))
    past_accel, past_roll = zip(*(self.history[min(len(self.history) - 1, offset)] for offset in self.history_offsets), strict=True)
    future_times = np.array((0.3, 0.6, 1.0, 1.5)) + raw_delay
    future_times += 0.5 * cs.aEgo * (future_times / max(cs.vEgo, 1.0))
    future_accel = np.interp(future_times, PLAN_TIMES, model_accel)
    future_roll = (np.interp(future_times, PLAN_TIMES, model_roll) + roll) * np.cos(np.interp(future_times, PLAN_TIMES, model_pitch) + pitch)
    roll_features = [*past_roll, *future_roll]

    jerk_setpoint = FRICTION_LOOKAHEAD_JERK_GAIN * lookahead_jerk
    jerk_measurement = FRICTION_LOOKAHEAD_JERK_GAIN * measured_jerk
    torque_setpoint = self._model.evaluate([cs.vEgo, setpoint, jerk_setpoint, roll, *([setpoint] * 7), *roll_features])
    torque_measurement = self._model.evaluate([cs.vEgo, measurement, jerk_measurement, roll, *([measurement] * 7), *roll_features])
    torque_error = torque_setpoint - torque_measurement
    blend = np.interp(abs(desired_accel), (1.0, 2.0), (0.0, 1.0))
    if blend > 0.0:
      direct_error = self._model.evaluate([cs.vEgo, setpoint - measurement, jerk_setpoint - jerk_measurement, 0.0])
      if np.sign(torque_error) == np.sign(direct_error) and abs(torque_error) < abs(direct_error):
        torque_error = torque_error * (1.0 - blend) + direct_error * blend

    friction_input = self.lat_accel_friction_factor * (setpoint - measurement) + jerk_setpoint
    feedforward = self._model.evaluate([cs.vEgo, desired_accel, friction_input, roll, *past_accel, *future_accel, *roll_features])
    return torque_error, feedforward

  def update(self, active, CS, VM, params, steer_limited_by_safety, desired_curvature, curvature_limited, lat_delay, *,
             calibrated_pose=None, model_data=None, raw_lateral_delay=None):
    pid_log = log.ControlsState.LateralTorqueState.new_message()
    if not active:
      return 0.0, 0.0, pid_log

    actual_curvature = -VM.calc_curvature(math.radians(CS.steeringAngleDeg - params.angleOffsetDeg), CS.vEgo, params.roll)
    desired_accel = desired_curvature * CS.vEgo ** 2
    actual_accel = actual_curvature * CS.vEgo ** 2
    low_speed = np.interp(CS.vEgo, (0.0, 10.0, 20.0, 30.0), (12.0, 3.0, 1.0, 0.0)) ** 2
    setpoint = desired_accel + low_speed * desired_curvature
    measurement = actual_accel + low_speed * actual_curvature

    plan = _model_plan(model_data) if self.nnff_loaded else None
    terms = None
    if plan is not None and math.isfinite(lat_delay) and lat_delay > 0.0:
      raw_delay = raw_lateral_delay if raw_lateral_delay is not None and math.isfinite(raw_lateral_delay) else self.actuator_delay
      terms = self._neural_terms(CS, VM, params.roll, setpoint, measurement, desired_accel, lat_delay, raw_delay, calibrated_pose, plan)
    if terms is None or not all(map(math.isfinite, terms)):
      # NNFF Lite and legacy full NNFF without usable model output use this law.
      error = self.torque_from_lateral_accel(setpoint, self.torque_params) - self.torque_from_lateral_accel(measurement, self.torque_params)
      feedforward = self.torque_from_lateral_accel(desired_accel - params.roll * ACCELERATION_DUE_TO_GRAVITY, self.torque_params)
    else:
      error, feedforward = terms
      if self._model.friction_override:
        error += self.torque_from_lateral_accel(0.0, self.torque_params)

    output = self.pid.update(error, speed=CS.vEgo, feedforward=feedforward,
                             freeze_integrator=steer_limited_by_safety or CS.steeringPressed or CS.vEgo < 5.0)
    pid_log.active = True
    pid_log.error = float(error)
    pid_log.p, pid_log.i, pid_log.d, pid_log.f = map(float, (self.pid.p, self.pid.i, self.pid.d, self.pid.f))
    pid_log.output = float(-output)
    pid_log.actualLateralAccel = float(actual_accel)
    pid_log.desiredLateralAccel = float(desired_accel)
    pid_log.saturated = bool(self._check_saturation(self.steer_max - abs(output) < 1e-3, CS, steer_limited_by_safety, curvature_limited))
    return float(-output), 0.0, pid_log
