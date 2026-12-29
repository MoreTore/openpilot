"""Frozen left-positive centered feedforward model for the Mazda3 Gen2."""
from math import copysign, expm1, isfinite

from numpy import interp

from openpilot.starpilot.car.mazda.directional_feedforward import DirectionalCorrection

# Frozen fit 79f21703841f1f016f3f255b47090371f95d3686f79f51650cb27634e84a937e.
COEFFICIENTS = (0.2814988998652855, -0.24532706378404032, 0.34512086438551504, 0.14369171127610503,
                -0.04136142711831925, 0.20499599515894568, 0.20214765494379403, 0.26305385840101303)
LIMIT = 0.60
RAMP_SECONDS = 0.65
MAX_STEP_NS = 35_000_000
PARAM_MAX_AGE_NS = 100_000_000


def speed_weight(speed):
  return float(interp(speed, (10., 12., 33.5, 35.), (0., 1., 1., 0.)))


def bounded_correction(features):
  return min(LIMIT, max(-LIMIT, sum(x * beta for x, beta in zip(features, COEFFICIENTS, strict=True))))


def adjust_feedforward(native_ff, left_correction):
  # The PID and its nonlinear lookup are right-positive. The request negates the lookup.
  return native_ff - left_correction


class CenteredFeedforward:
  def __init__(self, *, directional=False):
    self.directional = DirectionalCorrection() if directional else None
    self.now_ns = 0
    self.params_current = False
    self.last_vehicle_values = {}
    self.source_ns = 0
    self.reset()

  def reset(self):
    if self.directional is not None:
      self.directional.reset()
    self.filters = None
    self.features = (0.,) * len(COEFFICIENTS)
    self.last_ns = None
    self.block_start_ns = 0
    self.carry = 0.
    self.blended = 0.
    self.weight = 0.
    self.ramp = 0.
    self.correction = 0.
    self.valid = False

  def vehicle_parameters(self, sm, now_ns, steer_ratio):
    """Admit current estimator values or reuse the last trusted native inputs."""
    self.now_ns = now_ns
    lp = sm["vehicleParameters"]
    stamp = self.source_ns = sm.logMonoTime["vehicleParameters"]
    defaults = {"angleOffsetDeg": 0., "roll": 0., "stiffnessFactor": 1., "steerRatio": steer_ratio}
    fields = {name: getattr(lp, name) for name in defaults}
    received = stamp > 0 and sm.seen["vehicleParameters"]
    finite = all(map(isfinite, fields.values()))
    self.params_current = bool(received and 0 <= now_ns - stamp <= PARAM_MAX_AGE_NS and
                               sm.all_checks(["vehicleParameters"]) and lp.valid and finite)
    if self.params_current:
      self.last_vehicle_values = fields
      return lp

    repaired = lp.as_builder()
    for name, value in (self.last_vehicle_values or defaults).items():
      setattr(repaired, name, value)
    return repaired.as_reader()

  def update(self, now_ns, speed, plan, roll, offset, *, available):
    """All signed inputs use the fit's convention. Offset is in steering-wheel degrees."""
    finite_speed = isfinite(speed)
    self.weight = speed_weight(speed) if finite_speed else 0.
    valid = available and finite_speed and all(map(isfinite, (plan, roll, offset)))
    elapsed_ns = 0 if self.last_ns is None else now_ns - self.last_ns
    dt = (elapsed_ns if elapsed_ns > 0 else 0) * 1e-9
    self.last_ns = now_ns
    restart = self.filters is None or not 0 < elapsed_ns <= MAX_STEP_NS
    if not valid:
      self.filters = None
      self.features = (0.,) * len(COEFFICIENTS)
      self.ramp = 0.
      # Fade only the last bounded scalar. Invalid inputs never update the filters.
      self.blended = copysign(max(0., abs(self.blended) - LIMIT * dt / RAMP_SECONDS), self.blended)
    else:
      bank = roll * 9.81
      values = (plan, bank, bank, offset, offset)
      if restart:
        self.filters = values
        self.block_start_ns = now_ns
        self.carry = copysign(max(0., abs(self.blended) - LIMIT * dt / RAMP_SECONDS), self.blended)
      else:
        self.filters = tuple(y - expm1(-dt / tau) * (x - y)
                             for x, y, tau in zip(values, self.filters, (.2, .4, 4., .4, 10.), strict=True))

      filtered_plan, bank_fast, bank_slow, offset_fast, offset_slow = self.filters
      s = (min(25., max(10., speed)) - 18.) / 8.
      size = bank_slow**2 / (bank_slow**2 + .15**2)
      self.features = (filtered_plan, bank_fast, bank_slow, offset_fast, offset_fast - offset_slow,
                       offset_slow * s, size, size * s)
      self.ramp = min(1., (now_ns - self.block_start_ns) * 1e-9 / RAMP_SECONDS)
      self.blended = self.ramp * bounded_correction(self.features) + (1. - self.ramp) * self.carry

    self.valid = valid
    blended = self.blended
    if self.directional is not None:
      self.directional.update(now_ns, speed, plan, valid=valid, restart=restart, dt=dt,
                              ramp=self.ramp, ramp_seconds=RAMP_SECONDS)
      blended += self.directional.blended
    self.correction = self.weight * blended
    return self.correction

  def apply(self, native_ff, cs, plan, lp):
    available = (self.params_current and cs.canValid and not cs.canTimeout and
                 not (cs.steeringPressed or cs.steerFaultTemporary or cs.steerFaultPermanent))
    # Native planned acceleration and roll are right-positive. The fitted offset used raw logged degrees.
    delta = self.update(self.now_ns, cs.vEgo, -plan, -lp.roll, lp.angleOffsetDeg, available=available)
    return adjust_feedforward(native_ff, delta)

  def write_diagnostics(self, state, car_control_mono_time):
    data = state.mazda3CenteredFeedforward
    data.version = 3 if self.directional is not None else 1
    data.carControlMonoTime = car_control_mono_time
    data.liveParametersCurrent = self.params_current
    data.featuresValid = self.valid
    data.features = list(self.features)
    data.speedWeight = self.weight
    data.ramp = self.ramp
    data.correction = self.correction
    data.vehicleParametersMonoTime = self.source_ns
    data.blendedCorrection = self.blended
    if self.directional is not None:
      data.blendedCorrection = self.blended + self.directional.blended
      data.directionalCorrection = self.weight * self.directional.blended
      data.directionalFit = self.directional.fit
      data.buildUpWeight = self.directional.build_weight
      data.pastPlan = self.directional.past
