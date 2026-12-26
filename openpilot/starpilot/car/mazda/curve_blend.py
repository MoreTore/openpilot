"""2019 Mazda3 curve controller for shadow comparisons. No actuator interface."""
import math
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass

# Training-route fits from steer-lab/mazda3-speed-2. Each tuple is (a, b, c).
# The last anchor had only two training routes and uses the shared fallback.
SPEEDS = (3, 7.5, 12.5, 17.5, 22.5, 27.5, 32.5, 37.5)
POOLED = (
  (32, 0.30455177549536233, 0.2189200871473428),
  (1.334780144685441, 1.371295861980132, 0),
  (2.5755692763153673, 0.6919799195438308, 0.12793298008122497),
  (1.07214923094104, 1.6359480544707252, 0),
  (32, 0.0755823573090397, 0.28520208164603794),
  (28.679576147189913, 0.08332422965586955, 0.2758410880993641),
  (16.583892742749168, 0.07091001041853981, 0.31754253986690734),
  (1.4893164533088556, 0.8750855529804473, 0.09492566212980813),
)
TURNING = (
  (32, 1.1214991500346088, 0.08776539649130782),
  (18.50391948069188, 0.9494338336472342, 0.13711068377133354),
  (11.93863655413461, 0.8738187685057153, 0.13895775660224766),
  (9.589594249633148, 0.766150764128611, 0.15897821125683448),
  (8.594546828219006, 0.7251390252968363, 0.1568745326794385),
  (7.7027487565780115, 0.75021046453256, 0.1501999059054149),
  (5.545158745241173, 0.8483896107943575, 0.11167231552373622),
  (1.4893164533088556, 0.8750855529804473, 0.09492566212980813),
)
UNWINDING = (
  (32, -0.06401928295693829, 0.22106443460244893),
  (32, -0.05216561611804793, 0.20250526934151405),
  (32, -0.08459325133000736, 0.22477033960061266),
  (32, -0.23610230051190556, 0.27405842152344423),
  (25.703690249452006, -0.442027167037973, 0.36504599287043954),
  (25.703690249452006, -0.38967202088264613, 0.33474372592571955),
  (11.93863655413461, -0.08689248753878248, 0.28859826048959675),
  (1.4893164533088556, 0.8750855529804473, 0.09492566212980813),
)


def clip(x: float, limit: float) -> float:
  return min(limit, max(-limit, x))


def smooth(x: float) -> float:
  t = min(1., max(0., x))
  return t * t * (3. - 2. * t)


def curve(params: tuple[float, float, float], accel: float) -> float:
  a, b, c = params
  return clip(0.5 * b * math.tanh(0.5 * a * accel) + c * accel, 1.)


def speed_curve(bank, v: float, accel: float) -> float:
  """Interpolate bounded predictions with zero slope at the anchors."""
  j = min(len(SPEEDS) - 2, max(0, bisect_right(SPEEDS, v) - 1))
  s = smooth((v - SPEEDS[j]) / (SPEEDS[j + 1] - SPEEDS[j]))
  return (1. - s) * curve(bank[j], accel) + s * curve(bank[j + 1], accel)


def blend(v: float, accel: float, entering: float, leaving: float) -> float:
  pooled = speed_curve(POOLED, v, accel)
  return pooled + entering * (speed_curve(TURNING, v, accel) - pooled) + leaving * (speed_curve(UNWINDING, v, accel) - pooled)


@dataclass(frozen=True)
class Estimate:
  # All signs are left positive. 'prediction' is for comparison with logs only.
  prediction: float
  entering: float
  leaving: float
  turn_ff_weight: float
  unwind_ff_weight: float
  feedforward: float
  command: float


class CurveBlend:
  """One instance per uninterrupted stream. Time in seconds, v in m/s, acceleration in m/s²."""

  def __init__(self):
    self.history: deque[tuple[float, float, float]] = deque(maxlen=64)
    self.targets: deque[tuple[float, float]] = deque(maxlen=128)
    self.reset()

  def reset(self) -> None:
    self.history.clear()
    self.targets.clear()
    self.entering = self.leaving = self.command = self.integral = 0.

  def _reference(self, t: float, v: float, target: float, preview_s: float) -> float:
    # Only shorten explicitly supplied preview. Never invent a delay for a
    # current request or apply a second shift to StarPilot's shaped curvature.
    self.targets.append((t, target))
    horizon = .35 - .25 * smooth((v - 4.) / 12.)
    at = t - max(0., preview_s - horizon)
    while len(self.targets) > 1 and self.targets[1][0] <= at:
      self.targets.popleft()
    t0, y0 = self.targets[0]
    if t0 >= at or len(self.targets) == 1:
      return y0
    t1, y1 = self.targets[1]
    return y0 + (at - t0) / (t1 - t0) * (y1 - y0)

  def update(self, t: float, v: float, angle_deg: float, offset_deg: float, observed: float, target: float,
             *, preview_s: float = 0.) -> Estimate | None:
    if not all(map(math.isfinite, (t, v, angle_deg, offset_deg, observed, target))) or not 1. <= v < 60. or not 0. <= preview_s <= .5:
      self.reset()
      return None

    dt = t - self.history[-1][0] if self.history else 0.
    if not 0. < dt <= .075:
      self.reset()
      dt = 0.

    # Use a fixed time horizon at either the 20 Hz pose or 100 Hz control cadence.
    target = self._reference(t, v, target, preview_s)
    radius = abs(math.radians(angle_deg - offset_deg))
    self.history.append((t, radius, abs(target)))
    start = t - .100
    while len(self.history) > 2 and self.history[1][0] <= start:
      self.history.popleft()
    toward = away = 0.
    if len(self.history) >= 2 and self.history[0][0] <= start + 1e-8:
      t0, wheel0, ref0 = self.history[0]
      t1, wheel1, ref1 = self.history[1]
      frac = max(0., min(1., (start - t0) / (t1 - t0)))
      delta = 1000. * (radius - (wheel0 + frac * (wheel1 - wheel0)))
      demand = abs(target) - (ref0 + frac * (ref1 - ref0))
      # The tuner's +/-4 mrad boundary is inside a continuous 1..6 mrad ramp.
      toward = smooth((demand - .005) / .045)
      away = smooth((-demand - .005) / .045)
      alpha = -math.expm1(-dt / .045)
      self.entering += alpha * (smooth((delta - 1.) / 5.) - self.entering)
      self.leaving += alpha * (smooth((-delta - 1.) / 5.) - self.leaving)

    prediction = blend(v, observed, self.entering, self.leaving)
    # Only use motion-specific feedforward when the reference is moving the same
    # way. Otherwise wheel oscillation could reinforce itself at a fixed target.
    # Never use the signed unwinding curve as a PID gain or inverse lookup.
    # Retain at least 45% pooled feedforward even at full agreement.
    turn_weight = .55 * self.entering * toward
    unwind_weight = .55 * self.leaving * away
    ff = blend(v, target, turn_weight, unwind_weight)
    error = target - observed
    # Less lateral acceleration per degree of steering at low speed. Bound
    # the extra feedback to 2x and taper it out between 5 and 13 m/s.
    kp = .18 * (1. + smooth((13. - v) / 8.))
    p = kp * error
    trial = clip(self.integral + .08 * dt * error, .18)
    request = ff + p + trial
    bounded = clip(self.command + clip(request - self.command, 2. * dt), 1.)
    if (request - bounded) * error <= 0.:
      self.integral = trial
    self.command = bounded
    return Estimate(prediction, self.entering, self.leaving, turn_weight, unwind_weight, ff, self.command)
