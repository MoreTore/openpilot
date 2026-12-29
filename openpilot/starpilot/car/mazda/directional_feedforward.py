"""Fixed-friction directional residual fitted on top of centered v1."""
from bisect import bisect_right
from collections import deque
from math import copysign, tanh

SPEED_KNOTS = (12., 18., 24., 30.)
SEGMENT_WIDTHS = (.35, .65, 1.50)
HISTORY_NS = 300_000_000

# models.split_fixed, verified fit SHA256 65207802e99eeeda1109a45db97fb0cdaba1cdaa0fad8c720a58b6bab797cae94.
# Rows follow SPEED_KNOTS. Columns integrate slope over the three acceleration segments.
BUILD_UP = (
  (0.14930765390183726, 0.12233362408931375, 0.04804165039663121),
  (0.244945699477816, 0.13044889245314484, 0.0171254883325816),
  (-0.29785332636185335, 0.1982664037472695, 0.05614844724674117),
  (-0.0712812614131652, 0.15731342137542031, 0.0438842134797246),
)
LET_DOWN = (
  (0.2295496782805895, 0.09207519654311051, 0.010173522421001302),
  (0.31139340854262937, 0.11923753321637119, -0.008366381193170108),
  (-0.14757860186754745, 0.15150545827627554, 0.02911280469083896),
  (0.051661072973852896, 0.19197604578421573, 0.01904470512113306),
)

# All speed and phase blends are convex. Extrema occur at fitted rows and segment knots.
LIMIT = max(abs(sum(slope * width for slope, width in zip(row, SEGMENT_WIDTHS[:n], strict=False)))
            for row in BUILD_UP + LET_DOWN for n in range(1, len(SEGMENT_WIDTHS) + 1))


def split_fixed(speed, plan, past):
  """Return the unweighted residual (m/s²) and build-up fraction. Left is positive."""
  magnitude = abs(plan)
  segments = (min(magnitude, .35), min(max(magnitude - .35, 0.), .65),
              min(max(magnitude - 1., 0.), 1.5))
  speed = min(SPEED_KNOTS[-1], max(SPEED_KNOTS[0], speed))
  low = min(bisect_right(SPEED_KNOTS, speed) - 1, len(SPEED_KNOTS) - 2)
  high = low + 1
  fraction = (speed - SPEED_KNOTS[low]) / (SPEED_KNOTS[high] - SPEED_KNOTS[low])

  def curve(rows):
    lower = sum(slope * length for slope, length in zip(rows[low], segments, strict=True))
    upper = sum(slope * length for slope, length in zip(rows[high], segments, strict=True))
    return lower + fraction * (upper - lower)

  weight = .5 * (1. + tanh(plan / .25) * tanh((plan - past) / .16))
  value = weight * curve(BUILD_UP) + (1. - weight) * curve(LET_DOWN)
  return (-value if plan < 0. else value), weight


class DirectionalCorrection:
  def __init__(self):
    self.history = deque()
    self.reset()

  def reset(self):
    self.history.clear()
    self.carry = self.blended = self.past = self.fit = 0.
    self.build_weight = .5

  def update(self, now_ns, speed, plan, *, valid, restart, dt, ramp, ramp_seconds):
    if not valid or restart:
      self.history.clear()
      self.carry = copysign(max(0., abs(self.blended) - LIMIT * dt / ramp_seconds), self.blended)
    if not valid:
      self.blended = self.carry
      self.past = self.fit = 0.
      self.build_weight = .5
      return

    self.history.append((now_ns, plan))
    cutoff = now_ns - HISTORY_NS
    while len(self.history) > 1 and self.history[1][0] <= cutoff:
      self.history.popleft()
    self.past = self.history[0][1]
    self.fit, self.build_weight = split_fixed(speed, plan, self.past)
    self.blended = ramp * self.fit + (1. - ramp) * self.carry
