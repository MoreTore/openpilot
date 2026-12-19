"""Offline Mazda 3 fixture. Never registered with CarInterface."""
from opendbc.car.mazda.interceptor_controller import CarController
from opendbc.car.mazda.values import CAR, MazdaFlags
from opendbc.car.mazda.tests.ti2_rates import RATES


def steps(applied: int, direction: int):
  if type(applied) is not int or abs(applied) > 8000 or direction not in (-1, 1):
    raise ValueError((applied, direction))
  for _ in range(10):
    row = next(r for r in RATES if abs(applied) <= r[0])
    _, build, release = row
    # Express the offset along the direction of travel, then restore its sign.
    x = direction * applied
    x = min(8000, x + build) if x >= 0 else min(build, x + release)
    applied = direction * x
    yield applied, row


def bounds(applied):
  return tuple(list(steps(applied, d))[-1][0] for d in (-1, 1))


class StudyController(CarController):
  # The harness supplies a fresh observation for each update. No sticky permission.
  observation = None

  def update(self, CC, CS, now_nanos):
    if self.CP.carFingerprint != CAR.MAZDA_3_2019 or self.CP.flags != MazdaFlags.GEN2:
      raise ValueError('unexpected vehicle')
    try:
      return super().update(CC, CS, now_nanos)
    finally:
      self.observation = None

  def _limit_steering(self, new_torque, driver_torque):
    if self.observation is None:
      return 0  # Last command may exceed the unknown current offset.
    if abs(new_torque) > self.ccp.STEER_MAX:
      raise ValueError(new_torque)
    low, high = bounds(self.observation)
    # Retain the normal driver taper before limiting motion from the sampled state.
    c = self.ccp
    driver = driver_torque * c.STEER_DRIVER_FACTOR
    upper = max(0, c.STEER_MAX + (c.STEER_DRIVER_ALLOWANCE + driver) * c.STEER_DRIVER_MULTIPLIER)
    lower = min(0, -c.STEER_MAX + (driver - c.STEER_DRIVER_ALLOWANCE) * c.STEER_DRIVER_MULTIPLIER)
    target = round(max(lower, min(upper, new_torque)))
    return max(low, min(high, target))


class FrictionRampController(StudyController):
  """Offline ramp through +/-2000. Keep further buildup at the original TI2 pace."""
  def _limit_steering(self, new_torque, driver_torque):
    target = super()._limit_steering(new_torque, driver_torque)
    if abs(target) <= 2000:
      return target
    # Finish the crossing frame at the threshold. Subsequent frames may add
    # at most ten original 4-count ticks from the achieved offset.
    limit = 2000 if abs(self.observation) < 2000 else abs(self.observation) + 40
    return max(-limit, min(limit, target))
