"""Shared dynamics of StarPilot's TI2 CAN command limiter."""

from collections import deque
from copy import copy
from math import isfinite

from opendbc.car import DT_CTRL
from opendbc.car.lateral import apply_driver_steer_torque_limits
from opendbc.car.mazda.ti2_rates import TI2_RATES

TI2_COMMAND_MS = round(DT_CTRL * 1000)
# Keep a command history covering Panda's 250 ms real-time check plus one
# controller period for CAN delivery. The controller and Panda clocks differ.
TI2_RT_WINDOW_NS = 260_000_000
TI2_RT_DELTA = 1688
MAX_REPLAY_HISTORY = 256


def ti2_steering_limits(params, previous, driver_torque, rates=TI2_RATES):
  limits = copy(params)
  _, build, release = next(row for row in rates if abs(previous) <= row[0])
  limits.STEER_DELTA_UP = build * TI2_COMMAND_MS
  if abs(driver_torque) <= params.STEER_DRIVER_ALLOWANCE:
    limits.STEER_DELTA_DOWN = release * TI2_COMMAND_MS
  return limits


def ti2_opposing_assist(raw, driver_torque, steering_pressed):
  # Ramp down opposing assist through the usual TI2 rate limiter.
  return 0 if steering_pressed and raw * driver_torque < 0 else raw


def limit_ti2_realtime(history, torque, now_nanos):
  if not history or now_nanos < history[-1][0]:
    history.clear()
    history.append((now_nanos, 0))

  # Panda checks the first command after a pause against its old anchor
  # before recording a new one. Keep the prior window for that command.
  earliest = history[-1][0] - TI2_RT_WINDOW_NS
  while len(history) > 1 and history[1][0] < earliest:
    history.popleft()

  # Panda can be anchored to any command in this interval. Stay within the
  # intersection of those limits, including the zero reference on engage.
  low_reference = min(t for _, t in history)
  high_reference = max(t for _, t in history)
  limited = max(min(0, high_reference) - TI2_RT_DELTA, min(max(0, low_reference) + TI2_RT_DELTA, torque))
  history.append((now_nanos, limited))
  return limited


class Ti2SteeringReplay:
  """Replay Card's raw CAN command. This grants no authority or TI2 output proof.

  The caller supplies original contiguous history through the previous tick,
  including the predecessor just outside the real-time window. A cold start
  requires frame zero and empty history. Candidate requests must already be
  rounded to the Float32 actuator field that Card consumes.
  """

  def __init__(self, params, *, next_frame: int, previous_raw: int, history: tuple[tuple[int, int], ...]):
    maximum = params.STEER_MAX
    if (
      maximum != TI2_RATES[-1][0]
      or type(next_frame) is not int
      or next_frame < 0
      or type(previous_raw) is not int
      or abs(previous_raw) > maximum
      or type(history) is not tuple
      or len(history) > min(next_frame + 1, MAX_REPLAY_HISTORY)
      or (next_frame == 0 and (history or previous_raw != 0))
    ):
      raise ValueError('invalid TI2 encoder checkpoint')

    for i, row in enumerate(history):
      if type(row) is not tuple or len(row) != 2:
        raise ValueError('invalid TI2 encoder history row')
      stamp, raw = row
      if type(stamp) is not int or stamp <= 0 or type(raw) is not int or abs(raw) > maximum:
        raise ValueError('invalid TI2 encoder history row')
      if i and stamp <= history[i - 1][0]:
        # Initialization writes the zero anchor and the first output on the same tick.
        if not (i == 1 and history[0] == (stamp, 0)):
          raise ValueError('TI2 encoder history clock order')
    if next_frame > 0 and (not history or history[-1][1] != previous_raw):
      raise ValueError('invalid TI2 encoder checkpoint')
    self.params = params
    self.next_frame = next_frame
    self.previous_raw = previous_raw
    self._history = deque(history)

  def step(self, *, frame: int, now_nanos: int, requested: float, driver_torque: float,
           steering_pressed: bool, steering_active: bool) -> int:
    if (
      type(frame) is not int
      or frame != self.next_frame
      or type(now_nanos) is not int
      or len(self._history) >= MAX_REPLAY_HISTORY
      or now_nanos <= (self._history[-1][0] if self._history else 0)
      or type(requested) not in (float, int)
      or abs(requested) > 1
      or not isfinite(requested)
      or type(driver_torque) not in (float, int)
      or not isfinite(driver_torque)
      or type(steering_pressed) is not bool
      or type(steering_active) is not bool
    ):
      raise ValueError('incomplete TI2 encoder tick')

    raw = 0
    if steering_active:
      target = int(round(requested * self.params.STEER_MAX))
      target = ti2_opposing_assist(target, driver_torque, steering_pressed)
      limits = ti2_steering_limits(self.params, self.previous_raw, driver_torque)
      raw = apply_driver_steer_torque_limits(target, self.previous_raw, driver_torque, limits)
    self.previous_raw = limit_ti2_realtime(self._history, raw, now_nanos)
    self.next_frame += 1
    return self.previous_raw
