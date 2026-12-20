from collections import deque
from copy import copy

import numpy as np

from opendbc.can import CANPacker
from opendbc.car import Bus, structs
from opendbc.car.lateral import apply_driver_steer_torque_limits
from opendbc.car.interfaces import CarControllerBase
from opendbc.car.mazda import interceptor_can as mazdacan
from opendbc.car.mazda.ti2_rates import TI2_RATES
from opendbc.car.mazda.values import InterceptorControllerParams, Buttons, MazdaFlags
from opendbc.car import DT_CTRL
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.params import Params

VisualAlert = structs.CarControl.HUDControl.VisualAlert
LongCtrlState = structs.CarControl.Actuators.LongControlState

TI2_COMMAND_MS = round(DT_CTRL * 1000)
# Keep a command history covering Panda's 250 ms real-time check plus one
# controller period for CAN delivery. The controller and Panda clocks differ.
TI2_RT_WINDOW_NS = 260_000_000
TI2_RT_DELTA = 1688


class CarController(CarControllerBase):
  def __init__(self, dbc_names, CP):
    super().__init__(dbc_names, CP)
    self.apply_torque_last = 0
    self.ti_apply_torque_last = 0
    self.ti2 = bool(CP.flags & (MazdaFlags.GEN2 | MazdaFlags.GEN3))
    self.ti2_command_history = deque()
    self.packer = CANPacker(dbc_names[Bus.pt])
    self.brake_counter = 0
    self.ccp = InterceptorControllerParams(CP)
    self.hold_timer_frame = 0
    self.hold_delay_frame = 0
    self.resume_timer_frame = -50
    self.acc_filter = FirstOrderFilter(0.0, .1, DT_CTRL, initialized=False)
    self.blend_source = None
    self.stop_handoff = False
    self.experimental_mode = False
    self.params = Params()

  def _accel_command(self, CC, stock, requested, neutral):
    if not CC.longActive or not self.params.get_bool("BlendedACC"):
      self.blend_source = None
      self.stop_handoff = False
      return requested if CC.longActive else neutral

    stopping = CC.actuators.longControlState == LongCtrlState.stopping
    if self.blend_source != self.experimental_mode:
      # Seed the filter from the new source, never the previous controller.
      self.acc_filter.initialized = False
      self.stop_handoff = self.blend_source is True and not self.experimental_mode
      self.blend_source = self.experimental_mode

    # Stock ACC may still request acceleration when the stop detector clears.
    # Keep the more restrictive request until the plan allows acceleration.
    if not stopping and requested > neutral:
      self.stop_handoff = False
    target = requested if self.experimental_mode else stock
    if stopping or self.stop_handoff:
      target = min(target, requested, neutral)
    output = self.acc_filter.update(target)
    if target <= neutral < output:
      self.acc_filter.x = output = target
    return output

  def _limit_steering(self, new_torque, driver_torque):
    last = self.apply_torque_last
    limits = self.ccp
    if self.ti2:
      limits = copy(self.ccp)
      _, build, release = next(row for row in TI2_RATES if abs(last) <= row[0])
      limits.STEER_DELTA_UP = build * TI2_COMMAND_MS
      if abs(driver_torque) <= self.ccp.STEER_DRIVER_ALLOWANCE:
        limits.STEER_DELTA_DOWN = release * TI2_COMMAND_MS
      projection = self.learning_projection_observer
      if projection is not None:
        requested_raw = int(round(projection.requested * limits.STEER_MAX))
        projection.input(requested_raw, limits.STEER_MAX, last, driver_torque, limits)
    return apply_driver_steer_torque_limits(new_torque, last, driver_torque, limits)

  def _limit_ti2_realtime(self, torque, now_nanos):
    history = self.ti2_command_history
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

  def update(self, CC, CS, now_nanos):
    projection = self.learning_projection_observer if self.ti2 else None
    if projection is not None:
      projection.begin(CC.actuators.torque, self.frame)
    can_sends = []

    apply_torque = 0
    ti_apply_torque = 0

    if CC.latActive and CS.lkas_allowed_speed:
      # calculate steer and also set limits due to driver torque
      new_torque = int(round(CC.actuators.torque * self.ccp.STEER_MAX))
      driver_torque = CS.out.steeringTorque
      if self.ti2 and CS.out.steeringPressed and new_torque * driver_torque < 0:
        # Ramp down opposing assist through the usual TI2 rate limiter.
        new_torque = 0
      apply_torque = self._limit_steering(new_torque, driver_torque)
      if self.CP.flags & MazdaFlags.TORQUE_INTERCEPTOR:
        apply_torque = 0
        if CS.ti_lkas_allowed:
          ti_limits = self.ccp.ti_limits
          ti_new_torque = int(round(CC.actuators.torque * ti_limits.STEER_MAX))
          ti_apply_torque = apply_driver_steer_torque_limits(
            ti_new_torque, self.ti_apply_torque_last, CS.out.steeringTorque, ti_limits)

    if self.ti2:
      apply_torque = self._limit_ti2_realtime(apply_torque, now_nanos)
    self.apply_torque_last = apply_torque
    self.ti_apply_torque_last = ti_apply_torque

    if self.CP.flags & MazdaFlags.GEN1:
      if CC.cruiseControl.cancel:
        # If brake is pressed, let us wait >70ms before trying to disable crz to avoid
        # a race condition with the stock system, where the second cancel from openpilot
        # will disable the crz 'main on'. crz ctrl msg runs at 50hz. 70ms allows us to
        # read 3 messages and most likely sync state before we attempt cancel.
        self.brake_counter = self.brake_counter + 1
        if self.frame % 10 == 0 and not (CS.out.brakePressed and self.brake_counter < 7):
          # Cancel Stock ACC if it's enabled while OP is disengaged
          # Send at a rate of 10hz until we sync with stock ACC state
          can_sends.append(mazdacan.create_button_cmd(self.packer, self.CP, CS.crz_btns_counter, Buttons.CANCEL))
      else:
        self.brake_counter = 0
        if CC.cruiseControl.resume and self.frame % 5 == 0:
          # Mazda Stop and Go requires a RES button (or gas) press if the car stops more than 3 seconds
          # Send Resume button when planner wants car to move
          can_sends.append(mazdacan.create_button_cmd(self.packer, self.CP, CS.crz_btns_counter, Buttons.RESUME))

      # send HUD alerts
      if self.frame % 50 == 0 and not self.CP.flags & MazdaFlags.NO_FSC:
        ldw = CC.hudControl.visualAlert == VisualAlert.ldw
        steer_required = CC.hudControl.visualAlert == VisualAlert.steerRequired
        # TODO: find a way to silence audible warnings so we can add more hud alerts
        steer_required = steer_required and CS.lkas_allowed_speed
        can_sends.append(mazdacan.create_alert_command(self.packer, CS.cam_laneinfo, ldw, steer_required))

      if self.CP.openpilotLongitudinalControl:
        hold = False
        if CS.out.standstill:
          hold = (self.frame - self.hold_timer_frame) < 600
        else:
          self.hold_timer_frame = self.frame

        op_acc = np.clip(CC.actuators.accel * 1150, -1000, 1000)
        command = self._accel_command(CC, CS.crz_info["ACCEL_CMD"], op_acc, 0)
        if self.frame % 2 == 0:
          command = np.clip(command, -1000, 0 if CS.out.standstill else 1000)
          can_sends.extend(mazdacan.create_radar_command(self.packer, self.frame, CC.longActive, CS, hold, command))

    elif self.CP.flags & MazdaFlags.GEN2:
      acc = CS.acc
      if self.CP.openpilotLongitudinalControl:
        op_acc = np.clip((CC.actuators.accel * 200) + 2000, 1300, 2400)
        command = self._accel_command(CC, CS.acc["ACCEL_CMD"], op_acc, 2000)
        acc = {**CS.acc, "ACCEL_CMD": np.clip(command, 1300, 2400)}

      if not CC.longActive or CS.out.brakePressed:
        self.resume_timer_frame = -50

      if self.frame % 2 == 0:  # ACC is sent at 50 Hz.
        hold = False
        if not CS.out.standstill:
          self.hold_timer_frame = self.hold_delay_frame = self.frame
        elif self.frame - self.hold_delay_frame >= 50:
          # Wait until the car has stopped before applying the electric brake.
          if (CC.longActive and not CS.out.brakePressed and
              ((CC.cruiseControl.resume and CC.actuators.longControlState != LongCtrlState.stopping) or
               CS.out.gasPressed or CS.acc["RESUME"])):
            self.resume_timer_frame = self.frame
          else:
            self.resume_timer_frame = -50
            hold = self.frame - self.hold_timer_frame < 600

        resume = self.frame - self.resume_timer_frame < 50
        can_sends.append(mazdacan.create_acc_cmd(self.packer, acc, hold and CC.longActive, resume and CC.longActive))

    # send steering command
    steering = mazdacan.create_steering_control(
      self.packer, self.CP, self.frame, apply_torque, CS.cam_lkas,
      ti_apply_torque if self.CP.flags & MazdaFlags.TORQUE_INTERCEPTOR else None)
    can_sends.extend(steering)

    new_actuators = CC.actuators.as_builder()
    if self.CP.flags & MazdaFlags.TORQUE_INTERCEPTOR:
      new_actuators.torque = ti_apply_torque / self.ccp.ti_limits.STEER_MAX
      new_actuators.torqueOutputCan = ti_apply_torque
    else:
      new_actuators.torque = apply_torque / self.ccp.STEER_MAX
      new_actuators.torqueOutputCan = apply_torque

    if projection is not None and steering:
      projection.emit('mazda.EPS_LKAS', apply_torque, CC.latActive, steering[0])
      projection.finish(new_actuators.torque)
    self.frame += 1
    return new_actuators, can_sends
