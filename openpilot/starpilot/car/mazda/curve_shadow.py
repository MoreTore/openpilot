"""Read-only Mazda3 shadow comparison. Subscribes to StarPilot messages and writes CSV to stdout."""
import csv
import math
import sys
import time

from openpilot.selfdrive.locationd.helpers import Pose, PoseCalibrator
from openpilot.starpilot.car.mazda.curve_blend import CurveBlend
from openpilot.starpilot.car.mazda.curve_comparison import supported

# The old recordings called vehicleParameters "liveParameters".
MAX_AGE_MS = {"carParams": 75000, "carState": 50, "carControl": 50, "carOutput": 50,
              "vehicleParameters": 100, "extrinsicsCalibration": 1000, "deviceMotion": 100}
COLUMNS = ("time_s", "speed_m_s", "observed_m_s2", "target_m_s2", "turn_weight", "unwind_weight",
           "prediction", "proposed", "requested", "post_limit", "turn_ff_weight", "unwind_ff_weight", "feedforward")


class Shadow:
  def __init__(self):
    self.model = CurveBlend()
    self.calibrator = PoseCalibrator()

  def sample(self, sm, now_ns: int) -> tuple | None:
    for service, age_ms in MAX_AGE_MS.items():
      if not sm.valid[service] or not 0 <= now_ns - sm.logMonoTime[service] <= age_ms * 1_000_000:
        self.model.reset()
        return None

    cp, cs, cc = sm["carParams"], sm["carState"], sm["carControl"]
    offset, calib, motion = sm["vehicleParameters"], sm["extrinsicsCalibration"], sm["deviceMotion"]
    if (not supported(cp) or cp.passive or
        not abs(cc.actuators.torque) <= 1. or not abs(sm["carOutput"].actuatorsOutput.torque) <= 1. or
        not cc.latActive or not cs.canValid or cs.steeringPressed or cs.steeringDisengage or cs.vehicleSensorsInvalid or
        cs.steerFaultTemporary or cs.steerFaultPermanent or not offset.valid or not offset.angleOffsetValid or
        len(calib.rpyCalib) != 3 or not all(map(math.isfinite, calib.rpyCalib)) or not motion.angularVelocityDevice.valid or
        not motion.orientationNED.valid or not motion.inputsOK or not motion.sensorsOK or not motion.posenetOK or
        not 0 <= now_ns - motion.timestamp <= 150_000_000):
      self.model.reset()
      return None

    self.calibrator.feed_extrinsics_calibration(calib)
    if not self.calibrator.calib_valid:
      self.model.reset()
      return None
    pose = self.calibrator.build_calibrated_pose(Pose.from_device_motion(motion))
    # Angular velocity and desired curvature are right positive in StarPilot.
    # The wheel, normalized commands and fitted curves are left positive.
    v = cs.vEgo
    observed = -v * pose.angular_velocity.yaw
    target = -v * v * cc.actuators.curvature
    t = sm.logMonoTime["carState"] * 1e-9
    result = self.model.update(t, v, cs.steeringAngleDeg, offset.angleOffsetDeg, observed, target)
    if result is None:
      return None
    return (t, v, observed, target, result.entering, result.leaving, result.prediction, result.command,
            cc.actuators.torque, sm["carOutput"].actuatorsOutput.torque, result.turn_ff_weight, result.unwind_ff_weight, result.feedforward)


def main() -> None:
  from openpilot.cereal import messaging

  sm = messaging.SubMaster(list(MAX_AGE_MS), poll="carState")
  shadow = Shadow()
  writer = csv.writer(sys.stdout, lineterminator="\n")
  writer.writerow(COLUMNS)
  sys.stdout.flush()
  print("Read-only Mazda3 comparison. Waiting for valid active data.", file=sys.stderr)
  while True:
    sm.update(100)
    if not sm.updated["carState"]:
      shadow.model.reset()
      continue
    row = shadow.sample(sm, time.monotonic_ns())
    if row is not None:
      writer.writerow(row)
      if sm.updated["deviceMotion"]:
        sys.stdout.flush()


if __name__ == "__main__":
  main()
