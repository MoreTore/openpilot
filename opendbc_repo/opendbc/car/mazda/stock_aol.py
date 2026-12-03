from opendbc.car import structs
from opendbc.car.mazda.values import CAR, MazdaFlags

CARS = frozenset((CAR.MAZDA_CX5, CAR.MAZDA_CX5_2022, CAR.MAZDA_CX9_2021))


def native_param_supported(param):
  if param & int(MazdaFlags.GEN1):
    # Gen 1 encodes the interceptor and camera/radar configuration in bits 3-6.
    no_steering_path = param & int(MazdaFlags.NO_FSC) and not param & int(MazdaFlags.TORQUE_INTERCEPTOR)
    return (param & ~0x79) == 0 and not no_steering_path
  return param == 0 or (param & ~int(MazdaFlags.MANUAL_TRANSMISSION)) in (int(MazdaFlags.GEN2), int(MazdaFlags.GEN3))


def qualified(cp, *, marked_only=False):
  if (cp.brand != "mazda" or cp.passive or cp.notCar or cp.dashcamOnly or not cp.pcmCruise or
      cp.fingerprintSource == structs.CarParams.FingerprintSource.fixed or len(cp.safetyConfigs) != 1 or
      cp.alternativeExperience not in ((32,) if marked_only else (0, 32))):
    return False
  config = cp.safetyConfigs[0]
  param = int(config.safetyParam)
  if config.safetyModel != structs.CarParams.SafetyModel.mazda or not native_param_supported(param):
    return False
  if param == 0:
    return (cp.carFingerprint in CARS and int(cp.flags) == int(MazdaFlags.GEN1) and
            cp.transmissionType != structs.CarParams.TransmissionType.manual and not cp.openpilotLongitudinalControl)
  expected = int(cp.flags)
  if expected & MazdaFlags.GEN1:
    expected &= ~int(MazdaFlags.MANUAL_TRANSMISSION)
  return param == expected


def temporary_restriction(cp, state):
  return bool(state is not None and qualified(cp, marked_only=True) and state.canValid and not state.canTimeout and
              not state.steerFaultPermanent and (state.gearShifter != structs.CarState.GearShifter.drive or
                                                 state.steerFaultTemporary or (not cp.steerAtStandstill and state.standstill) or
                                                 (cp.minSteerSpeed > 0 and state.vEgo < cp.minSteerSpeed)))


def native_observation(native, *, latched, panda_ready, restricted, now_ns, pending_since_ns):
  lost = not panda_ready or native is None
  if not latched or lost or restricted:
    return 0, lost, False
  if native.requestedLateral and native.lateralAllowed:
    return 0, False, False
  pending_since_ns = pending_since_ns or now_ns
  return pending_since_ns, False, now_ns - pending_since_ns >= 200_000_000
