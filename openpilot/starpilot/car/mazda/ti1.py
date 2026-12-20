from opendbc.car import structs
from opendbc.car.mazda.values import GEN1, MazdaFlags


def mazda_ti1_supported(cp):
  ti1_flags = MazdaFlags.GEN1 | MazdaFlags.TORQUE_INTERCEPTOR
  generation_flags = MazdaFlags.GEN2 | MazdaFlags.GEN3
  return (cp is not None and cp.brand == 'mazda' and cp.carFingerprint in GEN1 and
          cp.flags & (ti1_flags | generation_flags) == ti1_flags and not (cp.passive or cp.notCar or cp.dashcamOnly) and
          cp.steerControlType == structs.CarParams.SteerControlType.torque and cp.lateralTuning.which() == 'torque')


def mazda_ti1_smoothing(cp):
  # The 6.7.9 model applied this filter and included it in the lateral delay.
  return 0.1 if mazda_ti1_supported(cp) else 0.0


def mazda_ti1_nnff_mode(cp, params):
  if not mazda_ti1_supported(cp) or params.get_bool('SafeMode'):
    return None
  if params.get_bool('MazdaTi1NNFF'):
    return 'full'
  if params.get_bool('MazdaTi1NNFFLite'):
    return 'lite'
  return None
