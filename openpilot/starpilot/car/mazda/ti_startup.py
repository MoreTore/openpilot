"""Route Gen 1 torque-interceptor feedback before Card requires valid CAN."""

import time

from opendbc.car import Bus
from opendbc.car.mazda.interceptor_can import create_ti_steering_control
from opendbc.car.mazda.values import MazdaFlags


def request(card):
  cp = card.CP
  ti_profile = MazdaFlags.GEN1 | MazdaFlags.TORQUE_INTERCEPTOR
  if (cp.brand != 'mazda' or cp.passive or cp.notCar or len(cp.safetyConfigs) != 1 or
      cp.flags & ti_profile != ti_profile):
    return False
  if not card.params.get_bool('ControlsReady'):
    card.params.put_bool('ObdMultiplexingEnabled', True, block=True)
  return True


def advance(card, state, *, initialized):
  """Return whether startup owns the send cycle while TI_FEEDBACK is missing."""
  sm = card.sm
  pandas = sm['pandaStates']
  boot_ns = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
  if (not sm.all_checks(['pandaStates']) or not sm.seen['pandaStates'] or
      not 0 < sm.logMonoTime['pandaStates'] <= boot_ns or
      boot_ns - sm.logMonoTime['pandaStates'] > 300_000_000 or len(pandas) != 1):
    return not state.canValid

  panda, config = pandas[0], card.CP.safetyConfigs[0]
  configured = (panda.safetyModel == config.safetyModel and panda.safetyParam == config.safetyParam and
                panda.alternativeExperience == card.CP.alternativeExperience)
  if configured:
    if card.params.get_bool('ObdMultiplexingEnabled'):
      card.params.put_bool('ObdMultiplexingEnabled', False)
    if initialized and state.canValid and not state.canTimeout:
      card.mazda_ti_startup_pending = False
      return False
  elif state.canValid and not state.canTimeout:
    return False  # The ordinary startup path can now hand off to Mazda safety.

  # Some TIs stay silent until their first neutral command. Stage only with fresh
  # car buses and observable OBD traffic, and keep ordinary actuation inhibited.
  parsers = card.CI.can_parsers
  body = parsers[Bus.body]
  if (state.canTimeout or not state.standstill or state.gasPressed or not (panda.ignitionLine or panda.ignitionCan) or
      panda.controlsAllowed or panda.faults or panda.heartbeatLost or
      not all(parsers[bus].can_valid for bus in (Bus.pt, Bus.cam)) or
      not 0 < body.last_nonempty_nanos <= boot_ns or boot_ns - body.last_nonempty_nanos > 300_000_000):
    return True

  if configured:
    card.publish_sendcan([create_ti_steering_control(card.CI.CC.packer, 0)], valid=False)
  elif panda.safetyModel == 'elm327' and panda.safetyParam == 0 and not card.ci_initialized:
    card.CI.init(card.CP, *card.can_callbacks)
    card.params.put_bool('ControlsReady', True, block=True)
    card.ci_initialized = True
  return True
