from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from opendbc.car import Bus, gen_empty_fingerprint, structs
from opendbc.car.mazda.interface import CarInterface
from opendbc.car.mazda.stock_aol import qualified
from opendbc.car.mazda.values import CAR
from openpilot.cereal import messaging
from openpilot.common.params import Params
from openpilot.starpilot.car.mazda import ti_startup


@pytest.mark.parametrize("experience", (0, 32))
def test_ti_cold_start_uses_obd_and_sends_only_neutral_until_feedback(monkeypatch, tmp_path, experience):
  with monkeypatch.context() as configure:
    configure.setattr(Params, "get_bool", lambda _, param: param == "TorqueInterceptorEnabled")
    cp = CarInterface.get_params(CAR.MAZDA_CX5, gen_empty_fingerprint(), [], False, False, False)
  cp.alternativeExperience = experience
  cp.fingerprintSource = "fixed"
  assert qualified(cp)
  ci = CarInterface(cp)
  ci.init = Mock()
  params = Params(str(tmp_path))
  clock = 3_000_000_000
  monkeypatch.setattr(ti_startup.time, "clock_gettime_ns", lambda _: clock)

  message = messaging.new_message("pandaStates", 1, valid=True, logMonoTime=clock - 10_000_000)
  panda = message.pandaStates[0]
  panda.safetyModel = "elm327"
  panda.safetyParam = 1
  panda.ignitionCan = True

  class Messages(dict):
    def all_checks(self, names):
      return names == ["pandaStates"]

  sm = Messages(pandaStates=message.pandaStates)
  sm.seen = {"pandaStates": True}
  sm.logMonoTime = {"pandaStates": message.logMonoTime}
  card = SimpleNamespace(CP=cp, CI=ci, sm=sm, params=params, can_callbacks=(None, None),
                         ci_initialized=False, publish_sendcan=Mock())
  ci.can_parsers = {bus: SimpleNamespace(can_valid=True, last_nonempty_nanos=0) for bus in Bus}
  state = structs.CarState(standstill=True, canValid=False)
  card.mazda_ti_startup_pending = ti_startup.request(card)
  assert card.mazda_ti_startup_pending and params.get_bool("ObdMultiplexingEnabled")
  assert ti_startup.advance(card, state, initialized=False)
  assert not params.get_bool("ControlsReady")

  panda.safetyParam = 0
  assert ti_startup.advance(card, state, initialized=False)
  assert not params.get_bool("ControlsReady")
  ci.can_parsers[Bus.body].last_nonempty_nanos = clock - 10_000_000
  state.standstill = False
  assert ti_startup.advance(card, state, initialized=False)
  assert not params.get_bool("ControlsReady")
  state.standstill = True
  assert ti_startup.advance(card, state, initialized=False)
  assert params.get_bool("ControlsReady") and card.ci_initialized
  card.publish_sendcan.assert_not_called()

  panda.safetyModel = "mazda"
  panda.safetyParam = cp.safetyConfigs[0].safetyParam
  panda.alternativeExperience = experience
  assert ti_startup.advance(card, state, initialized=False)
  frames, = card.publish_sendcan.call_args.args
  assert card.publish_sendcan.call_args.kwargs == {"valid": False}
  (addr, data, bus), = frames
  assert addr == 0x249 and bus == 1
  assert int.from_bytes(data[:2], "big") & 0xFFF == 2048
  assert int.from_bytes(data[2:4], "big") & 0xFFF == 2048

  state.canValid = True
  assert ti_startup.advance(card, state, initialized=False)
  assert card.publish_sendcan.call_count == 2
  assert not ti_startup.advance(card, state, initialized=True)
  assert not card.mazda_ti_startup_pending
