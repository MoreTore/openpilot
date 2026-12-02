#!/usr/bin/env python3
import math

from opendbc.can.parser import CANParser
from opendbc.car import structs
from opendbc.car.interfaces import RadarInterfaceBase
from opendbc.car.mazda.values import MazdaFlags

def get_radar_can_parser(CP):
  if not CP.flags & MazdaFlags.RADAR_INTERCEPTOR:
    return None

  messages = [(f"RADAR_TRACK_{addr}", 10) for addr in range(361,367)]
  return CANParser("mazda_radar", messages, 2)

class RadarInterface(RadarInterfaceBase):
  def __init__(self, CP):
    super().__init__(CP)

    self.radar_off_can = CP.radarUnavailable
    self.rcp = get_radar_can_parser(CP)

  def update(self, can_strings):
    if self.radar_off_can or (self.rcp is None):
      return super().update(None)
    vls = self.rcp.update(can_strings)
    return self._update(vls)

  def _update(self, updated_messages):
    ret = structs.RadarData()
    if self.rcp is None:
      return ret
    ret.errors.canError = not self.rcp.can_valid
    if ret.errors.canError:
      self.pts.clear()
      return ret

    for addr in range(0x361, 0x367):
      if addr not in updated_messages:
        continue
      msg = self.rcp.vl[addr]
      valid = msg["DIST_OBJ"] != 4095 and msg["ANG_OBJ"] != 2046 and msg["RELV_OBJ"] != -16
      if not valid:
        self.pts.pop(addr, None)
        continue
      if addr not in self.pts:
        self.pts[addr] = structs.RadarData.RadarPoint(trackId=self.track_id)
        self.track_id += 1
      azimuth = math.radians(msg["ANG_OBJ"] / 64)
      self.pts[addr].dRel = msg["DIST_OBJ"] / 16
      self.pts[addr].yRel = -math.sin(azimuth) * msg["DIST_OBJ"] / 16
      self.pts[addr].vRel = msg["RELV_OBJ"] / 16

    ret.points = list(self.pts.values())
    return ret
