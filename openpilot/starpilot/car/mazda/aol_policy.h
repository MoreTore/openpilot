#pragma once

#include "selfdrive/pandad/aol_protocol.h"

inline bool mazda_aol_param(uint16_t param) {
  return (param == 0U) || ((param & 0x1U) && ((param & ~0x79U) == 0U) && (!(param & 0x20U) || (param & 0x8U))) ||
         ((param & ~0x80U) == 2U) || ((param & ~0x80U) == 4U);
}

inline constexpr AolSafetyProfile MAZDA_AOL_PROFILE{13U, mazda_aol_param, true};
