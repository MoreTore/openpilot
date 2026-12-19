#ifndef SAFETY_MODES_MAZDA_INTERCEPTOR_H
#define SAFETY_MODES_MAZDA_INTERCEPTOR_H

// CAN msgs we care about
/********** GEN1 msgs **********/
#define TI_STEER_TORQUE     0x24AU
// Radar
#define MAZDA_CRZ_INFO      0x21BU
#define MAZDA_RADAR_361     0x361U
#define MAZDA_RADAR_362     0x362U
#define MAZDA_RADAR_363     0x363U
#define MAZDA_RADAR_364     0x364U
#define MAZDA_RADAR_365     0x365U
#define MAZDA_RADAR_366     0x366U
#define MAZDA_RADAR_499     0x499U
/************* GEN2 msgs *************/
#define MAZDA_2019_BRAKE          0x43FU  // main bus
#define MAZDA_2019_GAS            0x202U  // camera bus DBC: ENGINE_DATA
#define MAZDA_2019_CRUISE         0x44AU  // main bus. DBC: CRUISE_STATE
#define MAZDA_2019_SPEED          0x217U  // camera bus. DBC: SPEED
#define MAZDA_2019_STEER_TORQUE   0x24BU  // aux bus. DBC: TI_FEEDBACK
#define MAZDA_2019_CRZ_BTNS       0x9DU   // rx on main tx on camera. DBC: CRZ_BTNS
#define MAZDA_2019_ACC            0x220U  // main bus. DBC: ACC
#define MAZDA_TI_LKAS             0x249U
/************* GEN3 msgs *************/
#define MAZDA_2023_SPEED          0x215  // main bus. DBC: WHEEL_SPEEDS
#define MAZDA_2023_BRAKE          0x9F  // main bus. DBC: BRAKE_PEDAL
#define MAZDA_2023_ACC            0x21e  // main bus. DBC: ACC

// CAN bus numbers
#define MAZDA_AUX  1

// param flag masks
static const uint16_t MAZDA_FLAG_GEN1 = 1;
static const uint16_t MAZDA_FLAG_GEN2 = 2;
static const uint16_t MAZDA_FLAG_GEN3 = 4;
static const uint16_t MAZDA_FLAG_TORQUE_INTERCEPTOR = 8;
static const uint16_t MAZDA_FLAG_RADAR_INTERCEPTOR = 16;
static const uint16_t MAZDA_FLAG_NO_FSC = 32;
static const uint16_t MAZDA_FLAG_NO_MRCC = 64;
static const uint16_t MAZDA_FLAG_MANUAL_TRANSMISSION = 128;

static bool gen1 = false;
static bool gen2 = false;
static bool gen3 = false;
static bool torque_interceptor = false;
static bool radar_interceptor = false;
static bool no_mrcc = false;
static bool mazda_ti_ready = false;

static bool mazda_param_supported(uint16_t param) {
  return (param == 0U) || ((param & 0x1U) && ((param & ~0x79U) == 0U)) ||
         ((param & ~0x80U) == 2U) || ((param & ~0x80U) == 4U);
}

static void mazda_interceptor_cruise(bool available, bool engaged) {
  acc_main_on = available;
  mazda_aol_cruise(available, engaged);
  const bool was_allowed = controls_allowed;
  pcm_cruise_check(engaged);
  mazda_aol_engagement(engaged, !was_allowed && controls_allowed);
}

static void mazda_interceptor_rx(const CANPacket_t *msg) {
  if (GET_LEN(msg) != 8U) {
    return;
  }

  if (msg->bus == MAZDA_MAIN) {
    if (gen1) {
      mazda_aol_buttons(msg);
      if (msg->addr == MAZDA_ENGINE_DATA) {
        // sample speed: scale by 0.01 to get kph
        int speed = (msg->data[2] << 8) | msg->data[3];
        vehicle_moving = speed > 10; // moving when speed > 0.1 kph
      }

      if (msg->addr == MAZDA_STEER_TORQUE && !torque_interceptor) {
        int torque_driver_new = msg->data[0] - 127U;
        // update array of samples
        update_sample(&torque_driver, torque_driver_new);
      }

      // enter controls on rising edge of ACC, exit controls on ACC off
      if (msg->addr == MAZDA_CRZ_CTRL && !no_mrcc && !radar_interceptor) {
        mazda_interceptor_cruise(GET_BIT(msg, 17U), GET_BIT(msg, 3U));
      }

      if (msg->addr == MAZDA_ENGINE_DATA) {
        gas_pressed = (msg->data[4] || (msg->data[5] & 0xF0U));
      }

      if (msg->addr == MAZDA_PEDALS) {
        brake_pressed = (msg->data[0] & 0x10U);
        if (radar_interceptor || no_mrcc) {
          mazda_interceptor_cruise(GET_BIT(msg, 1U), GET_BIT(msg, 3U));
        }
      }
    }

    if (gen2) {
      if (msg->addr == MAZDA_2019_BRAKE) {
        brake_pressed = (msg->data[5] & 0x4U);
      }

      if (msg->addr == MAZDA_2019_CRUISE) {
        const unsigned int state = (msg->data[0] >> 4U) & 7U;
        mazda_interceptor_cruise(state >= 1U, state >= 2U);
      }
    }

    if (gen3) {
      if (msg->addr == MAZDA_2023_BRAKE) {
        brake_pressed = (msg->data[7] & 0x8U);
      }
      if (msg->addr == MAZDA_2023_SPEED) {
        int speed = ( (msg->data[0] << 8) | (msg->data[1]) ) - 10000; // Front Left Wheel Speed
        vehicle_moving = speed != 0;
      }
    }
  }

  if ((msg->bus == MAZDA_AUX)) {

    if (msg_matches(msg, TI_STEER_TORQUE, MAZDA_AUX) && gen1 && torque_interceptor) {
      int torque_driver_new = msg->data[0] - 127;
      update_sample(&torque_driver, torque_driver_new);
      const bool ramp_down = (msg->data[2] > 1U) && (msg->data[6] == 1U);
      mazda_ti_ready = (msg->data[3] == 3U) && (msg->data[4] == 0U) && (msg->data[5] == 0U) && !ramp_down;
      mazda_aol_steering_feedback(mazda_ti_ready);
    }

    if (msg->addr == MAZDA_2019_STEER_TORQUE && (gen2 || gen3)) {
      update_sample(&torque_driver, (int16_t)(msg->data[0] << 8 | msg->data[1]));
      // The TI2 owns its internal steering faults. Require fresh torque feedback in Panda.
      mazda_aol_steering_feedback(true);
    }

    if (msg->addr == MAZDA_2019_CRUISE && gen3) {
      const unsigned int state = (msg->data[0] >> 4U) & 7U;
      mazda_interceptor_cruise((state >= 2U) && (state <= 4U), (state == 3U) || (state == 4U));
    }
  }

  if ((msg->bus == MAZDA_CAM)) {
    if (gen2) {

      if (msg->addr == MAZDA_2019_GAS) {
        gas_pressed = (msg->data[4] || ((msg->data[5] & 0xC0U)));
      }

      if (msg->addr == MAZDA_2019_SPEED) {
        // sample speed: scale by 0.01 to get kph
        int speed = (msg->data[4] << 8) | (msg->data[5]);
        vehicle_moving = (speed > 10);  // moving when speed > 0.1 kph
      }
    }
    if (gen3) {
      if (msg->addr == MAZDA_2019_GAS) {
        gas_pressed = (msg->data[4] || (msg->data[5] & 0xC0U));
      }
    }
  }
}

#ifdef TI2_OBSERVATION_H
#include "opendbc/safety/tests/ti2_study.h"
#endif

#include "opendbc/safety/modes/mazda_ti2_rates.h"

static int mazda_ti2_build_limit(int last_torque) {
  const int magnitude = SAFETY_ABS(last_torque);
  int limit = 0;
  for (unsigned int i = 0U; i < sizeof(mazda_ti2_build_rates) / sizeof(mazda_ti2_build_rates[0]); i++) {
    if (magnitude <= mazda_ti2_build_rates[i].last) {
      limit = 10 * mazda_ti2_build_rates[i].up;
      break;
    }
  }
  return limit;
}

static bool mazda_interceptor_tx(const CANPacket_t *msg) {
  const TorqueSteeringLimits stock_limits = {
    .max_torque = 800, .max_rate_up = 10, .max_rate_down = 25, .max_rt_delta = 300,
    .driver_torque_multiplier = 1, .driver_torque_allowance = 15, .type = TorqueDriverLimited,
  };
  const TorqueSteeringLimits ti_limits = {
    .max_torque = 600, .max_rate_up = 6, .max_rate_down = 15, .max_rt_delta = 225,
    .driver_torque_multiplier = 1, .driver_torque_allowance = 15, .type = TorqueDriverLimited,
  };
  const TorqueSteeringLimits ti2_limits = {
    .max_torque = 8000,
#ifdef TI2_OBSERVATION_H
    .max_rate_up = study_build_bound(),
#else
    .max_rate_up = mazda_ti2_build_limit(desired_torque_last),
#endif
    .max_rate_down = 80, .max_rt_delta = 1688,
    .driver_torque_multiplier = 1, .driver_torque_allowance = 1400, .type = TorqueDriverLimited,
  };

  bool tx = true;
  if (msg_matches(msg, MAZDA_LKAS, MAZDA_MAIN)) {
    const int desired = ((int)(msg->data[0] & 0xFU) << 8) + msg->data[1] - 2048;
    tx = torque_interceptor ? desired == 0 : !steer_torque_cmd_checks(desired, -1, stock_limits);
  } else if (msg_matches(msg, MAZDA_TI_LKAS, MAZDA_AUX)) {
    if (gen1) {
      const int desired = ((int)(msg->data[0] & 0xFU) << 8) + msg->data[1] - 2048;
      const int redundant = ((int)(msg->data[2] & 0xFU) << 8) + msg->data[3] - 2048;
      tx = (desired == redundant) && (desired == 0 || mazda_ti_ready) &&
           !steer_torque_cmd_checks(desired, -1, ti_limits);
    } else {
      const int desired = (int16_t)((msg->data[0] << 8) | msg->data[1]);
#ifdef TI2_OBSERVATION_H
      if (gen2) {
        tx = study_tx(desired, ti2_limits);
      } else
#endif
      {
        tx = !steer_torque_cmd_checks(desired, -1, ti2_limits);
      }
    }
  } else if (msg_matches(msg, MAZDA_CRZ_BTNS, MAZDA_MAIN)) {
    tx = controls_allowed || msg->data[0] == 0x1U;
  } else if (msg_matches(msg, MAZDA_2019_ACC, MAZDA_CAM)) {
    const int raw = ((int)(msg->data[2] & 0x1U) << 11) | (msg->data[3] << 3) | (msg->data[4] >> 5);
    const LongitudinalLimits limits = {.min_accel = 1300, .max_accel = 2400, .inactive_accel = 2000};
    const bool hold_or_resume = (msg->data[6] & 0x42U) != 0U;
    tx = !longitudinal_accel_checks(raw, limits) && (!hold_or_resume || get_longitudinal_allowed());
  } else if (msg_matches(msg, MAZDA_CRZ_CTRL, MAZDA_MAIN)) {
    const bool active = ((msg->data[0] & 0x8U) != 0U) || ((msg->data[6] & 0x10U) != 0U);
    tx = !active || get_longitudinal_allowed();
  } else if (msg_matches(msg, MAZDA_CRZ_INFO, MAZDA_MAIN)) {
    const int raw = ((int)(msg->data[2] & 0x3U) << 11) | (msg->data[3] << 3) | (msg->data[4] >> 5);
    const LongitudinalLimits limits = {.min_accel = -1000, .max_accel = 1000, .inactive_accel = 0};
    const bool active = (msg->data[4] & 0x2U) != 0U;
    tx = !longitudinal_accel_checks(raw - 4096, limits) && (!active || get_longitudinal_allowed());
  }
  return tx;
}

static safety_config mazda_interceptor_init(uint16_t param) {
  static const CanMsg MAZDA_TX_MSGS[] = {{MAZDA_LKAS, 0, 8, .check_relay = true}, {MAZDA_CRZ_BTNS, 0, 8, .check_relay = false}, {MAZDA_LKAS_HUD, 0, 8, .check_relay = true}};
  static const CanMsg MAZDA_TI_TX_MSGS[] = {{MAZDA_LKAS, 0, 8, .check_relay = true}, {MAZDA_TI_LKAS, 1, 8, .check_relay = false}, {MAZDA_CRZ_BTNS, 0, 8, .check_relay = false}, {MAZDA_LKAS_HUD, 0, 8, .check_relay = true}};
  static const CanMsg MAZDA_RI_TX_MSGS[] = {{MAZDA_LKAS, 0, 8, .check_relay = true}, {MAZDA_CRZ_BTNS, 0, 8, .check_relay = false}, {MAZDA_LKAS_HUD, 0, 8, .check_relay = true},
                                    {MAZDA_CRZ_CTRL, 0, 8, .check_relay = true}, {MAZDA_CRZ_INFO, 0, 8, .check_relay = true}, {MAZDA_RADAR_361, 0, 8, .check_relay = true}, {MAZDA_RADAR_362, 0, 8, .check_relay = true},
                                    {MAZDA_RADAR_363, 0, 8, .check_relay = true}, {MAZDA_RADAR_364, 0, 8, .check_relay = true}, {MAZDA_RADAR_365, 0, 8, .check_relay = true}, {MAZDA_RADAR_366, 0, 8, .check_relay = true},
                                    {MAZDA_RADAR_499, 0, 8, .check_relay = true}};
  static const CanMsg MAZDA_TI_RI_TX_MSGS[] = {{MAZDA_LKAS, 0, 8, .check_relay = true}, {MAZDA_TI_LKAS, 1, 8, .check_relay = false}, {MAZDA_CRZ_BTNS, 0, 8, .check_relay = false}, {MAZDA_LKAS_HUD, 0, 8, .check_relay = true},
                                  {MAZDA_CRZ_CTRL, 0, 8, .check_relay = true}, {MAZDA_CRZ_INFO, 0, 8, .check_relay = true}, {MAZDA_RADAR_361, 0, 8, .check_relay = true}, {MAZDA_RADAR_362, 0, 8, .check_relay = true},
                                  {MAZDA_RADAR_363, 0, 8, .check_relay = true}, {MAZDA_RADAR_364, 0, 8, .check_relay = true}, {MAZDA_RADAR_365, 0, 8, .check_relay = true}, {MAZDA_RADAR_366, 0, 8, .check_relay = true},
                                  {MAZDA_RADAR_499, 0, 8, .check_relay = true}};

  static const CanMsg MAZDA_2019_TX_MSGS[] = {{MAZDA_TI_LKAS, 1, 8, .check_relay = false}, {MAZDA_2019_ACC, 2, 8, .check_relay = true}};

  static const CanMsg MAZDA_2023_TX_MSGS[] = {{MAZDA_TI_LKAS, 1, 8, .check_relay = false}};

  static const RxCheck mazda_rx_checks[] = {
    {.msg = {{MAZDA_CRZ_CTRL,     0, 8, 50U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{MAZDA_CRZ_BTNS,     0, 8, 10U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{MAZDA_STEER_TORQUE, 0, 8, 83U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{MAZDA_ENGINE_DATA,  0, 8, 100U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{MAZDA_PEDALS,       0, 8, 50U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},
  };
  static const RxCheck mazda_ti_rx_checks[] = {
    {.msg = {{MAZDA_CRZ_CTRL,     0, 8, 50U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{MAZDA_CRZ_BTNS,     0, 8, 10U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{MAZDA_STEER_TORQUE, 0, 8, 83U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{MAZDA_ENGINE_DATA,  0, 8, 100U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{MAZDA_PEDALS,       0, 8, 50U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{TI_STEER_TORQUE,    1, 8, 50U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},

  };
  static const RxCheck mazda_2019_rx_checks[] = {
    {.msg = {{MAZDA_2019_BRAKE,         0, 8, 20U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{MAZDA_2019_GAS,           2, 8, 100U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{MAZDA_2019_CRUISE,        0, 8, 10U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{MAZDA_2019_SPEED,         2, 8, 30U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{MAZDA_2019_STEER_TORQUE,  1, 8, 50U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},
  };

  static const RxCheck mazda_2023_rx_checks[] = {
    // The brake frame runs at 5 Hz. Use the safety floor for a bounded 1 s RX timeout.
    {.msg = {{MAZDA_2023_BRAKE,         0, 8, 10U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{MAZDA_2019_GAS,           2, 8, 100U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{MAZDA_2019_CRUISE,        1, 8, 10U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{MAZDA_2023_SPEED,         0, 8, 30U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},
    {.msg = {{MAZDA_2019_STEER_TORQUE,  1, 8, 50U, .ignore_checksum = true, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},
};

  mazda_ti_ready = false;
#ifdef TI2_OBSERVATION_H
  study_fresh = false;
#endif

  gen1 = GET_FLAG(param, MAZDA_FLAG_GEN1);
  gen2 = GET_FLAG(param, MAZDA_FLAG_GEN2);
  gen3 = GET_FLAG(param, MAZDA_FLAG_GEN3);
  radar_interceptor = GET_FLAG(param, MAZDA_FLAG_RADAR_INTERCEPTOR);
  torque_interceptor = GET_FLAG(param, MAZDA_FLAG_TORQUE_INTERCEPTOR);
  no_mrcc = GET_FLAG(param, MAZDA_FLAG_NO_MRCC);

  if (!mazda_param_supported(param)) {
    return (safety_config){0};
  }

  mazda_aol_interceptor = true;
  mazda_aol_interceptor_long = gen2 || radar_interceptor;
  mazda_aol_ti1 = gen1 && torque_interceptor;
  mazda_aol_ti2 = gen2 || gen3;
  mazda_aol_manual = GET_FLAG(param, MAZDA_FLAG_MANUAL_TRANSMISSION);
  if (mazda_aol_ti1 || mazda_aol_ti2 || GET_FLAG(param, MAZDA_FLAG_NO_FSC)) {
    mazda_aol_required_sources = 7U;  // Cruise, gear, and steering feedback.
  }

  safety_config ret = BUILD_SAFETY_CFG(mazda_rx_checks, MAZDA_TX_MSGS);

  if (gen1) {
    SET_RX_CHECKS(mazda_rx_checks, ret);
    if (radar_interceptor && torque_interceptor) {
      SET_RX_CHECKS(mazda_ti_rx_checks, ret);
      SET_TX_MSGS(MAZDA_TI_RI_TX_MSGS, ret);
    } else if (radar_interceptor) {
      SET_TX_MSGS(MAZDA_RI_TX_MSGS, ret);
    } else if (torque_interceptor) {
      SET_RX_CHECKS(mazda_ti_rx_checks, ret);
      SET_TX_MSGS(MAZDA_TI_TX_MSGS, ret);
    } else {
      SET_TX_MSGS(MAZDA_TX_MSGS, ret);
    }
  }

  if (gen1 && (radar_interceptor || no_mrcc)) {
    // These configurations use the cruise status in PEDALS rather than CRZ_CTRL.
    ret.rx_checks++;
    ret.rx_checks_len--;
  }

  if (gen2) {
    ret = BUILD_SAFETY_CFG(mazda_2019_rx_checks, MAZDA_2019_TX_MSGS);
  }
  if (gen3) {
    ret = BUILD_SAFETY_CFG(mazda_2023_rx_checks, MAZDA_2023_TX_MSGS);
  }

  return ret;
}

#endif
