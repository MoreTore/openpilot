#pragma once

static bool mazda_aol_enabled = false;
static bool mazda_aol_interceptor = false;
static bool mazda_aol_interceptor_long = false;
static bool mazda_aol_ti2 = false;
static bool mazda_aol_ti1 = false;
static bool mazda_aol_manual = false;
static uint8_t mazda_aol_required_sources = 15U;
static bool mazda_aol_startup_pending = true;
static bool mazda_aol_token = false;
static bool mazda_aol_neutral = false;
static bool mazda_aol_buttons_neutral = false;
static bool mazda_aol_cruise_neutral = false;
static bool mazda_aol_pending = false;
static bool mazda_aol_session = false;
static uint32_t mazda_aol_grant_ts = 0U;
static bool mazda_aol_requested = false;
static bool mazda_aol_owned = false;
static uint8_t mazda_aol_seen = 0U;
static uint8_t mazda_aol_sources = 0U;
static uint32_t mazda_aol_main_ts = 0U;
static uint32_t mazda_aol_gear_ts = 0U;
static uint32_t mazda_aol_eps_ts = 0U;
static uint32_t mazda_aol_cam_ts = 0U;
static uint32_t mazda_aol_accepted_ts = 0U;

static void mazda_aol_clear(void) {
  mazda_aol_token = false;
  mazda_aol_pending = false;
  mazda_aol_session = false;
  mazda_aol_neutral = false;
  mazda_aol_buttons_neutral = false;
  mazda_aol_cruise_neutral = false;
  mazda_aol_owned = false;
}

static void mazda_aol_reset(void) {
  mazda_aol_clear();
  mazda_aol_enabled = false;
  mazda_aol_interceptor = false;
  mazda_aol_interceptor_long = false;
  mazda_aol_ti2 = false;
  mazda_aol_ti1 = false;
  mazda_aol_manual = false;
  mazda_aol_required_sources = 15U;
  mazda_aol_startup_pending = true;
  mazda_aol_requested = false;
  mazda_aol_seen = 0U;
  mazda_aol_sources = 0U;
  mazda_aol_main_ts = 0U;
  mazda_aol_gear_ts = 0U;
  mazda_aol_eps_ts = 0U;
  mazda_aol_cam_ts = 0U;
  mazda_aol_accepted_ts = 0U;
  mazda_aol_grant_ts = 0U;
}

static bool mazda_aol_current(void) {
  const uint32_t now = microsecond_timer_get();
  return ((mazda_aol_seen & mazda_aol_required_sources) == mazda_aol_required_sources) &&
    (safety_get_ts_elapsed(now, mazda_aol_main_ts) <= 300000U) &&
    (safety_get_ts_elapsed(now, mazda_aol_gear_ts) <= 300000U) &&
    (safety_get_ts_elapsed(now, mazda_aol_eps_ts) <= 300000U) &&
    (((mazda_aol_required_sources & 8U) == 0U) || (safety_get_ts_elapsed(now, mazda_aol_cam_ts) <= 300000U));
}

static void mazda_aol_request(uint8_t mask) {
  mazda_aol_requested |= mask != 0U;
}

// A physical grant may arrive before pandad's engaged heartbeat. It remains
// output-ineligible until a current host request from after this grant joins it.
static void mazda_aol_grant(void) {
  mazda_aol_startup_pending = false;
  mazda_aol_token = true;
  mazda_aol_pending = !heartbeat_engaged;
  mazda_aol_session = heartbeat_engaged;
  mazda_aol_grant_ts = microsecond_timer_get();
}

static uint8_t mazda_aol_request_mask(void) {
  uint8_t request = 0U;
  const uint32_t now = microsecond_timer_get();
  const uint32_t grant_age = safety_get_ts_elapsed(now, mazda_aol_grant_ts);
  const bool pending_expired = mazda_aol_pending && (grant_age > AOL_HOST_REQUEST_TIMEOUT_US);
  const bool expired = mazda_aol_requested &&
    (safety_get_ts_elapsed(now, aol_host_request_ts) > AOL_HOST_REQUEST_TIMEOUT_US);
  if (relay_malfunction || expired || pending_expired || safety_rx_checks_invalid ||
      (mazda_aol_session && !heartbeat_engaged) || !aol_rx_healthy() || !mazda_aol_current()) {
    mazda_aol_clear();
  } else if (!mazda_aol_startup_pending && heartbeat_engaged && aol_rx_healthy() && mazda_aol_current()) {
    // Equal microsecond stamps cannot prove request-after-grant ordering.
    // Wait for a strictly later request; the original grant deadline stays fixed.
    const bool pending_ack = !mazda_aol_pending || ((aol_host_axis_mask != 0U) &&
      (safety_get_ts_elapsed(now, aol_host_request_ts) < grant_age));
    if (pending_ack) {
      mazda_aol_pending = false;
      mazda_aol_session = true;
      request = aol_host_axis_mask;
    }
  } else {
  }
  return request;
}

static bool mazda_aol_lateral_ready(void) {
  return (vehicle_moving || mazda_aol_ti1 || mazda_aol_ti2) && (mazda_aol_sources == 1U);
}

static uint8_t mazda_aol_permission(void) {
  const uint8_t request = mazda_aol_request_mask();
  uint8_t permission = 0U;
  if (acc_main_on) {
    if (mazda_aol_lateral_ready() && (controls_allowed || mazda_aol_token)) {
      permission = request & 1U;
    }
    const bool long_ready = mazda_aol_interceptor ?
      (mazda_aol_interceptor_long && ((mazda_aol_sources & 1U) != 0U)) : mazda_aol_lateral_ready();
    if (controls_allowed && long_ready) {
      permission |= request & 2U;
    }
  }
  return permission;
}

static void mazda_aol_optional_rx(const CANPacket_t *msg) {
  if (mazda_aol_enabled) {
    const uint32_t now = microsecond_timer_get();
    if (mazda_aol_ti2 && msg_matches(msg, mazda_aol_manual ? 0x219U : 0x228U, 2U, 8U)) {
      const unsigned int gear = msg->data[4];
      const unsigned int automatic_gear = (gear >> 1U) & 15U;
      const bool drive = mazda_aol_manual ? ((gear & 3U) == 1U) : ((automatic_gear >= 1U) && (automatic_gear <= 6U));
      mazda_aol_seen |= 2U;
      mazda_aol_gear_ts = now;
      mazda_aol_sources = (mazda_aol_sources & 6U) | (drive ? 1U : 0U);
    } else if (!mazda_aol_ti2 && msg_matches(msg, 0x228U, 0U, 8U)) {
      mazda_aol_seen |= 2U;
      mazda_aol_gear_ts = now;
      mazda_aol_sources = (mazda_aol_sources & 6U) | (((msg->data[0] & 7U) == 4U) ? 1U : 0U);
    } else if (!mazda_aol_ti1 && !mazda_aol_ti2 && msg_matches(msg, 0x241U, 0U, 8U)) {
      mazda_aol_seen |= 4U;
      mazda_aol_eps_ts = now;
      mazda_aol_sources = (mazda_aol_sources & 5U) | (GET_BIT(msg, 50U) ? 2U : 0U);
    } else if (((mazda_aol_required_sources & 8U) != 0U) && msg_matches(msg, 0x243U, 2U, 8U)) {
      mazda_aol_seen |= 8U;
      mazda_aol_cam_ts = now;
      mazda_aol_sources = (mazda_aol_sources & 3U) | (GET_BIT(msg, 16U) ? 4U : 0U);
      if ((mazda_aol_sources & 4U) != 0U) {
        mazda_aol_clear();
        mazda_aol_startup_pending = false;
      }
    } else {
    }
  }
}

static void mazda_aol_steering_feedback(bool ready) {
  if (mazda_aol_enabled) {
    mazda_aol_seen |= 4U;
    mazda_aol_eps_ts = microsecond_timer_get();
    mazda_aol_sources = (mazda_aol_sources & 5U) | (ready ? 0U : 2U);
  }
}

static void mazda_aol_cruise(bool available, bool engaged) {
  if (mazda_aol_enabled) {
    mazda_aol_seen |= 1U;
    mazda_aol_main_ts = microsecond_timer_get();
    acc_main_on = available;
    if ((mazda_aol_session && !heartbeat_engaged) || !aol_rx_healthy() || !mazda_aol_current() || safety_rx_checks_invalid || ((mazda_aol_sources & 4U) != 0U)) {
      mazda_aol_clear();
    } else if (!acc_main_on) {
      mazda_aol_clear();
      // A TI2 can report OFF while the rest of its CAN inputs are coming up.
      // Keep the one-time startup path until it observes an engagement or grants LAT.
      if (!mazda_aol_ti2) {
        mazda_aol_startup_pending = false;
      }
      mazda_aol_neutral = true;
    } else if (mazda_aol_startup_pending && engaged) {
      mazda_aol_startup_pending = false;
    } else if (mazda_aol_startup_pending && mazda_aol_lateral_ready() && !brake_pressed && !gas_pressed &&
               (!mazda_aol_ti2 || !mazda_aol_neutral) &&
               ((aol_host_axis_mask & 1U) != 0U) &&
               (safety_get_ts_elapsed(microsecond_timer_get(), aol_host_request_ts) <= AOL_HOST_REQUEST_TIMEOUT_US)) {
      // Dom follows fresh MAIN at boot. Wait through physical restrictions,
      // then require a strictly later host ACK within the original deadline.
      mazda_aol_startup_pending = false;
      mazda_aol_grant();
      mazda_aol_pending = true;
      mazda_aol_session = false;
    } else if (mazda_aol_neutral) {
      mazda_aol_grant();
      mazda_aol_neutral = false;
    } else {
    }
  }
}

static void mazda_aol_buttons(const CANPacket_t *msg) {
  if (mazda_aol_enabled && msg_matches(msg, 0x9DU, 0U, 8U)) {
    // Mapped Cancel can request LAT only after the same fresh physical edge
    // and current host acknowledgment used by the other cruise buttons.
    const bool press = (msg->data[0] & 0x35U) != 0U;
    if ((mazda_aol_session && !heartbeat_engaged) || !aol_rx_healthy() || !mazda_aol_current() || safety_rx_checks_invalid || ((mazda_aol_sources & 4U) != 0U)) {
      mazda_aol_clear();
    } else if (!press) {
      mazda_aol_buttons_neutral = true;
    } else if (mazda_aol_buttons_neutral && acc_main_on) {
      mazda_aol_grant();
      mazda_aol_buttons_neutral = false;
    } else {
    }
  }
}

// Observe the ordinary receiver's accepted cruise edge, not a host assertion.
// A healthy inactive observation is required; startup-active and held-active
// packets cannot create or restore an independent token after a disarming fault.
static void mazda_aol_engagement(bool cruise_engaged, bool normal_engagement) {
  if (mazda_aol_enabled) {
    const bool request_current = !mazda_aol_requested ||
      (safety_get_ts_elapsed(microsecond_timer_get(), aol_host_request_ts) <= AOL_HOST_REQUEST_TIMEOUT_US);
    const bool healthy = !(mazda_aol_session && !heartbeat_engaged) && acc_main_on && (mazda_aol_sources == 1U) &&
      !brake_pressed && !gas_pressed && !relay_malfunction && !safety_rx_checks_invalid &&
      request_current && aol_rx_healthy() && mazda_aol_current();
    if (!healthy) {
      mazda_aol_cruise_neutral = false;
    } else if (!cruise_engaged) {
      mazda_aol_cruise_neutral = true;
    } else {
      if (normal_engagement && mazda_aol_cruise_neutral) {
        mazda_aol_grant();
      }
      mazda_aol_cruise_neutral = false;
    }
  }
}

static void mazda_aol_tx_commit(const CANPacket_t *msg, bool accepted) {
  if (mazda_aol_enabled && !mazda_aol_interceptor && msg_matches(msg, 0x243U, 0U, 8U)) {
    const unsigned int raw_torque = ((msg->data[0] & 15U) << 8U) | msg->data[1];
    const int torque = (int)raw_torque - 2048;
    mazda_aol_owned = accepted && (torque != 0) && ((mazda_aol_permission() & 1U) != 0U);
    mazda_aol_accepted_ts = microsecond_timer_get();
  }
}

static bool mazda_aol_fwd(int bus, int addr) {
  return mazda_aol_enabled && (bus == 2) && ((addr == 0x243) || (addr == 0x440)) &&
    mazda_aol_owned && ((mazda_aol_permission() & 1U) != 0U) &&
    (safety_get_ts_elapsed(microsecond_timer_get(), mazda_aol_accepted_ts) <= AOL_HOST_REQUEST_TIMEOUT_US);
}
