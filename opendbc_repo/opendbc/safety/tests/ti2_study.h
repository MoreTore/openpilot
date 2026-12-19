// Included only by the x86-64 safety test build.
#include "opendbc/safety/tests/ti2_rates.h"


// Unlike the controller, advance toward the proposed command and test reachability.
static bool study_reaches(int start, int target, int *end) {
  if ((start < -8000) || (start > 8000) || (target < -8000) || (target > 8000)) {
    return false;
  }
  int x = start;
  for (int tick = 0; tick < 10; tick++) {
    const int32_t mag = (x < 0) ? -(int32_t)x : (int32_t)x;
    unsigned int i = 0U;
    while (mag > ti2_rows[i].last) {
      i++;
    }
    const int build = ti2_rows[i].build;
    const int release = ti2_rows[i].release;
    const int lo = (x > 0) ? SAFETY_MAX(x - release, -build) : x - build;
    const int hi = (x < 0) ? SAFETY_MIN(x + release, build) : x + build;
    x = SAFETY_CLAMP(target, lo, hi);
  }
  *end = x;
  return x == target;
}

// Preserve the shared driver's mandatory reduction from the last command.
// The nominal build bound is derived independently from the two reachable edges.
static int study_build_bound(void) {
  int low = 0;
  int high = 0;
  if (!gen2 || !study_fresh) {
    return 40;
  }
  (void)study_reaches(study_position, -8000, &low);
  (void)study_reaches(study_position, 8000, &high);
  return SAFETY_MAX(0, SAFETY_MAX(high - SAFETY_MAX(0, desired_torque_last),
                                  SAFETY_MIN(0, desired_torque_last) - low));
}

static bool study_tx(int desired, const TorqueSteeringLimits limits) {
  int end = 0;
  const bool allowed = lateral_controls_allowed();
  const bool fresh = study_fresh;
  study_fresh = false;
  study_reason = 0;
  if (allowed && fresh && !study_reaches(study_position, desired, &end)) {
    study_reason = 1;  // rate or invalid state
    return false;
  }
  if (allowed && !fresh && (desired != 0)) {
    study_reason = 2;  // no increase without trusted feedback
    return false;
  }
  // Record inputs before the shared checker updates its history.
  const bool rt = rt_torque_rate_limit_check(desired, rt_torque_last, limits.max_rt_delta);
  const bool pass = !steer_torque_cmd_checks(desired, -1, limits);
  if (!pass) {
    study_reason = !allowed ? 3 : (rt ? 4 : 5);
  }
  return pass;
}
