#include "ti2_observation.h"
#include "safety.c"

void observe(int applied, bool fresh) {
  study_position = applied;
  study_fresh = fresh;
  study_reason = 0;
}

int reason(void) {
  return study_reason;
}

int reaches(int start, int target) {
  int end;
  return study_reaches(start, target, &end);
}
