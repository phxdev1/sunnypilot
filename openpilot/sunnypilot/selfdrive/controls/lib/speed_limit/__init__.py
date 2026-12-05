"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
LIMIT_ADAPT_ACC = -1.  # m/s^2 Ideal acceleration for the adapting (braking) phase when approaching speed limits.
# Canopy smooth speed limit changes (Mark, Dec 5): the set speed walks to a new limit instead of jumping, so
# ProPILOT never sees a big gap and never brakes hard. Down follows a gentle slowing curve that ends at the
# sign; up climbs after the sign. ~0.45 m/s^2 is about 1 mph a second.
LIMIT_RAMP_DOWN_ACC = -0.5  # m/s^2 slowing curve toward a lower limit ahead
LIMIT_RAMP_DOWN_SLEW = 0.7  # m/s^2 fastest the target may fall with no warning (backstop, a bit above the curve)
LIMIT_RAMP_UP_SLEW = 0.45   # m/s^2 fastest the target may rise
LIMIT_MAX_MAP_DATA_AGE = 10.  # s Maximum time to hold to map data, then consider it invalid inside limits controllers.
# Canopy: a limit the map has dropped is held this long, and while held it may keep the plan down
# but never push it up (drive 17, Nov 27: the 65 mph freeway limit plus Mark's +8 offset was still
# held on Dobson Rd after the exit, and the sync wound the set speed from 35 to 73 mph there).
SPEED_LIMIT_LOST_HOLD_S = 5.

# Speed Limit Assist constants
PCM_LONG_REQUIRED_MAX_SET_SPEED = {
  True: (33.3333, 36.1111),  # km/h, (120, 130)
  False: (31.2928, 35.7632),  # mph, (70, 80)
}

CONFIRM_SPEED_THRESHOLD = {
  True: 80,   # km/h
  False: 50,  # mph
}
