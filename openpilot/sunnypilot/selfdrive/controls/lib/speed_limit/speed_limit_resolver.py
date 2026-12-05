"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import time

import openpilot.cereal.messaging as messaging
from openpilot.cereal import custom
from openpilot.common.constants import CV
from openpilot.common.gps import get_gps_location_service
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD, get_sanitize_int_param
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit import LIMIT_MAX_MAP_DATA_AGE, LIMIT_RAMP_DOWN_ACC, \
  SPEED_LIMIT_LOST_HOLD_S
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.common import Policy, OffsetType
from openpilot.sunnypilot.canopy.speed_offsets import LearnedSpeedOffsets
from openpilot.sunnypilot.canopy.merge_up import MergeUp, plan_max_curvature
from openpilot.sunnypilot.canopy.ramp_meter import RampMeterHold
from openpilot.sunnypilot.canopy import green_wave

SpeedLimitSource = custom.LongitudinalPlanSP.SpeedLimit.Source

CRUISE_LAG_S = 3.  # s, button press to ProPILOT actually slowing


def _msg_age(sm, service: str) -> float:
  """Seconds since a service last arrived, on the monotonic clock. 0 when the SubMaster can't say."""
  try:
    mono = sm.logMonoTime[service]
  except (AttributeError, KeyError):
    return 0.
  if not mono:
    return float("inf")
  return max(0., time.monotonic() - mono * 1e-9)

ALL_SOURCES = tuple(SpeedLimitSource.schema.enumerants.values())


class SpeedLimitResolver:
  limit_solutions: dict[custom.LongitudinalPlanSP.SpeedLimit.Source, float]
  distance_solutions: dict[custom.LongitudinalPlanSP.SpeedLimit.Source, float]
  v_ego: float
  speed_limit: float
  speed_limit_last: float
  speed_limit_final: float
  speed_limit_final_last: float
  distance: float
  source: custom.LongitudinalPlanSP.SpeedLimit.Source
  speed_limit_offset: float

  def __init__(self):
    self.params = Params()
    self.frame = -1

    self._gps_location_service = get_gps_location_service(self.params)
    self.limit_solutions = {}  # Store for speed limit solutions from different sources
    self.distance_solutions = {}  # Store for distance to current speed limit start for different sources

    self.policy = self.params.get("SpeedLimitPolicy", return_default=True)
    self.policy = get_sanitize_int_param(
      "SpeedLimitPolicy",
      Policy.min().value,
      Policy.max().value,
      self.params
    )
    self._policy_to_sources_map = {
      Policy.car_state_only: [SpeedLimitSource.car],
      Policy.map_data_only: [SpeedLimitSource.map],
      Policy.car_state_priority: [SpeedLimitSource.car, SpeedLimitSource.map],
      Policy.map_data_priority: [SpeedLimitSource.map, SpeedLimitSource.car],
      Policy.combined: [SpeedLimitSource.car, SpeedLimitSource.map],
    }
    self.source = SpeedLimitSource.none
    for source in ALL_SOURCES:
      self._reset_limit_sources(source)

    self.is_metric = self.params.get_bool("IsMetric")
    self.offset_type = get_sanitize_int_param(
      "SpeedLimitOffsetType",
      OffsetType.min().value,
      OffsetType.max().value,
      self.params
    )
    self.offset_value = self.params.get("SpeedLimitValueOffset", return_default=True)
    # Canopy: per-limit offsets learned from Mark's drives (Forge writes the file after each drive)
    self.learned_offsets = LearnedSpeedOffsets()
    self.learned_offsets.refresh()
    self.merge_up = MergeUp()
    self.ramp_meter = RampMeterHold()
    self._ramp_hold_limit = None

    self.speed_limit = 0.
    self.speed_limit_last = 0.
    self.speed_limit_final = 0.
    self.speed_limit_final_last = 0.
    self.speed_limit_offset = 0.
    self.wave_mph = 0.
    self._last_valid_mono = 0.

  def update_speed_limit_states(self) -> None:
    self.speed_limit_final = self.speed_limit + self.speed_limit_offset

    if self.speed_limit > 0.:
      self.speed_limit_last = self.speed_limit
      self.speed_limit_final_last = self.speed_limit_final
      self._last_valid_mono = time.monotonic()

  @property
  def speed_limit_valid(self) -> bool:
    return self.speed_limit > 0.

  @property
  def speed_limit_last_valid(self) -> bool:
    # Canopy: the last limit only outlives the map by SPEED_LIMIT_LOST_HOLD_S. Upstream held it for the
    # rest of the drive, so a freeway limit stayed the plan's target on the surface streets after the exit.
    if self.speed_limit_last <= 0. or self._last_valid_mono <= 0.:
      return False
    return time.monotonic() - self._last_valid_mono <= SPEED_LIMIT_LOST_HOLD_S

  def update_params(self):
    if self.frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self.policy = self.params.get("SpeedLimitPolicy", return_default=True)
      self.is_metric = self.params.get_bool("IsMetric")
      self.offset_type = self.params.get("SpeedLimitOffsetType", return_default=True)
      self.offset_value = self.params.get("SpeedLimitValueOffset", return_default=True)
      self.learned_offsets.refresh()
      self.ramp_meter.meters.refresh()

  def _get_speed_limit_offset(self) -> float:
    limit_mph = self.speed_limit * CV.MS_TO_MPH
    if not self.is_metric and self.learned_offsets.has(limit_mph):
      return float(self.learned_offsets.offset_mph(limit_mph) * CV.MPH_TO_MS)

    if self.offset_type == OffsetType.off:
      return 0
    elif self.offset_type == OffsetType.fixed:
      return float(self.offset_value * (CV.KPH_TO_MS if self.is_metric else CV.MPH_TO_MS))
    elif self.offset_type == OffsetType.percentage:
      return float(self.offset_value * 0.01 * self.speed_limit)
    else:
      raise NotImplementedError("Offset not supported")

  def _reset_limit_sources(self, source: custom.LongitudinalPlanSP.SpeedLimit.Source) -> None:
    self.limit_solutions[source] = 0.
    self.distance_solutions[source] = 0.

  def _get_from_car_state(self, sm: messaging.SubMaster) -> None:
    self._reset_limit_sources(SpeedLimitSource.car)
    self.limit_solutions[SpeedLimitSource.car] = sm['carStateSP'].speedLimit
    self.distance_solutions[SpeedLimitSource.car] = 0.

  def _get_from_map_data(self, sm: messaging.SubMaster) -> None:
    self._reset_limit_sources(SpeedLimitSource.map)
    self._process_map_data(sm)

  def _process_map_data(self, sm: messaging.SubMaster) -> None:
    map_data = sm['liveMapDataSP']

    # Canopy: age the fix on the monotonic clock. The stock check subtracted GPS wall time from
    # monotonic time, which is always negative, so stale map data was never dropped.
    gps_fix_age = _msg_age(sm, self._gps_location_service)
    if gps_fix_age > LIMIT_MAX_MAP_DATA_AGE:
      return

    speed_limit = map_data.speedLimit if map_data.speedLimitValid else 0.
    next_speed_limit = map_data.speedLimitAhead if map_data.speedLimitAheadValid else 0.

    self._calculate_map_data_limits(sm, speed_limit, next_speed_limit)

  def _calculate_map_data_limits(self, sm: messaging.SubMaster, speed_limit: float, next_speed_limit: float) -> None:
    map_data = sm['liveMapDataSP']

    # Canopy slow before the sign: how far we have rolled since mapd published its distance,
    # both ends on the monotonic clock. The stock version mixed monotonic with GPS wall time,
    # so the distance came out huge and the early slowdown never fired.
    distance_since_fix = self.v_ego * min(_msg_age(sm, 'liveMapDataSP'), LIMIT_MAX_MAP_DATA_AGE)
    distance_to_speed_limit_ahead = max(0., map_data.speedLimitAheadDistance - distance_since_fix)

    self.limit_solutions[SpeedLimitSource.map] = speed_limit
    self.distance_solutions[SpeedLimitSource.map] = 0.

    if 0. < next_speed_limit < self.v_ego:
      # Canopy: hand the lower limit over early enough for the gentle slowing curve the assist walks
      # down (LIMIT_RAMP_DOWN_ACC), not the old -1 m/s^2 step.
      adapt_time = (next_speed_limit - self.v_ego) / LIMIT_RAMP_DOWN_ACC
      # ProPILOT follows the cruise buttons a few seconds late, so start that much earlier.
      adapt_distance = self.v_ego * (adapt_time + CRUISE_LAG_S) + 0.5 * LIMIT_RAMP_DOWN_ACC * adapt_time ** 2

      if distance_to_speed_limit_ahead <= adapt_distance:
        self.limit_solutions[SpeedLimitSource.map] = next_speed_limit
        self.distance_solutions[SpeedLimitSource.map] = distance_to_speed_limit_ahead

    # Canopy merge up: on an on-ramp, go for the freeway's limit now instead of after the merge.
    # Uses mapd's raw distance: merge up only wants to know the ramp is near.
    try:
      model = sm['modelV2']
    except KeyError:  # the mapd debug tool runs the resolver without the model
      model = None
    merging_up = self.merge_up.update(speed_limit, next_speed_limit, map_data.speedLimitAheadDistance, plan_max_curvature(model))
    if merging_up and not self.ramp_meter.holding:  # never speed toward a ramp meter
      self.limit_solutions[SpeedLimitSource.map] = next_speed_limit
      self.distance_solutions[SpeedLimitSource.map] = 0.

  def _get_source_solution_according_to_policy(self) -> custom.LongitudinalPlanSP.SpeedLimit.Source:
    sources_for_policy = self._policy_to_sources_map[Policy(self.policy)]

    if Policy(self.policy) != Policy.combined:
      # They are ordered in the order of preference, so we pick the first that's non-zero
      for source in sources_for_policy:
        if self.limit_solutions[source] > 0.:
          return source
      return SpeedLimitSource.none

    sources_with_limits = [(s, limit) for s, limit in [(s, self.limit_solutions[s]) for s in sources_for_policy] if limit > 0.]
    if sources_with_limits:
      return min(sources_with_limits, key=lambda x: x[1])[0]

    return SpeedLimitSource.none

  def _resolve_limit_sources(self, sm: messaging.SubMaster) -> tuple[float, float, custom.LongitudinalPlanSP.SpeedLimit.Source]:
    """Get limit solutions from each data source"""
    self._get_from_car_state(sm)
    self._get_from_map_data(sm)

    source = self._get_source_solution_according_to_policy()
    speed_limit = self.limit_solutions[source] if source else 0.
    distance = self.distance_solutions[source] if source else 0.

    return speed_limit, distance, source

  def _update_ramp_meter(self, sm) -> None:
    """Canopy ramp meter hold: see canopy/ramp_meter.py."""
    try:
      gps = sm[self._gps_location_service]
      map_data = sm['liveMapDataSP']
    except KeyError:
      gps, map_data = None, None
    map_limit = map_data.speedLimit if map_data is not None and map_data.speedLimitValid else 0.
    try:
      self.ramp_meter.update(gps, self.v_ego, map_limit)
    except Exception:  # never take the planner down; just don't hold
      cloudlog.exception("canopy ramp meter failed")
      self.ramp_meter.holding = self.ramp_meter.chime = False

  def _apply_ramp_meter_hold(self) -> None:
    """While a ramp meter is ahead, the limit can drop but never rise above where it stood."""
    if not self.ramp_meter.holding:
      self._ramp_hold_limit = None
      return
    if self._ramp_hold_limit is None:
      self._ramp_hold_limit = self.speed_limit  # 0 on an untagged ramp: then no new limit at all until past
    elif self.speed_limit > self._ramp_hold_limit:
      self.speed_limit = self._ramp_hold_limit
    else:
      self._ramp_hold_limit = self.speed_limit

  def _apply_green_wave(self) -> None:
    """Canopy green wave (canopy/green_wave.py): hudd writes the speed that rides the lights, and it is
    only ever an offset ABOVE a limit we already hold. It needs allow_above: the whole point is to go over
    the posted limit by up to CAP_MPH to catch the next two greens, which Mark has not okayed by default.
    Below allow_above it computes and logs what it would have done, and touches nothing."""
    self.wave_mph = 0.0
    if self.ramp_meter.holding or self.speed_limit <= 0.:
      return
    try:
      w = green_wave.read()
      if w is None:
        return
      limit_mph = self.speed_limit * CV.MS_TO_MPH
      # where the set speed already is: the limit plus whatever the learned table asked for
      current_mph = (self.speed_limit + self.speed_limit_offset) * CV.MS_TO_MPH
      over = green_wave.offset_gain(limit_mph, current_mph, w, time.time())
      if over <= 0.:
        return
      if not self.learned_offsets.allow_above:
        if self.frame % 100 == 0:  # shadow: once every 5 s of chasing a wave
          cloudlog.event("canopy_green_wave_shadow", over_mph=round(over, 1), catch=w.get("catch"),
                         of=w.get("of"), limit_mph=round(limit_mph, 1))
        return
      self.wave_mph = over
      self.speed_limit_offset += over * CV.MPH_TO_MS
      if self.frame % 100 == 0:
        cloudlog.event("canopy_green_wave", over_mph=self.wave_mph, catch=w.get("catch"), of=w.get("of"))
    except Exception:  # an advisory never takes the planner down
      cloudlog.exception("canopy green wave failed")
      self.wave_mph = 0.0

  def update(self, v_ego: float, sm: messaging.SubMaster) -> None:
    self.v_ego = v_ego
    self.update_params()

    self._update_ramp_meter(sm)
    self.speed_limit, self.distance, self.source = self._resolve_limit_sources(sm)
    self._apply_ramp_meter_hold()
    self.speed_limit_offset = self._get_speed_limit_offset()
    self._apply_green_wave()

    self.update_speed_limit_states()

    self.frame += 1
