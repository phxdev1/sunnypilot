"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import math

from openpilot.cereal import custom
from opendbc.car.structs import car
from opendbc.car import structs, apply_hysteresis
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_CTRL
from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot.selfdrive.car.intelligent_cruise_button_management.helpers import get_minimum_set_speed
from openpilot.sunnypilot.selfdrive.car.cruise_ext import CRUISE_BUTTON_TIMER, update_manual_button_timers

LongitudinalPlanSource = custom.LongitudinalPlanSP.LongitudinalPlanSource
State = custom.IntelligentCruiseButtonManagement.IntelligentCruiseButtonManagementState
SendButtonState = custom.IntelligentCruiseButtonManagement.SendButtonState

ALLOWED_SPEED_THRESHOLD = 1.8  # m/s, ~4 MPH
HYST_GAP = 0.0  # currently disabled; TODO-SP: might need to be brand-specific
INACTIVE_TIMER = 0.4

# Canopy: never chase a bad target (Mark, Dec 10). Route 59 at 931 s: a one-frame vTarget of 0 had ICBM
# press SET- at 24 mph. With any of these, send nothing and leave his set speed where it is.
PLAN_MAX_AGE = 0.3  # s; plannerd gaps run 170-280 ms
MAX_DROP = 4.5  # m/s, ~10 mph; a bigger fall in one plan step needs a new limit or a curve to explain it
# Canopy turn slow first asks for the car's own speed, which can be well under the set speed: not a bad target
CURVE_SOURCES = (LongitudinalPlanSource.sccVision, LongitudinalPlanSource.sccMap, LongitudinalPlanSource.canopyTurn)


SEND_BUTTONS = {
  State.increasing: SendButtonState.increase,
  State.decreasing: SendButtonState.decrease,
}


class IntelligentCruiseButtonManagement:
  def __init__(self, CP: structs.CarParams, CP_SP: structs.CarParamsSP):
    self.CP = CP
    self.CP_SP = CP_SP

    self.v_target = 0
    self.v_cruise_cluster = 0
    self.v_cruise_min = 0
    self.cruise_button = SendButtonState.none
    self.state = State.inactive
    self.pre_active_timer = 0

    self.is_ready = False
    self.is_ready_prev = False
    self.v_target_ms_last = 0.0
    self.is_metric = False

    self.cruise_button_timers = CRUISE_BUTTON_TIMER

    self.hold_reason: str | None = None
    self.v_target_good = 0.0  # m/s, last plan target that passed the checks
    self.limit_good = 0.0  # resolver's final limit alongside it

  @property
  def v_cruise_equal(self) -> bool:
    return self.v_target == self.v_cruise_cluster

  def check_target(self, LP_SP: custom.LongitudinalPlanSP, plan_ok: bool, plan_age: float) -> str | None:
    """Why this plan target must not be chased, or None if it may."""
    v = LP_SP.vTarget
    if not plan_ok:
      return "plan_invalid"
    if plan_age > PLAN_MAX_AGE:
      return "plan_stale"
    if not math.isfinite(v):
      return "not_finite"
    if v <= 0.:
      return "not_positive"
    speed_conv = CV.MS_TO_KPH if self.is_metric else CV.MS_TO_MPH
    if round(v * speed_conv) < get_minimum_set_speed(self.is_metric):
      return "below_min"
    if self.v_target_good > 0. and self.v_target_good - v > MAX_DROP:
      limit = LP_SP.speedLimit.resolver.speedLimitFinal
      limit_dropped = 0. < limit < self.limit_good or (self.limit_good <= 0. < limit)
      if not limit_dropped and LP_SP.longitudinalPlanSource not in CURVE_SOURCES:
        return "jump_down"
    return None

  def update_hold(self, LP_SP: custom.LongitudinalPlanSP, plan_ok: bool, plan_age: float) -> None:
    if not self.is_ready:
      # Disengaged or his own button: whatever he sets next is the new reference, not a jump
      self.v_target_good = 0.0
      self.limit_good = 0.0
    reason = self.check_target(LP_SP, plan_ok, plan_age)
    if reason is not None and self.hold_reason is None:
      cloudlog.event("icbm_hold", reason=reason, v_target=float(LP_SP.vTarget), v_target_good=self.v_target_good,
                     plan_age=round(plan_age, 3), source=str(LP_SP.longitudinalPlanSource))
    elif reason is None and self.is_ready:
      self.v_target_good = LP_SP.vTarget
      self.limit_good = LP_SP.speedLimit.resolver.speedLimitFinal
    self.hold_reason = reason

  def update_calculations(self, CS: car.CarState, LP_SP: custom.LongitudinalPlanSP) -> None:
    speed_conv = CV.MS_TO_KPH if self.is_metric else CV.MS_TO_MPH
    ms_conv = CV.KPH_TO_MS if self.is_metric else CV.MPH_TO_MS

    self.v_cruise_min = get_minimum_set_speed(self.is_metric)
    self.v_cruise_cluster = round(CS.cruiseState.speedCluster * speed_conv)

    if self.hold_reason is not None:
      # Target the set speed itself: the state machine settles in holding and sends no buttons
      self.v_target = self.v_cruise_cluster
      return

    self.v_target_ms_last = apply_hysteresis(LP_SP.vTarget, self.v_target_ms_last, HYST_GAP * ms_conv)
    self.v_target = round(self.v_target_ms_last * speed_conv)

  def update_state_machine(self) -> custom.IntelligentCruiseButtonManagement.SendButtonState:
    self.pre_active_timer = max(0, self.pre_active_timer - 1)

    # HOLDING, ACCELERATING, DECELERATING, PRE_ACTIVE
    if self.state != State.inactive:
      if not self.is_ready:
        self.state = State.inactive

      else:
        # PRE_ACTIVE
        if self.state == State.preActive:
          if self.pre_active_timer <= 0:
            if self.v_cruise_equal:
              self.state = State.holding

            elif self.v_target > self.v_cruise_cluster:
              self.state = State.increasing

            elif self.v_target < self.v_cruise_cluster and self.v_cruise_cluster > self.v_cruise_min:
              self.state = State.decreasing

        # HOLDING
        elif self.state == State.holding:
          if not self.v_cruise_equal:
            self.state = State.preActive

        # ACCELERATING
        elif self.state == State.increasing:
          if self.v_target <= self.v_cruise_cluster:
            self.state = State.holding

        # DECELERATING
        elif self.state == State.decreasing:
          if self.v_target >= self.v_cruise_cluster or self.v_cruise_cluster <= self.v_cruise_min:
            self.state = State.holding

    # INACTIVE
    elif self.state == State.inactive:
      if self.is_ready and not self.is_ready_prev:
        self.pre_active_timer = int(INACTIVE_TIMER / DT_CTRL)
        self.state = State.preActive

    send_button = SEND_BUTTONS.get(self.state, SendButtonState.none)

    return send_button

  def update_readiness(self, CS: car.CarState, CC: car.CarControl) -> None:
    update_manual_button_timers(CS, self.cruise_button_timers)

    ready = CC.enabled and not CC.cruiseControl.override and not CC.cruiseControl.cancel and not CC.cruiseControl.resume
    button_pressed = any(self.cruise_button_timers[k] > 0 for k in self.cruise_button_timers)

    self.is_ready = ready and not button_pressed

  def run(self, CS: car.CarState, CC: car.CarControl, LP_SP: custom.LongitudinalPlanSP, is_metric: bool,
          plan_ok: bool = True, plan_age: float = 0.) -> None:
    if self.CP_SP.pcmCruiseSpeed:
      return

    self.is_metric = is_metric

    self.update_readiness(CS, CC)
    self.update_hold(LP_SP, plan_ok, plan_age)
    self.update_calculations(CS, LP_SP)

    self.cruise_button = self.update_state_machine()

    self.is_ready_prev = self.is_ready
