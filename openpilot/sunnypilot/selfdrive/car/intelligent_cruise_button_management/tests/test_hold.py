"""Canopy: ICBM never chases a bad plan target (Mark, Dec 10; route 59 at 931 s)."""
import pytest

from openpilot.cereal import custom
from opendbc.car import structs
from opendbc.car.structs import car
from openpilot.common.constants import CV
from openpilot.sunnypilot.selfdrive.car.intelligent_cruise_button_management import controller as icbm_mod
from openpilot.sunnypilot.selfdrive.car.intelligent_cruise_button_management.controller import (
  IntelligentCruiseButtonManagement, SendButtonState, State, LongitudinalPlanSource)

MPH = CV.MPH_TO_MS
SETTLE = 60  # frames, past the 0.4 s pre-active timer


def plan(v_mph, source=LongitudinalPlanSource.cruise, limit_mph=0.):
  msg = custom.LongitudinalPlanSP.new_message()
  msg.vTarget = v_mph * MPH if isinstance(v_mph, (int, float)) else v_mph
  msg.longitudinalPlanSource = source
  msg.speedLimit.resolver.speedLimitFinal = limit_mph * MPH
  return msg


def car_state(set_mph):
  CS = car.CarState()
  CS.cruiseState.speedCluster = set_mph * MPH
  return CS


@pytest.fixture
def events(monkeypatch):
  seen = []
  monkeypatch.setattr(icbm_mod.cloudlog, "event", lambda name, **kw: seen.append((name, kw)))
  return seen


@pytest.fixture
def icbm():
  return IntelligentCruiseButtonManagement(structs.CarParams(), structs.CarParamsSP())


def drive(icbm, set_mph, lp, frames=1, plan_ok=True, plan_age=0.):
  CC = car.CarControl(enabled=True)
  for _ in range(frames):
    icbm.run(car_state(set_mph), CC, lp, False, plan_ok, plan_age)
  return icbm.cruise_button


def engage(icbm, set_mph, v_mph):
  """Engaged and settled with the plan on the set speed: holding, a good target on record."""
  assert drive(icbm, set_mph, plan(v_mph), SETTLE) == SendButtonState.none
  assert icbm.state == State.holding


class TestHappyPath:
  def test_decreases_toward_lower_valid_target(self, icbm, events):
    engage(icbm, 30, 30)
    assert drive(icbm, 30, plan(25), 2) == SendButtonState.decrease
    assert icbm.hold_reason is None and events == []

  def test_increases_toward_higher_valid_target(self, icbm, events):
    engage(icbm, 30, 30)
    assert drive(icbm, 30, plan(35), 2) == SendButtonState.increase

  def test_big_drop_with_new_lower_limit_is_followed(self, icbm):
    engage(icbm, 65, 65)
    assert drive(icbm, 65, plan(45, LongitudinalPlanSource.speedLimitAssist, limit_mph=45), 2) == SendButtonState.decrease

  def test_big_drop_for_a_curve_is_followed(self, icbm):
    engage(icbm, 65, 65)
    assert drive(icbm, 65, plan(40, LongitudinalPlanSource.sccMap), 2) == SendButtonState.decrease

  def test_big_drop_for_a_canopy_turn_is_followed(self, icbm):
    """Canopy turn slow first asks for the car's own speed, which can be far under the set speed."""
    engage(icbm, 65, 65)
    assert drive(icbm, 65, plan(40, LongitudinalPlanSource.canopyTurn), 2) == SendButtonState.decrease

  def test_lower_set_after_reengage_is_not_a_jump(self, icbm):
    engage(icbm, 65, 65)
    icbm.run(car_state(65), car.CarControl(enabled=False), plan(65), False)
    assert drive(icbm, 40, plan(40), SETTLE) == SendButtonState.none
    assert icbm.hold_reason is None


class TestHold:
  @pytest.mark.parametrize("lp, kw, reason", [
    (plan(20), {"plan_ok": False}, "plan_invalid"),
    (plan(20), {"plan_age": 0.35}, "plan_stale"),
    (plan(float("nan")), {}, "not_finite"),
    (plan(float("inf")), {}, "not_finite"),
    (plan(0), {}, "not_positive"),
    (plan(-3), {}, "not_positive"),
    (plan(15), {}, "below_min"),
  ])
  def test_holds_and_logs_once(self, icbm, events, lp, kw, reason):
    engage(icbm, 30, 30)
    assert drive(icbm, 30, lp, 20, **kw) == SendButtonState.none
    assert icbm.hold_reason == reason
    assert icbm.state == State.holding
    assert [e for e in events if e[0] == "icbm_hold"] == [("icbm_hold", events[0][1])]
    assert events[0][1]["reason"] == reason

  def test_jump_down_without_limit_change_holds(self, icbm, events):
    engage(icbm, 65, 65)
    assert drive(icbm, 65, plan(45), 20) == SendButtonState.none
    assert icbm.hold_reason == "jump_down" and len(events) == 1

  def test_stale_target_cannot_increase(self, icbm):
    engage(icbm, 30, 30)
    assert drive(icbm, 30, plan(40), 20, plan_age=0.5) == SendButtonState.none

  def test_hold_mid_decrease_stops_pressing(self, icbm):
    engage(icbm, 40, 40)
    assert drive(icbm, 40, plan(35), 2) == SendButtonState.decrease
    assert drive(icbm, 39, plan(35), 1, plan_ok=False) == SendButtonState.none
    assert icbm.state == State.holding

  def test_route59_one_frame_zero(self, icbm, events):
    """Route 59, 931.24 s: forceDecel for 40 ms published vTarget 0 for one plan frame at 24 mph, set 25."""
    engage(icbm, 25, 25)
    assert drive(icbm, 25, plan(0), 5) == SendButtonState.none
    assert drive(icbm, 25, plan(25), 20) == SendButtonState.none
    assert icbm.hold_reason is None and len(events) == 1

  def test_new_episode_logs_again(self, icbm, events):
    engage(icbm, 30, 30)
    drive(icbm, 30, plan(0), 3)
    drive(icbm, 30, plan(30), 3)
    drive(icbm, 30, plan(30), 3, plan_age=1.0)
    assert [e[1]["reason"] for e in events] == ["not_positive", "plan_stale"]


class TestDrowsySlow:
  """Canopy drowsy slow (Dec 29): the set speed minus 10 mph (under MAX_DROP) is chased, and his set speed comes back
  by itself when the target goes."""

  def test_set_speed_minus_10_mph_is_followed_and_comes_back(self, icbm, events):
    engage(icbm, 65, 65)
    assert drive(icbm, 65, plan(55, LongitudinalPlanSource.canopyDrowsySlow), 2) == SendButtonState.decrease
    assert icbm.hold_reason is None and events == []
    assert drive(icbm, 55, plan(55, LongitudinalPlanSource.canopyDrowsySlow), 2) == SendButtonState.none
    assert drive(icbm, 55, plan(65), 2) == SendButtonState.increase, "the cue ended: back to his own set speed"
    assert drive(icbm, 65, plan(65), 2) == SendButtonState.none

  def test_the_floor_at_45_from_a_set_speed_of_52(self, icbm):
    engage(icbm, 52, 52)
    assert drive(icbm, 52, plan(45, LongitudinalPlanSource.canopyDrowsySlow), 2) == SendButtonState.decrease
