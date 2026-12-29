"""Mark, Dec 19: a car in the blind spot blocks Canopy's lane change on either side, not just warns.
Drives the real DesireHelper (as test_desire_helper_startup does): no start toward an occupied side, a cancel while
the car is still clear of the line, none past it, none while his hands steer it over, and no restart under the
same blinker."""
from types import SimpleNamespace

import pytest

from openpilot.sunnypilot.canopy.bsm_abort import BsmAbortWindow, CAP_S, LINE_GAP_M, NO_LINE_S
from openpilot.sunnypilot.canopy.tests.test_desire_helper_startup import desire_helper_cls  # noqa: F401  (fixture)

DT = 0.05
MPH = 0.44704
CENTRED = (-1.8, 1.8, 0.9, 0.9)  # left y, right y, left prob, right prob


def cs(side="right", v=60 * MPH, bs_left=False, bs_right=False, torque=0.0, pressed=False):
  return SimpleNamespace(vEgo=v, aEgo=0.0, leftBlinker=side == "left", rightBlinker=side == "right",
                         leftBlindspot=bs_left, rightBlindspot=bs_right, steeringPressed=pressed, steeringTorque=torque,
                         steeringAngleDeg=0.0, brakePressed=False, gasPressed=False, standstill=False, canValid=True)


@pytest.fixture
def dh(desire_helper_cls):  # noqa: F811
  from openpilot.cereal import log
  d = desire_helper_cls()
  d.route_turn = d.turn_geo = d.turn_phase = d.blinker_intent = None
  d.merge_v2 = None   # these test the rule before merge v2 (Dec 29): v2 off is exactly that rule (test_merge_v2 covers v2)
  d.alc.update_params = lambda: None
  d.lane_turn_controller.update_params = lambda: None
  d.lane_turn_controller.enabled = False
  d.L = log
  return d


def nudge(side):
  return dict(pressed=True, torque=1.0 if side == "left" else -1.0)


def lane(side, gap):
  """The model's lines with the target line `gap` m from the car's centre."""
  return (-gap, 3.6 - gap, 0.9, 0.9) if side == "left" else (gap - 3.6, gap, 0.9, 0.9)


def step(d, c, lane_info=CENTRED, prob=0.5):
  d.update(c, True, prob, lane_info=lane_info)
  return d.lane_change_state


def start(d, side):
  """Blinker on and a nudge: preLaneChange on the first frame, the change on the next."""
  step(d, cs(side, **nudge(side)))
  return step(d, cs(side, **nudge(side)))


def blinker_off(d):
  for _ in range(15):  # past the 0.5 s blinker hold
    step(d, cs(None))


@pytest.mark.parametrize("side", ["left", "right"])
def test_no_start_toward_an_occupied_side_even_with_a_nudge(dh, side):
  LCS = dh.L.LaneChangeState
  bs = dict(bs_left=side == "left", bs_right=side == "right")
  states = [step(dh, cs(side, **bs, **nudge(side))) for _ in range(40)]
  assert LCS.laneChangeStarting not in states
  assert states[-1] == LCS.preLaneChange
  # with both sides occupied it still waits
  both = [step(dh, cs(side, bs_left=True, bs_right=True, **nudge(side))) for _ in range(20)]
  assert LCS.laneChangeStarting not in both
  # Dec 29: the sides are settled, so a car only on the far side does not block it
  far = dict(bs_left=side != "left", bs_right=side != "right")
  assert LCS.laneChangeStarting in [step(dh, cs(side, **far, **nudge(side))) for _ in range(5)]


@pytest.mark.parametrize("side", ["left", "right"])
def test_starts_once_the_side_clears_under_the_same_blinker(dh, side):
  LCS = dh.L.LaneChangeState
  bs = dict(bs_left=side == "left", bs_right=side == "right")
  for _ in range(20):
    assert step(dh, cs(side, **bs, **nudge(side))) == LCS.preLaneChange
  assert step(dh, cs(side, **nudge(side))) == LCS.laneChangeStarting


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_car_appearing_before_the_line_cancels_back_and_never_restarts(dh, side):
  LCS = dh.L.LaneChangeState
  assert start(dh, side) == LCS.laneChangeStarting
  for i in range(10):  # 0.5 s in, car drifting toward the line, hands off
    assert step(dh, cs(side), lane(side, 1.8 - 0.05 * i), prob=0.9) == LCS.laneChangeStarting
  bs = dict(bs_left=side == "left", bs_right=side == "right")
  assert step(dh, cs(side, **bs), lane(side, 1.3), prob=0.9) == LCS.preLaneChange
  assert dh.desire == dh.L.Desire.none  # the model steers back to the lane centre
  # the car passes, blinker still on, he even nudges again: no restart on this blinker
  states = [step(dh, cs(side, **nudge(side))) for _ in range(60)]
  assert set(states) == {LCS.preLaneChange}
  # a fresh signal asks again
  blinker_off(dh)
  assert start(dh, side) == LCS.laneChangeStarting


@pytest.mark.parametrize("side", ["left", "right"])
def test_no_cancel_once_the_car_is_at_the_line(dh, side):
  LCS = dh.L.LaneChangeState
  bs = dict(bs_left=side == "left", bs_right=side == "right")
  assert start(dh, side) == LCS.laneChangeStarting
  step(dh, cs(side), lane(side, LINE_GAP_M - 0.05), prob=0.9)
  for _ in range(20):  # the radar now sees the lane beyond the target
    assert step(dh, cs(side, **bs), lane(side, 1.5), prob=0.9) == LCS.laneChangeStarting


@pytest.mark.parametrize("side", ["left", "right"])
def test_never_cancels_while_his_hands_steer_it_over(dh, side):
  LCS = dh.L.LaneChangeState
  bs = dict(bs_left=side == "left", bs_right=side == "right")
  assert start(dh, side) == LCS.laneChangeStarting
  for _ in range(10):
    assert step(dh, cs(side, **bs, **nudge(side)), lane(side, 1.5), prob=0.9) == LCS.laneChangeStarting


def test_the_right_side_warning_stays(dh):
  """selfdrived shows laneChangeBlocked in preLaneChange when the change side is occupied; the blocked and the
  cancelled change both sit there, direction set."""
  LCS, LCD = dh.L.LaneChangeState, dh.L.LaneChangeDirection
  step(dh, cs("right", bs_right=True, **nudge("right")))
  assert (dh.lane_change_state, dh.lane_change_direction) == (LCS.preLaneChange, LCD.right)


def test_window_closes_on_a_relabel_and_stays_closed():
  w = BsmAbortWindow()
  assert w.update(False, (-1.9, 1.7, 0.9, 0.9), 0.1)
  assert w.update(False, (-2.4, 1.2, 0.9, 0.9), 1.0)
  assert not w.update(False, (-0.6, 3.0, 0.9, 0.9), 1.1)  # the model now calls the next line "right": over
  assert not w.update(False, (-1.9, 1.7, 0.9, 0.9), 1.2)


def test_window_falls_back_to_time_without_a_line():
  w = BsmAbortWindow()
  unseen = (-1.8, 1.8, 0.1, 0.1)
  assert w.update(True, unseen, NO_LINE_S - DT)
  assert not w.update(True, unseen, NO_LINE_S)
  w.reset()
  assert w.update(True, lane("left", 1.5), CAP_S - DT)
  assert not w.update(True, lane("left", 1.5), CAP_S)
  w.reset()
  assert w.update(True, None, 0.0)


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_car_on_the_far_side_does_not_cancel(dh, side):
  LCS = dh.L.LaneChangeState
  assert start(dh, side) == LCS.laneChangeStarting
  far = dict(bs_left=side != "left", bs_right=side != "right")
  states = [step(dh, cs(side, **far), lane_info=lane(side, 1.6)) for _ in range(3)]
  assert states[-1] == LCS.laneChangeStarting


def test_side_occupied_is_the_change_side():
  from openpilot.sunnypilot.canopy.bsm_abort import side_occupied
  assert side_occupied(True, True, False) and side_occupied(False, False, True)
  assert not side_occupied(True, False, True) and not side_occupied(False, True, False)
  assert not side_occupied(True, False, False)
