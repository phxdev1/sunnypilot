"""Mark, Dec 19 10:32: Canopy never changes lanes silently: announce, pause, then move.
Drives the real DesireHelper (as test_bsm_lane_change does) with the car's nudgeless 50+ mph start: no lateral move
for PAUSE_S after the announce, the go only with the blind spot clear at the end, and each of his cancels."""
import json
import time
from types import SimpleNamespace

import pytest

from openpilot.sunnypilot.canopy import lc_announce
from openpilot.sunnypilot.canopy.lc_announce import (CueReader, LaneChangeAnnounce, PAUSE_S, TAP_S, BLOCKED_MAX_S,
                                                     countdown_text, request_cancel)
from openpilot.sunnypilot.canopy.tests.test_desire_helper_startup import desire_helper_cls  # noqa: F401  (fixture)

DT = 0.05
MPH = 0.44704
CENTRED = (-1.8, 1.8, 0.9, 0.9)


def cs(side="left", v=65 * MPH, bs_left=False, bs_right=False, torque=0.0, pressed=False, brake=False, both=False):
  return SimpleNamespace(vEgo=v, aEgo=0.0, leftBlinker=side == "left" or both, rightBlinker=side == "right" or both,
                         leftBlindspot=bs_left, rightBlindspot=bs_right, steeringPressed=pressed, steeringTorque=torque,
                         steeringAngleDeg=0.0, brakePressed=brake, gasPressed=False, standstill=False, canValid=True)


@pytest.fixture
def logged(monkeypatch):
  out = []
  monkeypatch.setattr(lc_announce, "_log_decision", lambda feature, action, conf, ctx=None, live=False: out.append(
    (action, ctx)))
  return out


@pytest.fixture
def dh(desire_helper_cls, tmp_path, logged):  # noqa: F811
  from openpilot.cereal import log
  from openpilot.sunnypilot.selfdrive.controls.lib.auto_lane_change import AutoLaneChangeMode
  d = desire_helper_cls()
  d.route_turn = d.turn_geo = d.turn_phase = d.blinker_intent = None
  d.merge_v2 = None   # these test the rule before merge v2 (Dec 29): v2 off is exactly that rule (test_merge_v2 covers v2)
  d.alc.update_params = lambda: None
  d.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGELESS   # the car's setting: the blinker alone at 50+ mph
  d.enable_bsm = True                                          # the car reads its blind spot (card leaf_bsm)
  d.lane_turn_controller.update_params = lambda: None
  d.lane_turn_controller.enabled = False
  d.lc_announce = LaneChangeAnnounce(live_path=str(tmp_path / "lane_change.json"),
                                     cancel_path=str(tmp_path / "cancel.json"), off_path=str(tmp_path / "off"))
  d.L = log
  d.tmp = tmp_path
  return d


def step(d, c, prob=0.5):
  d.update(c, True, prob, lane_info=CENTRED)
  return d.lane_change_state


def live(d):
  with open(d.tmp / "lane_change.json") as f:
    return json.load(f)


def run(d, c, seconds):
  return [step(d, c) for _ in range(round(seconds / DT))]


def first_start(states, LCS):
  return states.index(LCS.laneChangeStarting) * DT if LCS.laneChangeStarting in states else None


def actions(logged):
  return [a for a, _ in logged]


@pytest.mark.parametrize("side", ["left", "right"])
def test_announces_then_waits_the_pause_before_any_move(dh, side, logged):
  LCS = dh.L.LaneChangeState
  states = run(dh, cs(side), 4.)
  t = first_start(states, LCS)
  assert t is not None and PAUSE_S <= t <= PAUSE_S + 0.2   # announce ~1 frame after blinker-on, then the pause
  assert all(s != LCS.laneChangeStarting for s in states[:round(PAUSE_S / DT)])
  assert actions(logged)[:2] == ["announce", "go"]
  assert dict(logged[0][1])["side"] == side and dict(logged[1][1])["why"] == "pause_done"
  d = live(dh)
  assert d["cue"] == "announce" and d["text"] == f"Changing lanes {side}" and d["seq"] == 1


def test_countdown_runs_in_the_live_file(dh, monkeypatch):
  monkeypatch.setattr(lc_announce, "LIVE_HZ", 1e6)   # every frame, not 4 Hz of wall time
  run(dh, cs("left"), 0.6)
  d = live(dh)
  assert d["phase"] == "pause" and 1.2 < d["left_s"] < 1.6
  assert countdown_text(d) == ("Changing lanes left in 2", "Blinker off, brake or steer to stay")


def test_his_nudge_is_not_delayed_and_gets_the_chime(dh, logged):
  LCS = dh.L.LaneChangeState
  states = run(dh, cs("right", pressed=True, torque=-1.0), 0.2)
  assert first_start(states, LCS) is not None and first_start(states, LCS) <= DT
  assert actions(logged) == ["nudge"] and live(dh)["cue"] == "chime"


def test_a_nudge_during_the_pause_goes_at_once(dh, logged):
  LCS = dh.L.LaneChangeState
  run(dh, cs("left"), 0.5)
  assert step(dh, cs("left", pressed=True, torque=1.0)) == LCS.laneChangeStarting
  assert actions(logged) == ["announce", "go"] and dict(logged[1][1])["why"] == "nudge"


# blinker_off after a held blinker: test_a_held_blinker_turned_off_is_a_cancel (a quick flick now carries)
@pytest.mark.parametrize("how", ["opposite_blinker", "torque_against", "brake", "nav_swipe", "hazards"])
def test_each_cancel_says_staying_in_lane_and_nothing_moves(dh, logged, how):
  LCS = dh.L.LaneChangeState
  run(dh, cs("left"), 0.8)
  c = {"blinker_off": cs(None), "opposite_blinker": cs("right"), "torque_against": cs("left", pressed=True, torque=-1.0),
       "brake": cs("left", brake=True), "nav_swipe": cs("left"), "hazards": cs("left", both=True)}[how]
  if how == "nav_swipe":
    assert request_cancel(str(dh.tmp / "cancel.json"))
  states = run(dh, c, 1.0) + run(dh, cs("left") if how not in ("blinker_off", "opposite_blinker") else c, 3.)
  assert LCS.laneChangeStarting not in states
  assert "cancel" in actions(logged) and "go" not in actions(logged)
  want = {"hazards": "opposite_blinker"}.get(how, how)
  assert [dict(ctx)["why"] for a, ctx in logged if a == "cancel"] == [want]
  d = live(dh)
  assert d["cue"] == "cancel" and d["text"] == "Staying in lane"


def test_after_a_cancel_a_fresh_blinker_asks_again(dh, logged):
  LCS = dh.L.LaneChangeState
  run(dh, cs("left"), 0.5)
  run(dh, cs("left", brake=True), 0.1)
  assert LCS.laneChangeStarting not in run(dh, cs("left"), 3.)    # same blinker: stays
  run(dh, cs(None), 1.)
  dh.alc.prev_brake_pressed = False
  states = run(dh, cs("left"), 3.)
  assert first_start(states, LCS) is not None
  assert actions(logged).count("announce") == 2


def test_a_swipe_for_an_earlier_change_does_not_cancel_this_one(dh, logged):
  LCS = dh.L.LaneChangeState
  request_cancel(str(dh.tmp / "cancel.json"), wall=time.time() - 3.)
  assert first_start(run(dh, cs("left"), 3.), LCS) is not None


@pytest.mark.parametrize("side", ["left", "right"])
def test_blind_spot_at_the_end_holds_it_then_it_announces_again(dh, logged, side):
  LCS = dh.L.LaneChangeState
  run(dh, cs(side), PAUSE_S - 0.3)
  # a car arrives in the blind spot on the side he is moving to
  bs = dict(bs_left=side == "left", bs_right=side == "right")
  assert LCS.laneChangeStarting not in run(dh, cs(side, **bs), 3.)
  assert "blocked" in actions(logged)
  states = run(dh, cs(side), 4.)
  t = first_start(states, LCS)
  assert t is not None and t >= PAUSE_S - 1e-6      # a full new pause after it cleared
  assert actions(logged).count("announce") == 2


def test_blind_spot_that_clears_inside_the_pause_does_not_hold_it(dh):
  LCS = dh.L.LaneChangeState
  states = run(dh, cs("left"), 0.5) + run(dh, cs("left", bs_left=True), 0.5) + run(dh, cs("left"), 2.)
  assert first_start(states, LCS) is not None and first_start(states, LCS) <= PAUSE_S + 0.2


def test_his_tap_going_dark_does_not_cancel(dh, logged):
  """A blocked pause outlives his 3-flash tap: the tap still stands, and it goes once the side clears."""
  LCS = dh.L.LaneChangeState
  tap_lit = TAP_S - 0.5                                 # carState lit; DesireHelper holds it 0.5 s more
  states = run(dh, cs("left"), PAUSE_S - 0.3) + run(dh, cs("left", bs_left=True), tap_lit - PAUSE_S + 0.3)
  states += run(dh, cs(None, bs_left=True), 2.)
  assert LCS.laneChangeStarting not in states and states[-1] == LCS.preLaneChange
  assert "tap" in actions(logged) and "cancel" not in actions(logged)
  states = run(dh, cs(None), 3.)
  assert first_start(states, LCS) is not None
  assert dh.lane_change_direction == dh.L.LaneChangeDirection.left


def test_a_quick_flick_still_changes_lanes(dh, logged):
  """Mark, Dec 19: keep quick taps. A 0.6 s flick carries the change through the pause."""
  LCS = dh.L.LaneChangeState
  states = run(dh, cs("left"), 0.6) + run(dh, cs(None), 3.)
  assert first_start(states, LCS) is not None
  assert "cancel" not in actions(logged)
  assert dh.lane_change_direction == dh.L.LaneChangeDirection.left


def test_a_held_blinker_turned_off_is_a_cancel(dh, logged):
  """Held past a tap's length, then off: that is him calling it off."""
  LCS = dh.L.LaneChangeState
  dh.lc_announce.pause_s = TAP_S + 1.5                  # keep the pause open past the held blinker
  states = run(dh, cs("left"), TAP_S + 1.0) + run(dh, cs(None), 3.)
  assert LCS.laneChangeStarting not in states
  assert [dict(ctx)["why"] for a, ctx in logged if a == "cancel"] == ["blinker_off"]


def test_a_blocked_tap_gives_up_after_a_while(dh, logged):
  LCS = dh.L.LaneChangeState
  run(dh, cs("left"), PAUSE_S - 0.3)
  run(dh, cs("left", bs_left=True), TAP_S - 0.5 - PAUSE_S + 0.3)
  states = run(dh, cs(None, bs_left=True), BLOCKED_MAX_S + 1.) + run(dh, cs(None), 3.)
  assert LCS.laneChangeStarting not in states
  assert [dict(ctx)["why"] for a, ctx in logged if a == "cancel"] == ["blocked_too_long"]


def test_disengaging_in_the_pause_is_quiet(dh, logged):
  run(dh, cs("left"), 0.5)
  dh.update(cs("left"), False, 0.5, lane_info=CENTRED)
  assert actions(logged) == ["announce", "cancel"] and dict(logged[1][1])["quiet"] is True
  assert live(dh)["cue"] == "announce"     # no "Staying in lane" for a disengage


def test_off_switch_is_the_old_start(dh, logged):
  LCS = dh.L.LaneChangeState
  (dh.tmp / "off").write_text("1")
  dh.lc_announce._off_t = -1e9
  states = run(dh, cs("left"), 0.5)
  assert first_start(states, LCS) is not None and first_start(states, LCS) <= 0.15
  assert logged == []


def test_closure_move_names_the_closed_lane(dh, logged):
  dh.closure = SimpleNamespace(cur="z1", _ctx={"move": "left"}, phase="prompted")
  run(dh, cs("left"), 0.2)
  d = live(dh)
  assert d["reason"] == "closure" and d["text"] == "Moving left for the closed lane"
  assert countdown_text(dict(d, left_s=1.9))[1].startswith("For the closed lane")


def test_a_broken_announcer_never_stops_the_frame(dh):
  LCS = dh.L.LaneChangeState
  dh.lc_announce.enabled = lambda now=None: 1 / 0
  assert first_start(run(dh, cs("left"), 0.5), LCS) is not None   # falls back to the old start


# --- the readers -------------------------------------------------------------------------------------------------

def test_cue_reader_plays_each_cue_once_and_never_replays_at_start(tmp_path):
  path = str(tmp_path / "lc.json")
  a = LaneChangeAnnounce(live_path=path, cancel_path=str(tmp_path / "c"), off_path=str(tmp_path / "o"))
  a.begin("right", "auto")
  a.tick()
  late = CueReader(path)
  assert late.poll()[0] is None                    # started after the cue: nothing replayed
  r = CueReader(path)
  r.seq = 0
  a.cancel("brake")
  a.tick()
  cue, countdown = r.poll()
  assert cue == ("cancel", "right") and countdown is None
  assert r.poll()[0] is None


def test_cue_reader_countdown_only_while_fresh(tmp_path):
  path = str(tmp_path / "lc.json")
  a = LaneChangeAnnounce(live_path=path, cancel_path=str(tmp_path / "c"), off_path=str(tmp_path / "o"))
  a.begin("left", "auto")
  a.tick()
  r = CueReader(path)
  assert r.poll()[1]["side"] == "left"
  assert r.poll(wall=time.time() + 5.)[1] is None


def test_countdown_text_counts_whole_seconds():
  assert countdown_text({"side": "right", "left_s": 2.0})[0] == "Changing lanes right in 2"
  assert countdown_text({"side": "right", "left_s": 1.01})[0] == "Changing lanes right in 2"
  assert countdown_text({"side": "right", "left_s": 0.3})[0] == "Changing lanes right in 1"


def test_after_the_opposite_blinker_cancel_that_side_needs_a_fresh_signal(dh, logged):
  LCS = dh.L.LaneChangeState
  run(dh, cs("left"), 0.8)
  assert LCS.laneChangeStarting not in run(dh, cs("right"), 4.)     # his "no", not a new change to the right
  run(dh, cs(None), 1.)
  assert first_start(run(dh, cs("right"), 3.), LCS) is not None     # a fresh right signal asks again
