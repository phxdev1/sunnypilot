"""Canopy merge v2, step A (Mark, Dec 29 2026): at 50 mph and up the signal is a held request; zone and clear every
frame; the go tone, a beat, the move; clear live through the move; expiry; the cancels; the off switch; under 50 mph
today's rule bit for bit. Drives the real DesireHelper (as test_lc_announce does) and the pure MergeRequest."""
import json
import time
from types import SimpleNamespace

import pytest

from openpilot.sunnypilot.canopy import merge_v2 as mv2
from openpilot.sunnypilot.canopy.merge_v2 import MergeRequest, MergeV2, read_settings
from openpilot.sunnypilot.canopy.lc_announce import LaneChangeAnnounce, PAUSE_S
from openpilot.sunnypilot.canopy.tests.test_desire_helper_startup import desire_helper_cls  # noqa: F401  (fixture)

DT = 0.05
MPH = 0.44704
CENTRED = (-1.8, 1.8, 0.9, 0.9)
BEAT_FRAMES = int(round(mv2.BEAT_S / DT))
START_FRAMES = BEAT_FRAMES + 2   # the blinker-on frame, the tone frame, then the beat: the move starts on the last
CLEAR = {"tracks": []}


def cs(side="left", v=65 * MPH, bs_left=False, bs_right=False, torque=0.0, pressed=False, brake=False, both=False, angle=0.0):
  return SimpleNamespace(vEgo=v, aEgo=0.0, leftBlinker=side == "left" or both, rightBlinker=side == "right" or both,
                         leftBlindspot=bs_left, rightBlindspot=bs_right, steeringPressed=pressed, steeringTorque=torque,
                         steeringAngleDeg=angle, brakePressed=brake, gasPressed=False, standstill=False, canValid=True)


def track(x, y, v):
  return {"x": x, "y": y, "v": v}


def lane(side, gap):
  """The model's lines with the target line `gap` m from the car's centre."""
  return (-gap, 3.6 - gap, 0.9, 0.9) if side == "left" else (gap - 3.6, gap, 0.9, 0.9)


@pytest.fixture
def dh(desire_helper_cls, tmp_path):  # noqa: F811
  from openpilot.cereal import log
  from openpilot.sunnypilot.selfdrive.controls.lib.auto_lane_change import AutoLaneChangeMode
  d = desire_helper_cls()
  d.route_turn = d.turn_geo = d.turn_phase = d.blinker_intent = d.closure = None
  d.alc.update_params = lambda: None
  d.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGELESS   # the car's setting: the blinker alone at 50+ mph
  d.enable_bsm = True
  d.lane_turn_controller.update_params = lambda: None
  d.lane_turn_controller.enabled = False
  d._read_hold_side = lambda: None
  d.lc_announce = LaneChangeAnnounce(live_path=str(tmp_path / "lane_change.json"),
                                     cancel_path=str(tmp_path / "cancel.json"), off_path=str(tmp_path / "lc_off"))
  d.merge_v2 = MergeV2(rear_path=str(tmp_path / "rear"), live_path=str(tmp_path / "merge.json"),
                       off_path=str(tmp_path / "merge_v2_off"), settings_path=str(tmp_path / "merge_v2.json"), lc=d.lc_announce)
  d.rear = CLEAR
  d.merge_v2.rear = lambda: d.rear
  d.cues = []
  emit = d.lc_announce._emit
  d.lc_announce._emit = lambda cue, text: (d.cues.append(cue), emit(cue, text))
  d.L = log
  d.tmp = tmp_path
  return d


def step(d, c, prob=0.5, lane_info=CENTRED, edge=(False, False), far=(0.9, 0.9)):
  d.update(c, True, prob, edge[0], edge[1], lane_info=lane_info, far=far)
  return d.lane_change_state


def run(d, c, n, **kw):
  return [step(d, c, **kw) for _ in range(n)]


def merge_rec(d):
  with open(d.tmp / "merge.json") as f:
    return json.load(f)


def blinker_off(d, n=15):
  for _ in range(n):  # past the 0.5 s blinker hold
    step(d, cs(None))


def finish(d):
  """The started change runs to the model's done, with the blinker off: state off, request dropped."""
  for _ in range(12):
    step(d, cs(None))
  step(d, cs(None), prob=0.0)
  assert d.lane_change_state == d.L.LaneChangeState.off and d.merge_v2.req.phase == mv2.DONE
  step(d, cs(None))   # the next frame in state off drops the settled request
  assert d.merge_v2.req is None


# --- the pure request ------------------------------------------------------------------------------------------------

def test_request_tone_then_the_beat_then_the_move():
  r = MergeRequest("left", 1)
  assert r.frame(DT, zone_why=None, clear_why=None) == "tone" and r.phase == mv2.GO and r.tones == 1
  acts = [r.frame(DT, zone_why=None, clear_why=None) for _ in range(BEAT_FRAMES)]
  assert acts[-1] == "start" and all(a is None for a in acts[:-1]) and r.phase == mv2.MOVING
  assert r.moved_at == pytest.approx(DT * (BEAT_FRAMES + 1))


def test_request_waits_for_zone_and_clear_together_and_says_which():
  r = MergeRequest("right", 1)
  assert r.frame(DT, zone_why="edge", clear_why="blind_spot") is None and (r.phase, r.why) == (mv2.WAIT_ZONE, "edge")
  assert r.frame(DT, zone_why=None, clear_why="rear_closing") is None and (r.phase, r.why) == (mv2.WAIT_CLEAR, "rear_closing")
  assert r.frame(DT, zone_why=None, clear_why=None) == "tone"


def test_request_beat_lost_goes_back_to_waiting_and_tones_again_when_clear():
  r = MergeRequest("left", 1)
  r.frame(DT, zone_why=None, clear_why=None)
  r.frame(DT, zone_why=None, clear_why=None)
  assert r.frame(DT, zone_why=None, clear_why="blind_spot") == "beat_abort" and r.phase == mv2.WAIT_CLEAR
  assert r.frame(DT, zone_why=None, clear_why=None) == "tone" and r.tones == 2 and r.beat_t == 0.0


def test_request_nudge_starts_at_once_only_when_both_hold():
  r = MergeRequest("left", 1)
  assert r.frame(DT, zone_why=None, clear_why="blind_spot", nudge=True) is None and r.phase == mv2.WAIT_CLEAR
  assert r.frame(DT, zone_why="edge", clear_why=None, nudge=True) is None and r.phase == mv2.WAIT_ZONE
  assert r.frame(DT, zone_why=None, clear_why=None, nudge=True) == "start_now" and r.phase == mv2.MOVING and r.tones == 1


def test_request_expires_from_the_first_signal_frame_and_a_cancel_beats_everything():
  r = MergeRequest("left", 1, expire_s=2.0)
  acts = [r.frame(DT, zone_why=None, clear_why="blind_spot") for _ in range(int(2.0 / DT) + 1)]
  assert acts.count("expire") == 1 and "expire" in acts[-2:] and r.phase == mv2.EXPIRED and r.settled and not r.live
  assert r.frame(DT, zone_why=None, clear_why=None) is None   # settled: nothing more
  r = MergeRequest("left", 1)
  assert r.frame(DT, zone_why=None, clear_why=None, cancel_why="brake") == "cancel" and (r.phase, r.why) == (mv2.CANCEL, "brake")


def test_request_tap_is_carried_and_a_held_signal_going_dark_is_off():
  r = MergeRequest("left", 1)
  for _ in range(int(1.8 / DT)):
    assert r.blinker(True, DT) is None
  assert r.blinker(False, DT) is None and r.carried
  assert r.blinker(False, DT) is None
  r = MergeRequest("left", 1)
  for _ in range(int(3.0 / DT)):
    r.blinker(True, DT)
  assert r.blinker(False, DT) == "off"


def test_settings_file_overrides_the_constants_only_with_sane_numbers(tmp_path):
  p = tmp_path / "merge_v2.json"
  assert read_settings(str(p)) == (mv2.BEAT_S, mv2.EXPIRE_S)
  p.write_text(json.dumps({"beat_s": 1.0, "expire_s": 20}))
  assert read_settings(str(p)) == (1.0, 20.0)
  p.write_text(json.dumps({"beat_s": 0.0, "expire_s": "x"}))
  assert read_settings(str(p)) == (mv2.BEAT_S, mv2.EXPIRE_S)
  p.write_text("not json")
  assert read_settings(str(p)) == (mv2.BEAT_S, mv2.EXPIRE_S)


# --- the real DesireHelper at 50 mph and up ---------------------------------------------------------------------------

@pytest.mark.parametrize("side", ["left", "right"])
def test_signal_alone_tone_beat_move_with_no_pause(dh, side):
  LCS = dh.L.LaneChangeState
  states = run(dh, cs(side), START_FRAMES)
  assert states[0] == LCS.preLaneChange and dh.cues == ["merge_go"]
  assert LCS.laneChangeStarting not in states[:-1] and states[-1] == LCS.laneChangeStarting
  assert dh.merge_v2.req.phase == mv2.MOVING and dh.merge_v2.req.moved_at == pytest.approx(DT * (BEAT_FRAMES + 1))
  assert dh.lane_change_direction == (dh.L.LaneChangeDirection.left if side == "left" else dh.L.LaneChangeDirection.right)


def test_the_2_s_pause_is_gone_at_50_and_up_and_still_there_with_the_off_switch(dh):
  LCS = dh.L.LaneChangeState
  (dh.tmp / "merge_v2_off").write_text("")
  states = run(dh, cs("left"), int(PAUSE_S / DT) + 3)
  assert dh.merge_v2.req is None and dh.lc_announce.phase in ("pause", "go")
  assert LCS.laneChangeStarting not in states[:int(PAUSE_S / DT)] and states[-1] == LCS.laneChangeStarting
  assert "merge_go" not in dh.cues and "announce" in dh.cues


def test_own_side_blind_spot_waits_and_the_far_side_does_not(dh):
  LCS = dh.L.LaneChangeState
  states = run(dh, cs("right", bs_right=True), 40)
  assert LCS.laneChangeStarting not in states and dh.cues == []
  assert (dh.merge_v2.req.phase, dh.merge_v2.req.why) == (mv2.WAIT_CLEAR, "blind_spot")
  assert merge_rec(dh)["plan"]["phase"] == "wait_clear" and merge_rec(dh)["plan"]["why"] == "blind_spot"
  states = run(dh, cs("right", bs_left=True), START_FRAMES)
  assert dh.cues == ["merge_go"] and states[-1] == LCS.laneChangeStarting


def test_rear_radar_own_side_holds_the_start_and_unknown_rear_is_the_blind_spot_rule(dh):
  LCS = dh.L.LaneChangeState
  dh.rear = {"tracks": [track(-20.0, 3.2, 10.0)]}   # left lane, 2 s to our bumper
  states = run(dh, cs("left"), 20)
  assert LCS.laneChangeStarting not in states and dh.merge_v2.req.why == "rear_closing"
  dh.rear = {"tracks": [track(-20.0, -3.2, 10.0)]}  # the right lane does not hold a left change
  assert run(dh, cs("left"), START_FRAMES)[-1] == LCS.laneChangeStarting
  finish(dh)
  dh.rear = {"tracks": [track(3.0, 3.2, 0.0)]}      # beside us, ahead of the bumper
  states = run(dh, cs("left"), 20)
  assert LCS.laneChangeStarting not in states and dh.merge_v2.req.why == "ahead_close"
  blinker_off(dh)
  dh.rear = None
  assert run(dh, cs("left"), START_FRAMES)[-1] == LCS.laneChangeStarting
  assert merge_rec(dh)["plan"]["phase"] == "moving"


def test_road_edge_on_that_side_is_no_zone_and_the_request_waits_for_it(dh):
  LCS = dh.L.LaneChangeState
  states = run(dh, cs("right"), 30, edge=(False, True))
  assert LCS.laneChangeStarting not in states and (dh.merge_v2.req.phase, dh.merge_v2.req.why) == (mv2.WAIT_ZONE, "edge")
  states = run(dh, cs("right"), START_FRAMES, edge=(True, False))
  assert states[-1] == LCS.laneChangeStarting


def test_the_routes_next_exit_too_close_is_no_zone_until_there_is_room(dh):
  LCS = dh.L.LaneChangeState
  dh.route_turn = SimpleNamespace(ahead=lambda: {"next_m": 68.0, "slug": "ramp-right", "lane": None},
                                  update=lambda *a, **k: None, maneuver_turn=lambda: None, habit_exit=lambda s: None, lanes=None)
  states = run(dh, cs("right"), 30)   # 65 mph: the change needs 29 m/s x (0.7 + 3.8) s = 131 m
  assert LCS.laneChangeStarting not in states and (dh.merge_v2.req.phase, dh.merge_v2.req.why) == (mv2.WAIT_ZONE, "turn_ahead")
  dh.route_turn.ahead = lambda: {"next_m": 400.0, "slug": "ramp-right", "lane": None}
  assert run(dh, cs("right"), START_FRAMES)[-1] == LCS.laneChangeStarting
  finish(dh)
  dh.route_turn.ahead = lambda: (_ for _ in ()).throw(RuntimeError("boom"))   # a route fault: no block, no crash
  assert run(dh, cs("right"), START_FRAMES)[-1] == LCS.laneChangeStarting


def test_no_far_lane_line_that_side_is_no_zone_and_a_flicker_does_not_pull_the_beat_back(dh):
  LCS = dh.L.LaneChangeState
  states = run(dh, cs("right"), 30, far=(0.9, 0.05))   # the far right line not seen: an exit, the shoulder
  assert LCS.laneChangeStarting not in states and (dh.merge_v2.req.phase, dh.merge_v2.req.why) == (mv2.WAIT_ZONE, "far_line")
  assert dh.cues == []
  step(dh, cs("right"), far=(0.9, 0.5))                 # seen once: the tone
  assert dh.cues == ["merge_go"]
  states = run(dh, cs("right"), BEAT_FRAMES, far=(0.9, 0.1))   # a dip inside the hold: the beat runs on
  assert states[-1] == LCS.laneChangeStarting and dh.cues == ["merge_go"]
  finish(dh)
  run(dh, cs("left"), 10, far=None)                      # far lines not given: the edge alone decides
  assert dh.merge_v2.req.phase == mv2.GO


def test_a_held_signal_expires_with_its_tone_and_a_fresh_signal_asks_again(dh):
  LCS = dh.L.LaneChangeState
  n = int(mv2.EXPIRE_S / DT) + 1
  states = run(dh, cs("left", bs_left=True), n)
  assert LCS.laneChangeStarting not in states and dh.cues == ["merge_expired"]
  assert dh.merge_v2.req.phase == mv2.EXPIRED
  assert run(dh, cs("left"), 40)[-1] == LCS.preLaneChange and dh.cues == ["merge_expired"]   # clear now, still nothing
  blinker_off(dh)
  assert dh.merge_v2.req is None and dh.lane_change_state == LCS.off
  assert run(dh, cs("left"), START_FRAMES)[-1] == LCS.laneChangeStarting and dh.cues[-1] == "merge_go"


def test_a_tap_carries_the_request_until_it_goes_or_expires(dh):
  LCS = dh.L.LaneChangeState
  run(dh, cs("left", bs_left=True), int(1.8 / DT))
  states = run(dh, cs(None, bs_left=True), 60)   # the Leaf's tap is dark now; DesireHelper holds the blinker 0.5 s
  assert all(s == LCS.preLaneChange for s in states) and dh.merge_v2.req.carried
  states = run(dh, cs(None), START_FRAMES)
  assert states[-1] == LCS.laneChangeStarting and dh.cues == ["merge_go"]


def test_signal_off_after_a_hold_cancels_with_the_tone(dh):
  LCS = dh.L.LaneChangeState
  run(dh, cs("left", bs_left=True), int(3.0 / DT))
  states = run(dh, cs(None, bs_left=True), 15)
  assert states[-1] == LCS.off and dh.cues == ["merge_cancel"] and dh.merge_v2.req is None


@pytest.mark.parametrize("how", ["opposite", "torque_against", "brake", "nav_swipe"])
def test_his_cancels_end_the_request_with_the_tone_and_nothing_restarts_under_this_signal(dh, how):
  LCS = dh.L.LaneChangeState
  run(dh, cs("left", bs_left=True), 10)
  c = {"opposite": cs("left", both=True), "torque_against": cs("left", pressed=True, torque=-1.0),
       "brake": cs("left", brake=True), "nav_swipe": cs("left")}[how]
  if how == "nav_swipe":
    from openpilot.sunnypilot.canopy.lc_announce import request_cancel
    request_cancel(str(dh.tmp / "cancel.json"), cid=dh.merge_v2.req.id)
  step(dh, c)
  assert dh.merge_v2.req.phase == mv2.CANCEL and dh.cues == ["merge_cancel"]
  states = run(dh, cs("left"), 40)   # clear, signal still held: nothing
  assert LCS.laneChangeStarting not in states
  blinker_off(dh)
  assert run(dh, cs("left"), START_FRAMES)[-1] == LCS.laneChangeStarting


def test_his_nudge_starts_it_at_once_when_clear_and_not_before(dh):
  LCS = dh.L.LaneChangeState
  states = run(dh, cs("left", bs_left=True, pressed=True, torque=1.0), 10)
  assert LCS.laneChangeStarting not in states and dh.cues == []
  assert step(dh, cs("left", pressed=True, torque=1.0)) == LCS.laneChangeStarting and dh.cues == ["merge_go"]


def test_clear_lost_during_the_move_pulls_back_with_the_tone_and_needs_a_fresh_signal(dh):
  LCS = dh.L.LaneChangeState
  run(dh, cs("left"), START_FRAMES)
  assert dh.lane_change_state == LCS.laneChangeStarting
  assert step(dh, cs("left", bs_left=True), lane_info=lane("left", 1.7)) == LCS.preLaneChange
  assert dh.cues == ["merge_go", "merge_cancel"] and (dh.merge_v2.req.phase, dh.merge_v2.req.why) == (mv2.CANCEL, "blind_spot")
  assert dh.merge_v2.req.aborts == 1
  states = run(dh, cs("left"), 400)   # clear again, signal still on: never swings back out on its own
  assert LCS.laneChangeStarting not in states and dh.cues == ["merge_go", "merge_cancel"]
  run(dh, cs(None), 20)
  states = run(dh, cs("left"), START_FRAMES)
  assert states[-1] == LCS.laneChangeStarting and dh.cues[-1] == "merge_go"


def test_past_the_line_the_move_finishes_whatever_the_blind_spot_says(dh):
  LCS = dh.L.LaneChangeState
  run(dh, cs("left"), START_FRAMES)
  for _ in range(5):
    step(dh, cs("left"), lane_info=lane("left", 0.5))   # the target line at the tyre: the window closes
  states = run(dh, cs("left", bs_left=True), 10, lane_info=lane("left", 0.5))
  assert all(s == LCS.laneChangeStarting for s in states)
  assert step(dh, cs("left", bs_left=True), prob=0.0, lane_info=lane("left", 0.5)) == LCS.preLaneChange
  assert dh.merge_v2.req.phase == mv2.DONE and "merge_cancel" not in dh.cues
  states = run(dh, cs("left"), 60)   # the signal still on: never a second lane on this ask
  assert LCS.laneChangeStarting not in states


def test_the_brake_during_the_move_cancels_it(dh):
  LCS = dh.L.LaneChangeState
  run(dh, cs("left"), START_FRAMES)
  assert step(dh, cs("left", brake=True), lane_info=lane("left", 1.7)) == LCS.off
  assert dh.cues == ["merge_go", "merge_cancel"]


def test_he_crosses_the_line_himself_before_the_move_ends_it_quietly_and_never_a_second_lane(dh):
  LCS = dh.L.LaneChangeState
  run(dh, cs("left", bs_left=True), 10)
  for gap in (1.7, 1.4, 1.1, 0.8, 0.5):
    step(dh, cs("left", bs_left=True), lane_info=lane("left", gap))
  assert (dh.merge_v2.req.phase, dh.merge_v2.req.why) == (mv2.DONE, "by_hand") and dh.cues == []
  states = run(dh, cs("left"), 60)
  assert LCS.laneChangeStarting not in states


def test_under_50_mph_nothing_changes_the_nudge_rule_runs(dh):
  LCS = dh.L.LaneChangeState
  step(dh, cs("right", v=40 * MPH))
  assert dh.merge_v2.req is None and dh.lane_change_state == LCS.preLaneChange
  states = run(dh, cs("right", v=40 * MPH), 60)
  assert LCS.laneChangeStarting not in states   # the signal alone is a turn here
  assert step(dh, cs("right", v=40 * MPH, pressed=True, torque=-1.0)) == LCS.laneChangeStarting   # his nudge, as today
  assert dh.cues == ["chime"]


def test_under_25_mph_or_canopy_not_steering_ends_the_request_quietly(dh):
  LCS = dh.L.LaneChangeState
  run(dh, cs("left", bs_left=True), 10)
  assert step(dh, cs("left", v=20 * MPH, bs_left=True)) == LCS.off and dh.cues == [] and dh.merge_v2.req is None
  run(dh, cs("left", bs_left=True), 10)
  dh.update(cs("left", bs_left=True), False, 0.5, lane_info=CENTRED)
  assert dh.lane_change_state == LCS.off and dh.cues == [] and dh.merge_v2.req is None


def test_the_nav_record_carries_the_request_and_both_sides_ready(dh):
  run(dh, cs("left", bs_left=True), 10)
  m = merge_rec(dh)
  assert m["ready"] == {"left": {"ok": False, "why": "blind_spot"}, "right": {"ok": True, "why": "ok"}}
  assert m["auto"]["ok"] is False and m["plan"]["phase"] == "wait_clear" and m["plan"]["side"] == "left"
  run(dh, cs("left"), 5)
  assert merge_rec(dh)["plan"]["phase"] == "go" and 0 < merge_rec(dh)["plan"]["left_s"] <= mv2.BEAT_S
  run(dh, cs("left"), START_FRAMES)
  assert merge_rec(dh)["plan"]["phase"] == "moving" and merge_rec(dh)["ready"]["left"]["why"] == "changing"


def test_a_fault_in_the_clear_check_ends_the_request_and_starts_nothing(dh):
  LCS = dh.L.LaneChangeState
  from openpilot.sunnypilot.canopy import merge_plan
  dh.merge_v2.rear = lambda: {"tracks": [{"x": "bad"}]}
  states = run(dh, cs("left"), 40)
  assert LCS.laneChangeStarting not in states and dh.merge_v2.req.why == "error"
  assert merge_plan.clear("left", (False, False), {"tracks": [{"x": "bad"}]})[0] == "error"
  dh.merge_v2.rear = lambda: CLEAR
  dh.merge_v2.clear_why = lambda *a: (_ for _ in ()).throw(RuntimeError("boom"))
  blinker_off(dh)
  states = run(dh, cs("left"), 40)
  assert LCS.laneChangeStarting not in states and dh.merge_v2.req.phase == mv2.CANCEL and dh.merge_v2.req.why == "error"


def test_the_frame_cost_stays_under_a_millisecond(dh):
  LCS = dh.L.LaneChangeState
  dh.rear = {"tracks": [track(-30.0, 3.2, 1.0), track(-12.0, -3.3, 4.0), track(8.0, 3.1, -1.0)]}
  costs = []
  c = cs("left", bs_left=True)
  for _ in range(400):
    t0 = time.perf_counter()
    step(dh, c)
    costs.append((time.perf_counter() - t0) * 1000.0)
  assert dh.lane_change_state == LCS.preLaneChange
  costs.sort()
  p99 = costs[int(0.99 * len(costs))]
  assert p99 < 1.0, f"p99 {p99:.2f} ms, median {costs[len(costs) // 2]:.2f} ms"
