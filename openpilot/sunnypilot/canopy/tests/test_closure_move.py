"""Mark, Dec 19: when a lane is closed ahead, Canopy makes the move. closure_move turns Zia's closures on the route
into one prompt (tap that blinker), a hand-over, or quiet waiting, and keeps Canopy's leans off the closed side after
the move. These drive ClosureMove directly with a fake route; the last tests run it inside the real DesireHelper."""
import json
import time
from types import SimpleNamespace

import pytest

from openpilot.sunnypilot.canopy import closure_move as cmod
from openpilot.sunnypilot.canopy.closure_move import ClosureMove, PromptReader

MPH = 0.44704
DT = 0.05
WALL = 2_000_000_000.0


class Route:
  """RouteTurn's surface closure_move reads: located(), steps, cum (one point every 10 m)."""

  def __init__(self, rid="r1", steps=()):
    self.rid, self.along = rid, 0.0
    self.cum = [10.0 * i for i in range(2000)]
    self.steps = [dict(s) for s in steps]

  def located(self):
    return None if self.along is None else (self.rid, float(self.along))


class lanes_fixed:
  """A LanePosition whose camera count is fixed per side: (lanes to that edge, confidence)."""

  def __init__(self, left=(1, 0.9), right=(0, 0.9)):
    self.pos = cmod.LanePosition()
    self.pos.count = lambda side: left if side == "left" else right

  def observe(self, edges, far):
    pass

  def read(self, side):
    return self.pos.read(side)


def cs(v=65 * MPH, left=False, right=False, bs_left=False, bs_right=False, pressed=False, angle=0.0):
  return SimpleNamespace(vEgo=v, leftBlinker=left, rightBlinker=right, leftBlindspot=bs_left, rightBlindspot=bs_right,
                         steeringPressed=pressed, steeringAngleDeg=angle)


def closure(at=3000.0, closed="right", n=1, lanes=3, move="left", why=None, cid="wz1"):
  return {"id": cid, "at": at, "closed": closed, "n": n, "lanes": lanes, "move": move, "why": why,
          "kind": "work", "src": "wzdx", "conf": "high"}


class Rig:
  def __init__(self, tmp_path, rows, seen_age=30.0, rid="r1", steps=()):
    self.path = tmp_path / "closures.json"
    self.live = tmp_path / "closure_move.json"
    self.write(rows, seen_age, rid)
    self.cm = ClosureMove(path=str(self.path), live_path=str(self.live), off_flag=str(tmp_path / "off"))
    self.route = Route(steps=steps)
    self.reader = PromptReader(str(self.live))
    self.t = 0.0
    self.prompts = []
    self.reader.poll(wall=WALL)   # the reader's start: nothing replayed

  def write(self, rows, seen_age=30.0, rid="r1", base=WALL):
    self.path.write_text(json.dumps({"v": 1, "asof": base, "rid": rid, "seen": base - seen_age, "cl": rows}))

  def step(self, c=None, lanes=None, changing=None, engaged=True, v=None):
    c = c or cs()
    v = c.vEgo if v is None else v
    self.t += DT
    self.route.along += v * DT
    self.cm._next_stat = -1e9   # reread the file every frame in tests
    self.cm.update(c, engaged, v, self.route, lanes or lanes_fixed(), changing, now=self.t, wall=WALL + self.t)
    got = self.reader.poll(wall=WALL + self.t)
    if got is not None:
      self.prompts.append(got)
    return self.cm.phase

  def drive_to(self, dist, **kw):
    """Run frames until the car is `dist` m short of the current closure (at 3000 m)."""
    while self.route.along < 3000.0 - dist:
      self.step(**kw)


def test_prompts_once_toward_the_open_lane_when_all_is_clear(tmp_path):
  r = Rig(tmp_path, [closure()])
  r.drive_to(1650)                     # 65 mph: the window opens 55 s out, 1598 m (about a mile)
  assert r.cm.phase == "ahead" and r.prompts == []
  r.drive_to(1550)
  assert r.cm.phase == "prompted" and r.prompts == ["left"]
  live = json.loads(r.live.read_text())
  assert live["id"] == "wz1" and live["move"] == "left" and live["closed"] == "right" and live["prompt"] == "left"


def test_left_closure_prompts_right(tmp_path):
  r = Rig(tmp_path, [closure(closed="left", move="right")])
  r.drive_to(1550, lanes=lanes_fixed(left=(0, 0.9), right=(1, 0.9)))
  assert r.prompts == ["right"]


def test_not_in_the_closed_lane_stays_quiet(tmp_path):
  r = Rig(tmp_path, [closure()])
  r.drive_to(100, lanes=lanes_fixed(right=(1, 0.9)))   # a lane between us and the closed one
  assert r.prompts == [] and r.cm.done["wz1"] == "not_needed"


@pytest.mark.parametrize("bs", [dict(bs_left=True), dict(bs_right=True)])
def test_either_blind_spot_holds_the_prompt_until_clear(tmp_path, bs):
  r = Rig(tmp_path, [closure()])
  r.drive_to(1550, c=cs(**bs))
  assert r.prompts == [] and r.cm.why == "blindspot"
  r.step()
  assert r.prompts == ["left"]


def test_blind_spot_busy_to_the_cutoff_hands_over(tmp_path):
  r = Rig(tmp_path, [closure()])
  r.drive_to(500, c=cs(bs_left=True))   # cutoff at 65 mph: 20 s = 581 m
  assert r.prompts == ["takeover"] and r.cm.done["wz1"] == "takeover" and r.cm.why == "blindspot"


@pytest.mark.parametrize("age", [cmod.AGE_MAX_S + 10, -cmod.SKEW_S - 200])
def test_stale_or_future_data_never_prompts_a_move(tmp_path, age):
  r = Rig(tmp_path, [closure()], seen_age=age)
  r.drive_to(1000)
  assert r.prompts == [] and r.cm.why == "stale"
  r.drive_to(500)
  assert r.prompts == ["takeover"]


def test_feed_confirmation_mid_window_makes_it_live(tmp_path):
  r = Rig(tmp_path, [closure()], seen_age=cmod.AGE_MAX_S + 10)
  r.drive_to(1500)
  assert r.prompts == []
  r.write([closure()], seen_age=20)
  r.step()
  assert r.prompts == ["left"]


@pytest.mark.parametrize("row,why", [
  (closure(closed="both", move=None, why="side_both"), "side_both"),
  (closure(move=None, why="conflict"), "conflict"),
  (closure(n=2), "multi_lane"),
  (closure(lanes=1), "lane_count"),
])
def test_unclear_data_hands_over_at_once_in_the_window(tmp_path, row, why):
  r = Rig(tmp_path, [row])
  r.drive_to(1550)
  assert r.prompts == ["takeover"] and r.cm.done["wz1"] == "takeover" and r.cm.why == why
  r.drive_to(100)
  assert r.prompts == ["takeover"]   # once


def test_geometry_unknown_waits_then_hands_over(tmp_path):
  r = Rig(tmp_path, [closure()])
  r.drive_to(1000, lanes=lanes_fixed(right=(None, 0.0)))
  assert r.prompts == [] and r.cm.why == "geometry"
  r.drive_to(500, lanes=lanes_fixed(right=(None, 0.0)))
  assert r.prompts == ["takeover"]


def test_no_lane_to_move_into_waits(tmp_path):
  r = Rig(tmp_path, [closure()])
  r.drive_to(1000, lanes=lanes_fixed(left=(0, 0.9)))
  assert r.prompts == [] and r.cm.why == "no_target_lane"


@pytest.mark.parametrize("slug,expect", [("exit-right", ["takeover"]), ("keep-left", ["left"])])
def test_route_maneuver_on_the_closed_side_is_his_call(tmp_path, slug, expect):
  # route step 280 = 2800 m: before the closure, so leaving the right lane is the wrong lane for a right exit
  r = Rig(tmp_path, [closure()], steps=[{"i": 280, "a": slug}])
  r.drive_to(1550)
  assert r.prompts == expect


def test_route_maneuver_just_ahead_waits_as_a_junction(tmp_path):
  r = Rig(tmp_path, [closure()], steps=[{"i": 150, "a": "turn-left"}])   # 1500 m along: inside the window
  r.drive_to(1550)
  assert r.prompts == [] and r.cm.why == "junction"
  r.drive_to(1400)                                                        # 100 m past it, under JUNCTION_M
  assert r.prompts == []
  r.drive_to(1300)
  assert r.prompts == ["left"]


def test_speed_out_of_range_waits_then_hands_over(tmp_path):
  r = Rig(tmp_path, [closure()])
  r.drive_to(1000, c=cs(v=40 * MPH))
  assert r.prompts == [] and r.cm.why == "speed"
  r.drive_to(500, c=cs(v=40 * MPH))   # cutoff at 40 mph: GIVE_UP_MIN_M
  assert r.prompts == ["takeover"]


def test_not_engaged_stays_silent(tmp_path):
  r = Rig(tmp_path, [closure()])
  r.drive_to(100, engaged=False)
  assert r.prompts == [] and r.cm.done["wz1"] == "not_engaged"


def test_his_hands_hold_the_prompt(tmp_path):
  r = Rig(tmp_path, [closure()])
  r.drive_to(1550, c=cs(pressed=True))
  assert r.prompts == [] and r.cm.why == "hands"
  for _ in range(int(cmod.HANDS_HOLD_S / DT) - 2):
    r.step()
  assert r.prompts == []
  for _ in range(4):
    r.step()
  assert r.prompts == ["left"]


def test_his_blinker_the_other_way_ends_it(tmp_path):
  r = Rig(tmp_path, [closure()])
  r.drive_to(1550)
  r.step(cs(right=True))
  assert r.cm.done["wz1"] == "declined" and r.cm.why == "his_blinker"
  r.drive_to(100)
  assert r.prompts == ["left"]


def test_one_move_then_no_lean_back_until_passed(tmp_path):
  r = Rig(tmp_path, [closure()])
  r.drive_to(1550)
  assert r.step(cs(left=True)) == "tapped"
  assert r.step(cs(left=True), changing="left") == "moving"
  r.cm.on_done("left")
  assert r.cm.done["wz1"] == "moved"
  r.step()
  assert r.cm.veto_side == "right"
  r.drive_to(-cmod.PASS_M + 50, lanes=lanes_fixed(right=(1, 0.9)))
  assert r.cm.veto_side == "right"
  r.drive_to(-cmod.PASS_M - 50)
  assert r.cm.veto_side is None
  assert r.prompts == ["left"]


def test_one_move_covers_the_same_side_just_beyond(tmp_path):
  r = Rig(tmp_path, [closure(), closure(at=3600.0, cid="wz2"), closure(at=4500.0, cid="wz3")])
  r.drive_to(1550)
  r.step(cs(left=True))
  r.step(cs(left=True), changing="left")
  r.cm.on_done("left")
  assert r.cm.done["wz2"] == "moved" and "wz3" not in r.cm.done
  r.drive_to(-1000, lanes=lanes_fixed(right=(1, 0.9)))   # now a lane clear of the closed one
  assert r.prompts == ["left"]


def test_blind_spot_cancel_waits_and_asks_again_on_a_gap(tmp_path):
  r = Rig(tmp_path, [closure()])
  r.drive_to(1550)
  r.step(cs(left=True))
  r.step(cs(left=True), changing="left")
  r.cm.on_cancel("left", "blindspot")
  assert r.cm.phase == "tapped" and r.cm.why == "blindspot_cancel"
  for _ in range(int(cmod.REPROMPT_S / DT)):
    r.step(cs(bs_left=True))
  assert r.prompts == ["left"]
  r.step()
  assert r.prompts == ["left", "left"]


def test_his_hands_cancel_ends_it(tmp_path):
  r = Rig(tmp_path, [closure()])
  r.drive_to(1550)
  r.step(cs(left=True))
  r.step(cs(left=True), changing="left")
  r.cm.on_cancel("left", "torque_against")
  assert r.cm.done["wz1"] == "declined"


def test_signalled_but_held_at_the_cutoff_hands_over(tmp_path):
  r = Rig(tmp_path, [closure()])
  r.drive_to(500, c=cs(left=True, bs_left=True))
  assert r.cm.done["wz1"] == "takeover" and r.cm.why == "no_gap" and r.prompts == ["takeover"]


def test_reprompts_at_most_max_times(tmp_path):
  r = Rig(tmp_path, [closure()])
  r.drive_to(620)                     # no tap: 2000 m to 620 m at 65 mph is 48 s
  assert r.prompts == ["left"] * cmod.MAX_PROMPTS
  r.drive_to(500)
  assert r.prompts[-1] == "takeover" and r.cm.why == "no_tap"


def test_other_route_or_no_match_is_idle(tmp_path):
  r = Rig(tmp_path, [closure()], rid="other")
  r.drive_to(1000)
  assert r.cm.phase == "idle" and r.prompts == []
  r2 = Rig(tmp_path, [closure()])
  r2.route.along = None
  r2.cm.update(cs(), True, 29.0, r2.route, lanes_fixed(), None, now=1.0, wall=WALL)
  assert r2.cm.phase == "idle"


def test_off_flag(tmp_path):
  r = Rig(tmp_path, [closure()])
  (tmp_path / "off").write_text("1")
  r.drive_to(1500)
  assert r.cm.phase == "idle" and r.prompts == []


def test_reader_never_replays(tmp_path):
  r = Rig(tmp_path, [closure()])
  r.drive_to(1550)
  assert r.prompts == ["left"]
  for _ in range(40):   # live file rewritten at 2 Hz with the same seq
    r.step(cs(bs_left=True))
  assert r.prompts == ["left"]
  late = PromptReader(str(r.live))
  assert late.poll(wall=WALL + r.t) is None   # a planner that starts now does not replay it


def test_lanes_from_counts_past_the_far_left_limit():
  from openpilot.sunnypilot.canopy.blinker_intent import BlinkerIntent
  bi = BlinkerIntent(gates=object(), log_path="/dev/null", hints_path="/nonexistent", off_flag="/nonexistent")
  for _ in range(20):
    bi.observe(14.0, 2.5, 0.5, 0.5, -1.8, 1.8, 0.95, 0.95)
  assert bi.lanes_now("left")[0] is None
  n, conf = cmod.lanes_from(bi)("left")
  assert n >= 2 and conf >= cmod.LANE_CONF_MIN
  assert cmod.lanes_from(bi)("right") == bi.lanes_now("right")


# ---- inside the real DesireHelper ----

from openpilot.sunnypilot.canopy.tests.test_desire_helper_startup import desire_helper_cls  # noqa: E402,F401


class RouteTurnFake(Route):
  def __init__(self, lean=None):
    super().__init__()
    self.lean = lean

  def update(self, *a, **kw):
    return self.lean


def dh_cs(v=65 * MPH, left=False, right=False, pressed=False, torque=0.0):
  return SimpleNamespace(vEgo=v, aEgo=0.0, leftBlinker=left, rightBlinker=right, leftBlindspot=False,
                         rightBlindspot=False, steeringPressed=pressed, steeringTorque=torque, steeringAngleDeg=0.0,
                         brakePressed=False, gasPressed=False, standstill=False, canValid=True)


@pytest.fixture
def dh(desire_helper_cls, tmp_path):  # noqa: F811
  from openpilot.cereal import log
  d = desire_helper_cls()
  d.turn_geo = d.turn_phase = d.blinker_intent = None
  d.alc.update_params = lambda: None
  d.lane_turn_controller.update_params = lambda: None
  d.lane_turn_controller.enabled = False
  d.route_turn = RouteTurnFake()
  rig = Rig(tmp_path, [closure(at=1500.0)])
  rig.write([closure(at=1500.0)], base=time.time())   # DesireHelper runs closure_move on the real clock
  d.closure, d.lane_pos = rig.cm, lanes_fixed()
  d.L, d.rig = log, rig
  return d


def dh_step(d, c, prob=0.5):
  d.route_turn.along += c.vEgo * DT
  d.closure._next_stat = -1e9
  d.update(c, True, prob, lane_info=(-1.8, 1.8, 0.9, 0.9))
  return d.lane_change_state


def test_dh_tap_after_the_prompt_is_one_move_and_vetoes_the_lean_back(dh):
  LCS = dh.L.LaneChangeState
  for _ in range(20):
    dh_step(dh, dh_cs())
  assert dh.closure.phase == "prompted"
  nudge = dict(left=True, pressed=True, torque=1.0)
  dh_step(dh, dh_cs(**nudge))
  assert dh_step(dh, dh_cs(**nudge)) == LCS.laneChangeStarting
  assert dh.closure.phase == "moving"
  for _ in range(12):
    dh_step(dh, dh_cs(left=True), prob=0.9)
  dh_step(dh, dh_cs(), prob=0.0)
  assert dh.closure.done.get("wz1") == "moved"
  dh.route_turn.lean = "keepRight"
  dh_step(dh, dh_cs(), prob=0.0)
  assert dh.closure.veto_side == "right" and dh.desire == dh.L.Desire.none
  dh.route_turn.lean = "keepLeft"
  dh_step(dh, dh_cs(), prob=0.0)
  assert dh.desire == dh.L.Desire.keepLeft


def test_dh_torque_against_the_move_ends_it_for_the_closure(dh):
  for _ in range(20):
    dh_step(dh, dh_cs())
  nudge = dict(left=True, pressed=True, torque=1.0)
  dh_step(dh, dh_cs(**nudge))
  dh_step(dh, dh_cs(**nudge))
  dh_step(dh, dh_cs(left=True, pressed=True, torque=-1.0), prob=0.9)
  assert dh.closure.done.get("wz1") == "declined" and dh.closure.why == "torque_against"


def test_dh_survives_a_broken_closure_module(dh):
  def boom(*a, **kw):
    raise RuntimeError("x")
  dh.closure.update = boom
  dh.closure.on_done = dh.closure.on_cancel = boom
  for _ in range(5):
    dh_step(dh, dh_cs())


# ---- LanePosition: the camera count and the far lane line ----

def test_lane_position_far_line_decides_when_the_count_cannot():
  pos = cmod.LanePosition()
  for _ in range(12):
    pos.observe((9.0, 4.5, 2.0, 3.0), (0.9, 0.05))   # far left line clear, far right absent, right edge 4.5 m
  assert pos.read("right") == ("edge", 0)
  assert pos.read("left") == ("lane", None)


def test_lane_position_far_right_absent_but_edge_far_is_unknown():
  pos = cmod.LanePosition()
  for _ in range(12):
    pos.observe((9.0, 9.0, 2.0, 3.0), (0.5, 0.05))
  assert pos.read("right") == (None, None) and pos.read("left") == (None, None)


def test_lane_position_disagreement_is_unknown():
  pos = cmod.LanePosition()
  pos.count = lambda side: (1, 0.9)                     # the count says a lane to the right
  for _ in range(12):
    pos.observe((9.0, 4.5, 2.0, 3.0), (0.9, 0.05))     # the far line says the outermost lane
  assert pos.read("right") == (None, None)
  assert pos.read("left") == ("lane", 1)


def test_a_clear_lane_read_holds_through_unclear_frames_but_not_a_change(tmp_path):
  r = Rig(tmp_path, [closure()])
  r.drive_to(1550)
  assert r.prompts == ["left"]
  flicker = lanes_fixed(right=(None, 0.0))
  r.drive_to(1300, lanes=flicker)                       # 8.6 s of unclear frames: the read holds
  assert r.cm.phase == "prompted"
  r.step(cs(pressed=True), lanes=flicker)               # his hands: the held read goes
  r.drive_to(1000, lanes=flicker)
  assert r.cm.why == "geometry"
