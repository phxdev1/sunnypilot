import json
import math
import os
from types import SimpleNamespace

import pytest

from openpilot.sunnypilot.canopy import route_turn
from openpilot.sunnypilot.canopy.route_turn import RouteTurn, desire_for_slug

LAT0, LON0 = 33.4, -111.8
M_LON = route_turn.M_PER_DEG_LAT * math.cos(math.radians(LAT0))
WALL = 1_800_000_000.


def ll(north, east=0.):
  return [LAT0 + north / route_turn.M_PER_DEG_LAT, LON0 + east / M_LON]


def write_nav(path, slug="turn-right", **kw):
  """500 m north in 10 m steps, the maneuver at index 50, then 300 m east."""
  p = [ll(10. * k) for k in range(51)] + [ll(500., 10. * k) for k in range(1, 31)]
  d = {"v": 1, "asof": WALL - 60, "active": True, "rid": "r1", "p": p,
       "steps": [{"i": 0, "a": "depart"}, {"i": 50, "a": slug, "t": "", "lane": ""}]}
  d.update(kw)
  path.write_text(json.dumps(d))
  return path


def cs(left=False, right=False, pressed=False, torque=0., bs_left=False, bs_right=False):
  return SimpleNamespace(leftBlinker=left, rightBlinker=right, steeringPressed=pressed, steeringTorque=torque,
                         leftBlindspot=bs_left, rightBlindspot=bs_right)


@pytest.fixture(autouse=True)
def learn_paths(tmp_path, monkeypatch):
  monkeypatch.setattr(route_turn.learn, "LEARNED_PATH", str(tmp_path / "learned.json"))
  monkeypatch.setattr(route_turn.learn, "PASSES_PATH", str(tmp_path / "passes.jsonl"))
  monkeypatch.setattr(route_turn.learn, "_publish", lambda rec: None)
  monkeypatch.setattr(route_turn, "LIVE_PATH", str(tmp_path / "route_turn_live.json"))
  monkeypatch.setattr(route_turn, "MATCH_PATH", str(tmp_path / "route_turn_match.json"))
  monkeypatch.setattr(route_turn.habits, "HABITS_PATH", str(tmp_path / "turn_habits.json"))


@pytest.fixture
def logged(monkeypatch):
  out = []
  monkeypatch.setattr(route_turn, "_log_decision", lambda *a, **k: out.append((a, k)))
  return out


@pytest.fixture
def rt(tmp_path, logged):
  return RouteTurn(path=str(write_nav(tmp_path / "nav.json")), base_dir=str(tmp_path))


class Drive:
  def __init__(self, rt):
    self.rt, self.now = rt, 0.

  def at(self, north, v=8., heading=0., east=0., car=None, changing=False):
    self.now += 0.05
    return self.rt.update(car or cs(), (*ll(north, east), heading), v, changing, now=self.now, wall=WALL)


def test_slug_mapping():
  for slug, want in [("turn-left", "turnLeft"), ("turn-right", "turnRight"),
                     ("turn-slight-left", "turnLeft"), ("turn-sharp-right", "turnRight"),
                     ("keep-left", "keepLeft"), ("keep-right", "keepRight"), ("fork-left", "keepLeft"),
                     ("fork-right", "keepRight"), ("ramp-left", "keepLeft"), ("ramp-right", "keepRight"),
                     ("uturn-left", None), ("uturn-right", None), ("roundabout-right", None),
                     ("merge", None), ("straight", None), ("arrive", None), ("", None), (None, None)]:
    assert desire_for_slug(slug) == want, slug


def write_bend(path, deg, slug="turn-right"):
  """500 m north in 10 m steps, the maneuver at index 50, then 300 m on a bearing of deg."""
  s, c = math.sin(math.radians(deg)), math.cos(math.radians(deg))
  p = [ll(10. * k) for k in range(51)] + [ll(500. + 10. * k * c, 10. * k * s) for k in range(1, 31)]
  return write_nav(path, slug=slug, p=p)


def test_on_route_turn_window_by_distance(rt):
  d = Drive(rt)
  assert d.at(400.) is None and rt.why == "far"
  assert d.at(470.) is None and rt.why == "far"   # 90 deg: 3.5 s at 8 m/s is 28 m
  assert d.at(474.) == "turnRight"
  assert d.at(499.) == "turnRight"


@pytest.mark.parametrize("v,far,near", [(5., 479., 481.),    # 3.5 s at 5 m/s is 17.5 m: the 20 m floor
                                        (12., 457., 459.)])  # 3.5 s at 12 m/s is 42 m
def test_turn_reach_grows_with_speed(rt, v, far, near):
  d = Drive(rt)
  assert d.at(far, v=v) is None and rt.why == "far"
  assert d.at(near, v=v) == "turnRight"


@pytest.mark.parametrize("deg,far,near", [(90., 464., 466.),    # 3.5 s at 10 m/s: 35 m
                                          (45., 474., 476.),    # 2.5 s: 25 m
                                          (150., 454., 456.)])  # 4.83 s held to 4.5 s: 45 m
def test_turn_reach_grows_with_sharpness(tmp_path, logged, deg, far, near):
  d = Drive(RouteTurn(path=str(write_bend(tmp_path / "nav.json", deg)), base_dir=str(tmp_path)))
  assert d.at(far, v=10.) is None and d.rt.why == "far"
  assert d.at(near, v=10.) == "turnRight"


def test_slight_bend_gets_no_turn_desire(tmp_path, logged):
  d = Drive(RouteTurn(path=str(write_bend(tmp_path / "nav.json", 20., slug="turn-slight-right")),
                      base_dir=str(tmp_path)))
  assert d.at(490.) is None and d.rt.why == "bend"
  assert d.at(498.) is None and d.rt.why == "bend"
  d = Drive(RouteTurn(path=str(write_bend(tmp_path / "nav2.json", 30., slug="turn-slight-right")),
                      base_dir=str(tmp_path)))
  assert d.at(490.) == "turnRight"


def test_keep_ignores_sharpness(tmp_path, logged):
  d = Drive(RouteTurn(path=str(write_bend(tmp_path / "nav.json", 10., slug="fork-right")), base_dir=str(tmp_path)))
  assert d.at(400.) == "keepRight"


def test_turn_lead_clamp_edges():
  assert route_turn.turn_lead_s(0.) == 1.5
  assert route_turn.turn_lead_s(90.) == 3.5
  assert route_turn.turn_lead_s(135.) == 4.5
  assert route_turn.turn_lead_s(180.) == 4.5
  assert route_turn.turn_lead_s(None) == 3.5   # unmeasured at a route end: as a 90 deg turn


def test_turn_only_below_30_mph(rt):
  d = Drive(rt)
  assert d.at(480., v=13.3) == "turnRight"  # 29.8 mph
  assert d.at(481., v=13.5) is None and rt.why == "too_fast"


def test_past_the_point_release(rt):
  d = Drive(rt)
  assert d.at(495.) == "turnRight"
  assert d.at(500., heading=90., east=10.) == "turnRight"
  assert d.at(500., heading=90., east=16.) is None and rt.why == "no_step"


def test_off_route_and_wrong_heading(rt):
  d = Drive(rt)
  assert d.at(480., east=60.) is None and rt.why == "off_route"
  assert d.at(480., heading=180.) is None and rt.why == "off_route"
  assert d.at(480., heading=40.) == "turnRight"


def test_keep_window_any_speed(tmp_path, logged):
  d = Drive(RouteTurn(path=str(write_nav(tmp_path / "nav.json", slug="keep-left")), base_dir=str(tmp_path)))
  assert d.at(340., v=25.) is None          # 160 m out, past the 150 m reach at 25 m/s
  assert d.at(345., v=30.) == "keepLeft"    # 180 m reach at 30 m/s (67 mph)
  assert d.at(360., v=5.) == "keepLeft"     # 150 m floor
  assert d.at(500., heading=90., east=29.) == "keepLeft"
  assert d.at(500., heading=90., east=31.) is None


def test_uturn_gives_none(tmp_path, logged):
  d = Drive(RouteTurn(path=str(write_nav(tmp_path / "nav.json", slug="uturn-left")), base_dir=str(tmp_path)))
  assert d.at(490.) is None and d.rt.why == "slug"


def test_opposite_blinker_cancels_that_step_only(rt):
  d = Drive(rt)
  assert d.at(480.) == "turnRight"
  assert d.at(481., car=cs(left=True)) is None and rt.why == "opposite_blinker"
  assert d.at(482.) is None and rt.why == "cancelled"
  # the next step of the route is not cancelled
  rt.steps.append({"i": 80, "a": "turn-left"})
  assert d.at(500., heading=90., east=20.) is None
  assert d.at(500., heading=90., east=280.) == "turnLeft"


def test_driver_torque_against_cancels(rt):
  d = Drive(rt)
  assert d.at(480., car=cs(pressed=True, torque=-1.)) == "turnRight"  # with the turn: stays
  assert d.at(481., car=cs(pressed=False, torque=1.)) == "turnRight"  # under the override threshold
  assert d.at(482., car=cs(pressed=True, torque=1.)) is None and rt.why == "torque_against"
  assert d.at(483.) is None and rt.why == "cancelled"


def test_same_side_blinker_leaves_lane_turn_in_charge(rt):
  d = Drive(rt)
  assert d.at(480., car=cs(right=True)) is None and rt.why == "blinker"
  assert d.at(481.) == "turnRight"


def test_lane_change_in_progress_wins(rt):
  d = Drive(rt)
  assert d.at(480., changing=True) is None and rt.why == "lane_change"
  assert d.at(481.) == "turnRight"


def test_stopped_keeps_the_last_match(rt):
  d = Drive(rt)
  assert d.at(485.) == "turnRight"
  assert d.at(485., v=0., heading=250.) == "turnRight"  # bearing wanders at a stop


def test_setting_off(tmp_path, logged):
  (tmp_path / "route_turn_off").write_text("")
  d = Drive(RouteTurn(path=str(write_nav(tmp_path / "nav.json")), base_dir=str(tmp_path)))
  assert d.at(480.) is None and d.rt.why == "off"


@pytest.mark.parametrize("make,why", [
  (lambda p: None, "missing"),
  (lambda p: p.write_text("{not json"), "bad"),
  (lambda p: write_nav(p, asof=WALL - 7 * 3600), "stale"),
  (lambda p: write_nav(p, active=False), "inactive"),
  (lambda p: write_nav(p, p=[ll(0.)]), "bad"),
])
def test_missing_stale_bad_file(tmp_path, logged, make, why):
  path = tmp_path / "nav.json"
  make(path)
  d = Drive(RouteTurn(path=str(path), base_dir=str(tmp_path)))
  assert d.at(480.) is None and d.rt.why == why


def test_reload_on_mtime_change_and_stat_rate(tmp_path, logged):
  path = tmp_path / "nav.json"
  d = Drive(RouteTurn(path=str(path), base_dir=str(tmp_path)))
  assert d.at(480.) is None and d.rt.why == "missing"
  write_nav(path)
  assert d.at(480.) is None                 # no new stat inside the second
  d.now += 1.0
  assert d.at(480.) == "turnRight"
  write_nav(path, slug="turn-left")
  os.utime(path, (WALL, WALL))
  d.now += 1.0
  assert d.at(481.) == "turnLeft"


def test_never_raises(rt):
  assert rt.update(None, ("x", None, 3), "fast", False, now=0., wall=WALL) is None
  assert rt.why == "error"


def test_logs_each_change_of_output(rt, logged):
  d = Drive(rt)
  d.at(400.)
  d.at(480.)
  d.at(481.)
  d.at(482., car=cs(left=True))
  assert [a[1] for a, _ in logged] == ["turnRight", "none"]
  ctx = logged[1][0][3]
  assert ctx["rid"] == "r1" and ctx["step"] == 1 and ctx["slug"] == "turn-right"
  assert ctx["desire"] == "turnRight" and ctx["why"] == "opposite_blinker" and ctx["v"] == 8.0 and ctx["dist"] == 18.0


def test_live_arrow_follows_the_output(rt, tmp_path):
  live = tmp_path / "route_turn_live.json"
  d = Drive(rt)
  assert d.at(400.) is None and not live.exists()  # nothing written until there is something to show
  assert d.at(480.) == "turnRight"
  assert route_turn.live(wall=WALL) == ("turnRight", round(20. * route_turn.FT_PER_M))
  d.now += 1.
  d.at(490.)
  assert route_turn.live(wall=WALL) == ("turnRight", round(10. * route_turn.FT_PER_M))
  d.now += 1.
  assert d.at(500., heading=90., east=10.) == "turnRight"
  assert route_turn.live(wall=WALL)[1] == 0  # past the point: zero feet, not negative
  assert d.at(500., heading=90., east=16.) is None
  assert route_turn.live(wall=WALL) is None
  assert json.loads(live.read_text())["desire"] is None


def test_live_arrow_rate_and_stale(rt, tmp_path):
  d = Drive(rt)
  d.at(480.)
  d.at(485.)  # 50 ms later: same output, not rewritten yet
  assert route_turn.live(wall=WALL)[1] == round(20. * route_turn.FT_PER_M)
  assert route_turn.live(wall=WALL + route_turn.LIVE_STALE_S + 1) is None
  assert route_turn.live(path=str(tmp_path / "missing.json")) is None


def test_live_arrow_keep_and_off(tmp_path, logged):
  d = Drive(RouteTurn(path=str(write_nav(tmp_path / "nav.json", slug="fork-left")), base_dir=str(tmp_path)))
  assert d.at(400.) == "keepLeft"
  assert route_turn.live(wall=WALL)[0] == "keepLeft"
  (tmp_path / "route_turn_off").write_text("")
  d.now += 2.
  assert d.at(410.) is None and d.rt.why == "off"
  assert route_turn.live(wall=WALL) is None


def lanes_stub(n, conf=0.9):
  """blinker_intent.lanes_now stand-in: the same lane count and confidence on either side."""
  return lambda side: (n, conf)


def lane_rt(tmp_path, lane, lanes, slug="turn-right"):
  path = write_nav(tmp_path / "nav.json", slug=slug)
  d = json.loads(path.read_text())
  d["steps"][1]["lane"] = lane
  path.write_text(json.dumps(d))
  return RouteTurn(path=str(path), base_dir=str(tmp_path), lanes=lanes)


@pytest.mark.parametrize("text,want", [("Use the left 2 lanes to turn left", ("left", 2)),
                                       ("use the right lane", ("right", 1)),
                                       ("Use the right three lanes", ("right", 3)),
                                       ("use the left 2 lanes to turn right", ("left", 2)),  # first side named
                                       ("use the left lanes", ("left", 1)),
                                       ("Use any lane", (None, None)),
                                       ("use the middle lane", (None, None)),
                                       ("", (None, None)), (None, (None, None))])
def test_lane_text_parsing(text, want):
  assert route_turn.lane_wish(text) == want


def test_lead_in_leans_toward_the_turn_lane(tmp_path, logged):
  d = Drive(lane_rt(tmp_path, "use the right 2 lanes", lanes_stub(2)))
  assert d.at(240.) is None and d.rt.why == "far"            # beyond 250 m
  assert d.at(260.) == "keepRight"
  assert d.at(470.) == "keepRight"                            # up to the turn's own window
  assert d.at(474.) == "turnRight"


def test_lead_in_any_speed_and_left(tmp_path, logged):
  d = Drive(lane_rt(tmp_path, "use the left lane", lanes_stub(1), slug="turn-left"))
  assert d.at(300., v=25.) == "keepLeft"
  assert logged[-1][0][1] == "keepLeft" and logged[-1][0][3]["lead_in"] == "lean"


def test_lead_in_none_when_in_a_wanted_lane(tmp_path, logged):
  d = Drive(lane_rt(tmp_path, "use the right 2 lanes", lanes_stub(1)))
  assert d.at(300.) is None and d.rt.why == "far"
  assert d.at(474.) == "turnRight"


@pytest.mark.parametrize("lanes", [lanes_stub(None, 0.), lanes_stub(3, 0.3), lanes_stub(3, None), None])
def test_lead_in_none_when_lane_count_unsure(tmp_path, logged, lanes):
  d = Drive(lane_rt(tmp_path, "use the right lane", lanes))
  assert d.at(300.) is None and d.rt.why == "far"


@pytest.mark.parametrize("text", ["", "use any lane"])
def test_lead_in_none_without_lane_side(tmp_path, logged, text):
  d = Drive(lane_rt(tmp_path, text, lanes_stub(3)))
  assert d.at(300.) is None and d.rt.why == "far"


@pytest.mark.parametrize("car,why", [(cs(left=True), "opposite_blinker"), (cs(pressed=True, torque=1.), "torque_against")])
def test_lead_in_cancel_counts_as_override(tmp_path, logged, car, why):
  d = Drive(lane_rt(tmp_path, "use the right 2 lanes", lanes_stub(2)))
  assert d.at(260.) == "keepRight"
  assert d.at(261., car=car) is None and d.rt.why == why
  assert d.at(262.) is None and d.rt.why == "cancelled"
  d.at(320.)                                                  # the step's pass opens at 200 m
  assert d.at(321.) is None and why in d.rt._pass.overrides
  assert d.at(474.) is None and d.rt.why == "cancelled"     # the turn at that step too


def test_lead_in_same_blinker_and_lane_change(tmp_path, logged):
  d = Drive(lane_rt(tmp_path, "use the right lane", lanes_stub(2)))
  assert d.at(300., car=cs(right=True)) is None and d.rt.why == "blinker"
  assert d.at(301., changing=True) is None and d.rt.why == "lane_change"
  assert d.at(302.) == "keepRight"


def test_blindspot_busy_rule():
  assert not route_turn.blindspot_busy(cs())
  assert route_turn.blindspot_busy(cs(bs_left=True))
  assert route_turn.blindspot_busy(cs(bs_right=True))
  assert route_turn.blindspot_busy(SimpleNamespace(leftBlinker=False, rightBlinker=False))  # no radar fields: fail closed


def test_keep_needs_both_radars_clear(tmp_path, logged):
  d = Drive(RouteTurn(path=str(write_bend(tmp_path / "nav.json", 10., slug="fork-right")), base_dir=str(tmp_path)))
  assert d.at(400., car=cs(bs_left=True)) is None and d.rt.why == "blindspot"
  assert d.at(401., car=cs(bs_right=True)) is None and d.rt.why == "blindspot"
  assert d.at(402.) == "keepRight"


# ---- the published match ----

def read_match(tmp_path):
  p = tmp_path / "route_turn_match.json"
  return json.loads(p.read_text()) if p.exists() else None


def test_match_written_on_change_and_throttled(tmp_path, rt):
  d = Drive(rt)
  d.at(105.)
  m = read_match(tmp_path)
  assert m["rid"] == "r1" and m["ts"] == WALL and m["idx"] == 10 and m["along_m"] == pytest.approx(105.)
  assert m["steps_ahead"] == [{"i": 1, "slug": "turn-right", "dist_m": 395., "corner_v": None}]
  assert m["p_ahead"][0] == pytest.approx(ll(105.)) and m["p_ahead"][-1] == pytest.approx(ll(500., 5.))
  assert [x for p in m["p_ahead"][1:-1] for x in p] == pytest.approx([x for k in range(11, 51) for x in ll(10. * k)])
  for north in (106., 107., 108.):         # 0.15 s later: not yet
    d.at(north)
  assert read_match(tmp_path)["along_m"] == pytest.approx(105.)
  for north in range(109, 119):           # past 0.5 s: a newer one
    d.at(north)
  assert read_match(tmp_path)["along_m"] > 109.


def test_match_heartbeat_when_still_and_empty_when_lost(tmp_path, rt):
  d = Drive(rt)
  d.at(100.)
  for _ in range(30):
    d.at(100.)
  assert read_match(tmp_path)["ts"] == WALL and d.now - rt._match_t < route_turn.MATCH_BEAT_S
  d.now += 1.
  d.at(100., heading=180.)                 # wrong way: no match
  m = read_match(tmp_path)
  assert m["idx"] is None and m["p_ahead"] == [] and m["steps_ahead"] == []
  t = os.stat(tmp_path / "route_turn_match.json").st_mtime_ns
  d.now += 5.
  d.at(100., heading=180.)
  assert os.stat(tmp_path / "route_turn_match.json").st_mtime_ns == t   # no match is written once


def test_match_written_with_setting_off(tmp_path, logged):
  (tmp_path / "route_turn_off").write_text("")
  d = Drive(RouteTurn(path=str(write_nav(tmp_path / "nav.json")), base_dir=str(tmp_path)))
  assert d.at(480.) is None and d.rt.why == "off"
  assert read_match(tmp_path)["along_m"] == pytest.approx(480.)


@pytest.mark.parametrize("deg,want", [(90., 90.), (60., 60.), (150., 150.), (-120., -120.)])
def test_maneuver_turn_is_the_routes_signed_heading_change(tmp_path, logged, deg, want):
  rt = RouteTurn(path=str(write_bend(tmp_path / "nav.json", deg % 360.)), base_dir=str(tmp_path))
  d = Drive(rt)
  d.at(300.)
  assert rt.maneuver_turn() is None, "not in the maneuver's window yet"
  d.at(485., v=5.)
  assert abs(rt.maneuver_turn() - want) < 1.0
