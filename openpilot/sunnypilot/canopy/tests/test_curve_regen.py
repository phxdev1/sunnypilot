import json
import math
from types import SimpleNamespace

import pytest

from openpilot.sunnypilot.canopy import curve_regen as cr
from openpilot.sunnypilot.canopy.curve_regen import CurveRegen, RegenCheck, SetSpeedRamp
from openpilot.sunnypilot.canopy.tests.test_route_turn import WALL, learn_paths, ll  # noqa: F401

MPH = cr.MS_PER_MPH


class StubGates:
  def __init__(self, live=False):
    self.live = live

  def conditions(self, *a):
    return {"speed": "x"}

  def is_live(self, fid, cond, conf=1.0):
    return self.live and fid == cr.FEATURE


class NoRoute:
  def ahead(self, *a):
    return None

  def corner(self, *a):
    return None


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
  bus, logs = [], []
  monkeypatch.setattr(cr, "_publish", bus.append)
  monkeypatch.setattr(cr, "_log_decision", lambda *a, **k: logs.append((a, k)))
  return SimpleNamespace(bus=bus, logs=logs)


def make(tmp_path, live=False, route=None):
  return CurveRegen(gates=StubGates(live), base_dir=str(tmp_path), route=route or NoRoute())


def frame(c, now, v=13.4, k=0.02, d=100., **kw):
  args = dict(v_ego=v, a_ego=0., v_cruise=v, cruise_on=True, brake=False, gas=False, lane_changing=False,
              lead_d=None, plan=(k, d), route=None)
  args.update(kw)
  return c.update(now, **args)


# ---- math ----

@pytest.mark.parametrize("r", [20., 50., 100., 400.])
def test_target_speed_on_known_radii(r):
  assert cr.target_speed(1. / r) == pytest.approx(math.sqrt(cr.A_LAT * r))


def test_target_speed_straight_is_unbounded():
  assert cr.target_speed(0.) == float("inf")


def test_regen_table_is_the_measured_p50():
  assert cr.regen_decel(20. * MPH) == pytest.approx(1.821)
  assert cr.regen_decel(5. * MPH) == pytest.approx(1.847)    # held below the table
  assert cr.regen_decel(60. * MPH) == pytest.approx(1.873)   # and above it
  assert 1.81 < cr.regen_decel(22.5 * MPH) < 1.821


# ---- lever choice ----

@pytest.mark.parametrize("v,vt,d,lever", [
  (13.4, 15., 50., "none"),        # already slow enough
  (13.4, 10., 300., "set_speed"),  # plenty of room
  (13.4, 7., 80., "regen"),        # needs ~0.9 but loses 40 m to ProPILOT's lag
  (13.4, 4., 30., "warn"),         # even regen can't
  (26.8, 20., 400., "set_speed"),
  (26.8, 15., 200., "regen"),
  (26.8, 10., 100., "warn"),
])
def test_lever_choice(v, vt, d, lever):
  assert cr.choose(v, vt, d)["lever"] == lever


def test_regen_cancel_point_is_the_latest_that_works():
  v, vt, d = 13.4, 7., 80.
  p = cr.choose(v, vt, d)
  a = cr.regen_decel(v) - cr.REGEN_MARGIN
  # cancelling cancel_in_m from now, then REGEN_LAG_S coasting, then regen, ends exactly at the point
  assert p["cancel_in_m"] + v * cr.REGEN_LAG_S + (v * v - vt * vt) / (2. * a) == pytest.approx(d)
  assert cr.choose(v, vt, d - p["cancel_in_m"] - 5.)["lever"] == "warn"


# ---- set speed ramp ----

def test_set_speed_steps_never_jump_and_never_rise():
  r, v_set, out = SetSpeedRamp(), 30., []
  for i in range(200):
    out.append(r.step(v_set, 10., max(0., 400. - 25. * 0.05 * i), 25., 0.05))
  steps = [a - b for a, b in zip(out, out[1:])]
  assert all(s >= -1e-9 for s in steps)                         # never rises
  assert max(steps) <= cr.SET_DECEL * 0.05 + 1e-9               # never a sudden drop
  assert out[0] <= v_set and out[-1] < v_set


def test_set_speed_never_above_current_set_speed():
  r = SetSpeedRamp()
  r.step(30., 10., 400., 25., 0.05)
  assert r.step(20., 10., 400., 25., 0.05) <= 20.   # he lowered it: follow down at once
  assert r.step(30., 10., 400., 25., 0.05) <= 20.   # he raised it: the ramp doesn't


def test_set_speed_lever_logs_would_be_set_speed(tmp_path, quiet):
  c = make(tmp_path)
  rec = frame(c, 0., v=13.4, k=1. / 50., d=300., v_cruise=14.)
  assert rec["lever"] == "set_speed" and rec["set_mph"] <= 14. / MPH
  assert quiet.logs[-1][0][:2] == ("curve_regen", "set_speed")


# ---- regen hard rules ----

def regen_kw():
  return dict(v=13.4, k=1. / 25., d=80.)   # 7.07 m/s target, regen lever


@pytest.mark.parametrize("kw,why", [
  (dict(cruise_on=False), "cruise_off"),
  (dict(lead_d=30.), "lead"),
  (dict(lane_changing=True), "lane_change"),
  (dict(brake=True), "braking"),
])
def test_regen_blocked_by_each_rule(tmp_path, kw, why):
  rec = frame(make(tmp_path), 0., **regen_kw(), **kw)
  assert rec["lever"] == "regen" and rec["blocked"] == why and "cue" not in rec


def test_regen_blocked_slow(tmp_path):
  rec = frame(make(tmp_path), 0., v=14. * MPH, k=cr.A_LAT / 9., d=25.)
  assert rec["lever"] == "regen" and rec["blocked"] == "slow"


def test_lead_beyond_three_seconds_does_not_block(tmp_path):
  rec = frame(make(tmp_path), 0., **regen_kw(), lead_d=13.4 * 3.5)
  assert rec.get("blocked") is None


def test_one_cue_per_curve(tmp_path, quiet):
  c = make(tmp_path)
  v, vt = 13.4, math.sqrt(cr.A_LAT * 25.)
  p = cr.choose(v, vt, 80.)
  d_cue = 80. - p["cancel_in_m"] + 2.   # inside the cue window, 2 m before the latest cancel
  first = frame(c, 0., v=v, k=1. / 25., d=d_cue)
  assert first.get("cue") is True and c.curve["cued"]
  again = frame(c, 0.05, v=v, k=1. / 25., d=d_cue - 0.6)
  assert again["blocked"] == "cued"
  # the curve closes, the next one may cue again
  for i in range(50):
    frame(c, 0.1 + 0.05 * i, v=v, k=0., d=0.)
  assert c.curve is None and quiet.bus and quiet.bus[-1]["cued"]
  assert frame(c, 10., v=v, k=1. / 25., d=d_cue).get("cue") is True


# ---- regen check ----

def test_check_ok_on_strong_regen():
  ch = RegenCheck()
  assert ch.on_cancel(0., 13.4, "driver") is None
  assert ch.update(0.1, -0.4) is None
  assert ch.update(0.2, -1.2)["result"] == "ok" and not ch.epedal_off


def test_check_marks_epedal_off_on_weak_decel_for_the_drive(tmp_path):
  c = make(tmp_path)
  frame(c, 0., k=0., d=0.)
  frame(c, 0.05, k=0., d=0., cruise_on=False, a_ego=-0.2)   # his own cancel, e-Pedal off
  for i in range(2, 13):
    frame(c, 0.05 * i, k=0., d=0., cruise_on=False, a_ego=-0.3)
  assert c.check.epedal_off and c.check.chime
  # later curves: regen is never used again this drive, even after a strong cancel
  frame(c, 5., k=0., d=0.)
  frame(c, 5.05, k=0., d=0., cruise_on=False, a_ego=-1.8)
  frame(c, 5.1, k=0., d=0., cruise_on=False, a_ego=-1.8)
  assert c.check.epedal_off
  rec = frame(c, 6., **regen_kw())
  assert rec["lever"] == "regen" and rec["blocked"] == "epedal_off"


@pytest.mark.parametrize("kw", [dict(brake=True), dict(gas=True), dict(v=8. * MPH)])
def test_check_skips_cancels_that_cant_tell(kw):
  ch = RegenCheck()
  v = kw.pop("v", 13.4)
  assert ch.on_cancel(0., v, "driver", **kw)["result"] == "skipped"
  assert ch.update(1., 0.) is None and not ch.epedal_off


def test_check_gas_during_window_is_skipped():
  ch = RegenCheck()
  ch.on_cancel(0., 13.4, "driver")
  assert ch.update(0.1, 0.2, gas=True)["result"] == "skipped" and not ch.epedal_off


# ---- gate ----

def test_gate_closed_never_outputs_a_button(tmp_path):
  c = make(tmp_path, live=False)
  v, vt = 13.4, math.sqrt(cr.A_LAT * 25.)
  d_cue = 80. - cr.choose(v, vt, 80.)["cancel_in_m"] + 2.
  cases = [dict(v=13.4, k=1. / 50., d=300.), dict(v=v, k=1. / 25., d=d_cue), dict(v=13.4, k=1. / 4., d=30.)]
  for i, kw in enumerate(cases * 20):
    rec = frame(c, 0.05 * i, **kw)
    assert c.set_speed_out is None and c.cancel_out is False and rec["live"] is False


def test_gate_open_outputs(tmp_path):
  c = make(tmp_path, live=True)
  frame(c, 0., v=13.4, k=1. / 50., d=300., v_cruise=14.)
  assert c.set_speed_out is not None and c.set_speed_out <= 14.


def test_flag_off_does_nothing(tmp_path, quiet):
  (tmp_path / "curve_regen_off").write_text("")
  c = make(tmp_path, live=True)
  assert frame(c, 0., **regen_kw()) is None and not quiet.logs and c.set_speed_out is None


# ---- curve sources ----

def write_match(path, wall, p_ahead=None, steps=()):
  p = p_ahead if p_ahead is not None else [ll(100. + 10. * k) for k in range(41)]
  path.write_text(json.dumps({"rid": "r1", "ts": wall, "idx": 10, "along_m": 100., "steps_ahead": list(steps),
                              "p_ahead": p}))
  return path


def test_route_absent_uses_plan_only(tmp_path):
  c = CurveRegen(gates=StubGates(), base_dir=str(tmp_path), match_path=str(tmp_path / "match.json"))
  assert c.route.ahead(10., 0., WALL) is None
  rec = frame(c, 0., v=13.4, k=1. / 50., d=300.)
  assert rec["src"] == "plan"


def test_route_curve_from_p_ahead(tmp_path):
  # 200 m north, then a right angle east: the corner 200 m ahead of the car
  pts = [ll(300. + 10. * k) for k in range(21)] + [ll(500., 10. * k) for k in range(1, 21)]
  rc = cr.RouteCurve(str(write_match(tmp_path / "match.json", WALL, pts)))
  k, d = rc.ahead(0., 0., WALL)
  assert d == pytest.approx(200., abs=10.) and k > 0.05
  rc = cr.RouteCurve(str(tmp_path / "match.json"))
  assert rc.ahead(10., 0., WALL + 1.)[1] == pytest.approx(190., abs=10.)   # 1 s on at 10 m/s
  c = make(tmp_path)
  rec = frame(c, 0., v=13.4, k=0.001, d=50., route=(k, d))
  assert rec["src"] == "route"


def test_route_stale_match_ignored(tmp_path):
  rc = cr.RouteCurve(str(write_match(tmp_path / "match.json", WALL)))
  assert rc.ahead(0., 0., WALL + cr.ROUTE_STALE_S + 0.1) is None
  assert cr.RouteCurve(str(write_match(tmp_path / "m2.json", WALL, []))).ahead(0., 0., WALL) is None


def test_route_file_stat_at_most_2hz(tmp_path):
  path = tmp_path / "match.json"
  rc = cr.RouteCurve(str(path))
  assert rc.ahead(0., 0., WALL) is None
  write_match(path, WALL)
  assert rc.ahead(0., 0.2, WALL) is None          # not looked at again yet
  assert rc.ahead(0., 0.5, WALL) is not None


def test_no_route_turn_matcher_in_curve_regen():
  src = open(cr.__file__).read()
  assert "RouteTurn" not in src and "_usable" not in src and ".match(" not in src


def test_bus_record_has_plan_and_driver(tmp_path, quiet):
  c = make(tmp_path)
  frame(c, 0., v=13.4, k=1. / 50., d=300.)
  frame(c, 1., v=13.0, k=1. / 50., d=290., brake=True, a_ego=-1.5)
  for i in range(50):
    frame(c, 2. + 0.05 * i, v=10., k=0., d=0.)
  rec = quiet.bus[-1]
  assert rec["levers"] == ["set_speed"] and rec["src"] == "plan"
  assert rec["driver"]["brake"]["t"] == 1. and rec["driver"]["peak_decel"] == 1.5


# ---- chimes ----

WARN = dict(v=13.4, k=1. / 4., d=30.)   # even regen can't get there


def warn_chimes(c, t0, n=10):
  out = 0
  for i in range(n):
    assert frame(c, t0 + 0.05 * i, **WARN)["lever"] == "warn"
    if c.warn_chime:
      c.warn_chime = False
      out += 1
  return out


@pytest.mark.parametrize("live", [False, True])
def test_warn_chimes_once_per_curve_gate_or_not(tmp_path, live):
  c = make(tmp_path, live=live)
  assert warn_chimes(c, 0.) == 1
  for i in range(50):
    frame(c, 1. + 0.05 * i, k=0., d=0.)
  assert c.curve is None
  assert warn_chimes(c, 10.) == 1


def test_regen_off_chimes_once_per_drive(tmp_path):
  c = make(tmp_path)
  chimes = 0
  for t0 in (0., 5.):   # two weak cancels
    frame(c, t0, k=0., d=0.)
    for i in range(1, 13):
      frame(c, t0 + 0.05 * i, k=0., d=0., cruise_on=False, a_ego=-0.3)
      if c.check.chime:
        c.check.chime = False
        chimes += 1
  assert c.check.epedal_off and chimes == 1


def test_flag_off_is_silent(tmp_path):
  (tmp_path / "curve_regen_off").write_text("")
  c = make(tmp_path, live=True)
  for i in range(10):
    assert frame(c, 0.05 * i, **WARN) is None
  frame(c, 1., k=0., d=0.)
  for i in range(1, 13):
    frame(c, 1. + 0.05 * i, k=0., d=0., cruise_on=False, a_ego=-0.3)
  assert not c.warn_chime and not c.check.chime and not c.check.epedal_off



# ---- intersection turns ----

CORNER_PTS = [ll(300. + 10. * k) for k in range(21)] + [ll(500., 10. * k) for k in range(1, 21)]


def corner_match(tmp_path, slug, corner_v=None):
  step = {"i": 3, "slug": slug, "dist_m": 200., "corner_v": corner_v}
  return cr.RouteCurve(str(write_match(tmp_path / "match.json", WALL, CORNER_PTS, [step])))


@pytest.mark.parametrize("slug", ["turn-right", "turn-left", "sharp-right", "slight-left"])
def test_intersection_turn_is_not_a_curve(tmp_path, slug):
  rc = corner_match(tmp_path, slug)
  assert rc.ahead(0., 0., WALL)[0] < 1e-6                 # only the straight legs left
  assert rc.corner(0., 0., WALL) == (pytest.approx(cr.CORNER_V), pytest.approx(200.))


@pytest.mark.parametrize("slug", ["ramp-right", "fork-left", "keep-right"])
def test_ramps_and_forks_still_curves(tmp_path, slug):
  rc = corner_match(tmp_path, slug)
  k, d = rc.ahead(0., 0., WALL)
  assert k > 0.05 and d == pytest.approx(200., abs=10.)
  assert rc.corner(0., 0., WALL) is None


def test_corner_target_default_then_learned(tmp_path):
  assert corner_match(tmp_path, "turn-right").corner(0., 0., WALL)[0] == pytest.approx(15. * MPH)
  rc = corner_match(tmp_path, "turn-right", corner_v=20. * MPH)
  assert rc.corner(10., 0., WALL + 1.) == (pytest.approx(20. * MPH), pytest.approx(190.))


def test_corner_behind_the_car_is_gone(tmp_path):
  assert corner_match(tmp_path, "turn-right").corner(201., 0., WALL + 1.) is None


def test_corner_picks_lever_toward_corner_speed(tmp_path, quiet):
  c = make(tmp_path)
  rec = frame(c, 0., v=20., k=0., d=100., plan=None, corner=(15. * MPH, 300.))
  assert rec["src"] == "corner" and rec["lever"] == "set_speed" and rec["v_target"] == pytest.approx(15. * MPH, abs=0.01)
  c = make(tmp_path)
  rec = frame(c, 0., v=20., plan=None, corner=(15. * MPH, 30.))
  assert rec["src"] == "corner" and rec["lever"] == "warn" and rec["chime"] == "Turn ahead, slow to 15 mph"
  # already at corner speed: nothing
  assert frame(make(tmp_path), 0., v=6., plan=None, corner=(15. * MPH, 30.)) is None


def test_harder_of_curve_and_corner_wins(tmp_path):
  rec = frame(make(tmp_path), 0., v=20., k=1. / 50., d=60., corner=(15. * MPH, 300.))
  assert rec["src"] == "plan"
  rec = frame(make(tmp_path), 0., v=20., k=1. / 500., d=200., corner=(15. * MPH, 80.))
  assert rec["src"] == "corner"


def test_corner_regen_obeys_the_hard_rules(tmp_path):
  rec = frame(make(tmp_path), 0., v=20., plan=None, corner=(15. * MPH, 120.), lead_d=20.)
  assert rec["lever"] == "regen" and rec["blocked"] == "lead"


# ---- turn slow: live, learned intersection turns only (Mark, Dec 17) ----

MIN_SET = cr.TURN_MIN_SET_MPH * MPH


def drive_turn(ts, v0=40. * MPH, v_cruise=45. * MPH, d0=400., vt=12. * MPH, n=600, dt=0.05, decel=1.0, **kw):
  """A car closing on a learned turn with ProPILOT following the asked set speed at no more than `decel`.
  kw: per-frame overrides, a callable (i, v) -> dict. Returns [(rec, set_speed_out, v)]."""
  v, d, out = v0, d0, []
  for i in range(n):
    extra = kw["each"](i, v) if "each" in kw else {}
    args = dict(now=i * dt, dt=dt, v_ego=v, v_cruise=v_cruise, cruise_on=True, brake=False, gas=False,
                nxt=(vt, d) if d > 0. else None, min_set=MIN_SET)
    args.update(extra)
    rec = ts.update(**args)
    sv = ts.set_speed_out
    out.append((rec, sv, v))
    if sv is not None and sv < v:
      v = max(sv, v - decel * dt)
    d -= v * dt
  return out


def test_turn_set_speed_walks_down_and_never_jumps_or_rises():
  out = drive_turn(cr.TurnSlow())
  svs = [sv for _, sv, _ in out if sv is not None]
  assert svs and min(svs) == pytest.approx(MIN_SET)
  for a, b in zip(svs, svs[1:]):
    assert b <= a + 1e-9                                   # never rises
    assert a - b <= cr.SET_DECEL * 0.05 + 1.0 * 0.05 + 1e-6  # at most the ramp or the car's own slowing per frame


def test_turn_set_speed_never_far_under_the_car():
  for _, sv, v in drive_turn(cr.TurnSlow()):
    if sv is not None:
      assert sv >= v - cr.SET_GAP - 1e-9 and sv >= MIN_SET - 1e-9


def test_turn_set_speed_never_above_the_current_set_speed():
  assert all(sv <= 30. * MPH + 1e-9 for _, sv, _ in drive_turn(cr.TurnSlow(), v0=28. * MPH, v_cruise=30. * MPH)
             if sv is not None)


def test_no_learned_corner_speed_no_action():
  ts = cr.TurnSlow()
  out = drive_turn(ts, vt=None)
  assert all(rec is None and sv is None for rec, sv, _ in out)


def test_turn_slow_needs_cruise_on():
  out = drive_turn(cr.TurnSlow(), each=lambda i, v: {"cruise_on": False})
  assert all(sv is None for _, sv, _ in out) and out[0][0]["blocked"] == "cruise_off"


@pytest.mark.parametrize("pedal", ["gas", "brake"])
def test_driver_pedal_ends_the_plan_for_that_turn(pedal):
  ts = cr.TurnSlow()
  out = drive_turn(ts, n=150, each=lambda i, v: {pedal: i == 40})
  assert out[39][1] is not None
  assert all(sv is None for _, sv, _ in out[40:]) and out[-1][0]["blocked"] == "driver_" + pedal
  # the next turn: the corner ahead jumps away
  rec = ts.update(now=100., dt=0.05, v_ego=30. * MPH, v_cruise=45. * MPH, cruise_on=True, brake=False, gas=False,
                  nxt=(12. * MPH, 300.), min_set=MIN_SET)
  assert "blocked" not in rec and ts.set_speed_out is not None


def test_already_at_corner_speed_nothing():
  ts = cr.TurnSlow()
  assert ts.update(now=0., dt=0.05, v_ego=10. * MPH, v_cruise=25. * MPH, cruise_on=True, brake=False, gas=False,
                   nxt=(12. * MPH, 50.), min_set=MIN_SET) is None and ts.set_speed_out is None


def test_set_speed_at_the_minimum_already_blocks():
  ts = cr.TurnSlow()
  rec = ts.update(now=0., dt=0.05, v_ego=20. * MPH, v_cruise=MIN_SET, cruise_on=True, brake=False, gas=False,
                  nxt=(12. * MPH, 50.), min_set=MIN_SET)
  assert rec["blocked"] == "at_min_set" and ts.set_speed_out is None


def test_corner_passed_ends_the_target_at_once_and_the_turn_after_a_while():
  ts = cr.TurnSlow()
  drive_turn(ts, n=20)
  ts.update(now=2., dt=0.05, v_ego=15. * MPH, v_cruise=45. * MPH, cruise_on=True, brake=False, gas=False, nxt=None,
            min_set=MIN_SET)
  assert ts.set_speed_out is None and ts.turn is not None
  ts.update(now=2. + cr.TURN_GONE_S, dt=0.05, v_ego=15. * MPH, v_cruise=45. * MPH, cruise_on=True, brake=False,
            gas=False, nxt=None, min_set=MIN_SET)
  assert ts.turn is None


def turn_route(nxt):
  class R(NoRoute):
    def next_turn(self, *a):
      return nxt
  return R()


def sm_frame(c, now, v=17., cruise=True, gas=False, brake=False):
  cs = SimpleNamespace(vEgo=v, aEgo=0., cruiseState=SimpleNamespace(enabled=cruise), brakePressed=brake,
                       gasPressed=gas)
  return c.update_turn(now, v_ego=cs.vEgo, v_cruise=20., cruise_on=cruise, brake=brake, gas=gas,
                       nxt=c.route.next_turn())


def test_curve_regen_drives_turn_slow_live_without_the_gate(tmp_path):
  c = make(tmp_path, live=False, route=turn_route((12. * MPH, 200.)))
  frame(c, 0., plan=None)                      # flags read
  sm_frame(c, 0.)
  assert c.turn_slow.set_speed_out is not None


def test_turn_slow_flag_off_does_nothing(tmp_path):
  (tmp_path / "turn_slow_off").write_text("")
  c = make(tmp_path, route=turn_route((12. * MPH, 200.)))
  frame(c, 0., plan=None)
  assert sm_frame(c, 0.) is None and c.turn_slow.set_speed_out is None


def test_turn_slow_failure_is_no_target(tmp_path):
  c = make(tmp_path, route=turn_route((12. * MPH, 200.)))
  frame(c, 0., plan=None)
  sm_frame(c, 0.)
  c.turn_slow.update = lambda *a, **k: 1 / 0
  assert sm_frame(c, 0.05) is None and c.turn_slow.set_speed_out is None


# ---- turn slow: the cancel (2b) ----

def cancel_step(ts, now, v, d, vt=10. * MPH, cruise=True, lead_d=None, cancel_on=True, gas=False, brake=False,
                v_cruise=MIN_SET):
  return ts.update(now=now, dt=0.05, v_ego=v, v_cruise=v_cruise, cruise_on=cruise, brake=brake, gas=gas,
                   nxt=(vt, d), min_set=MIN_SET, lead_d=lead_d, cancel_on=cancel_on)


def approach(ts, v=20. * MPH, d0=120., vt=10. * MPH, n=200, **kw):
  """Roll toward the corner at a steady v (ProPILOT holding its 20 mph floor). Returns [(d, cancel_out)]."""
  out, d = [], d0
  for i in range(n):
    cancel_step(ts, i * 0.05, v, d, vt=vt, **kw)
    out.append((d, ts.cancel_out))
    if ts.cancel_out or d <= 0.:
      break
    d -= v * 0.05
  return out


def test_measured_profile_has_no_step():
  ts = [0.01 * i for i in range(800)]
  a = [cr.cancel_decel(t) for t in ts]
  jerk = max(abs(y - x) / 0.01 for x, y in zip(a, a[1:]))
  assert jerk <= 2.2                       # the measured p95 after a clean cancel
  assert max(a) == pytest.approx(cr.CANCEL_A2) and a[0] == 0.


def test_cancel_at_the_point_the_measured_regen_reaches_the_corner_speed():
  ts = cr.TurnSlow()
  out = approach(ts)
  d_cue = out[-1][0]
  need = cr.cancel_distance(20. * MPH, 10. * MPH)
  assert out[-1][1] and need - 20. * MPH * 0.05 <= d_cue <= need      # the first frame inside, never earlier
  assert not any(c for _, c in out[:-1])
  # on the measured profile from there, the car is at the corner speed at the corner
  v, d, t = 20. * MPH, d_cue, 0.
  while d > 0.:
    v -= cr.cancel_decel(t) * 0.01
    d -= v * 0.01
    t += 0.01
  assert v == pytest.approx(10. * MPH, abs=0.3)


def test_cancel_once_per_turn_held_at_most_hold_s():
  ts = cr.TurnSlow()
  out = approach(ts)
  t0, d = (len(out) - 1) * 0.05, out[-1][0]
  pressed = []
  for i in range(1, 30):
    cancel_step(ts, t0 + 0.05 * i, 20. * MPH, d - i)
    pressed.append(ts.cancel_out)
  assert all(pressed[:9]) and not any(pressed[10:])
  cancel_step(ts, t0 + 20., 20. * MPH, 5.)
  assert not ts.cancel_out                                       # never a second one in the same turn


def test_cancel_stops_pressing_once_cruise_drops():
  ts = cr.TurnSlow()
  out = approach(ts)
  cancel_step(ts, len(out) * 0.05, 20. * MPH, out[-1][0] - 1., cruise=False)
  assert not ts.cancel_out


def test_no_cancel_when_the_set_speed_gets_there():
  assert not any(c for _, c in approach(cr.TurnSlow(), vt=22. * MPH, v=26. * MPH))


def test_no_cancel_above_the_measured_speed_range():
  out = approach(cr.TurnSlow(), v=(cr.CANCEL_MAX_MPH + 1.) * MPH, d0=150.)
  assert not any(c for _, c in out)


def test_no_cancel_with_a_lead_inside_the_regen_stopping_distance():
  stop = cr.cancel_distance(20. * MPH, 0.)
  assert not any(c for _, c in approach(cr.TurnSlow(), lead_d=stop - 1.))
  assert approach(cr.TurnSlow(), lead_d=stop + 1.)[-1][1]


def test_too_late_is_no_cancel():
  ts = cr.TurnSlow()
  need = cr.cancel_distance(20. * MPH, 10. * MPH)
  rec = cancel_step(ts, 0., 20. * MPH, need - cr.CANCEL_LATE_M - 1.)
  assert not ts.cancel_out and rec["cancel_blocked"] == "late"
  assert not any(c for _, c in approach(ts, d0=need - cr.CANCEL_LATE_M - 2.))


@pytest.mark.parametrize("pedal", ["gas", "brake"])
def test_driver_pedal_cancels_the_plan_and_any_cancel(pedal):
  ts = cr.TurnSlow()
  cancel_step(ts, 0., 20. * MPH, 120., **{pedal: True})
  assert not any(c for _, c in approach(ts))
  ts = cr.TurnSlow()
  out = approach(ts)
  cancel_step(ts, len(out) * 0.05, 20. * MPH, out[-1][0] - 1., **{pedal: True})
  assert not ts.cancel_out


def test_no_cancel_flag_off_or_cruise_off():
  assert not any(c for _, c in approach(cr.TurnSlow(), cancel_on=False))
  assert not any(c for _, c in approach(cr.TurnSlow(), cruise=False))


def test_cancel_request_reaches_controlsd_fresh_only(tmp_path):
  from openpilot.sunnypilot.canopy import cruise_cancel as cc
  p = str(tmp_path / "cruise_cancel")
  assert cc.wanted(p) is False                                   # missing
  cc.request(3, p, clock=lambda: 100.)
  assert cc.wanted(p, now=100.1) is True
  assert cc.wanted(p, now=100. + cc.STALE_S + 0.01) is False      # stale: plannerd stopped asking
  (tmp_path / "cruise_cancel").write_text('{"t": ')
  assert cc.wanted(p, now=100.) is False                          # unparsable
  (tmp_path / "cruise_cancel").write_text('{"t": "nan", "turn": 1}')
  assert cc.wanted(p, now=100.) is False


def test_curve_regen_writes_the_request_only_when_cancelling(tmp_path):
  c = CurveRegen(gates=StubGates(False), base_dir=str(tmp_path), route=turn_route(None),
                 cancel_path=str(tmp_path / "cc"))
  frame(c, 0., plan=None)
  need = cr.cancel_distance(20. * MPH, 10. * MPH)
  d, sent = need + 10., None
  for i in range(100):
    c.route = turn_route((10. * MPH, d))
    c.update_turn(i * 0.05, v_ego=20. * MPH, v_cruise=MIN_SET, cruise_on=True, brake=False, gas=False,
                  nxt=c.route.next_turn(), lead_d=None)
    if (tmp_path / "cc").exists():
      sent = d
      break
    d -= 20. * MPH * 0.05
  assert sent is not None and sent <= need


def test_turn_cancel_flag_off_never_writes(tmp_path):
  (tmp_path / "turn_cancel_off").write_text("")
  c = CurveRegen(gates=StubGates(False), base_dir=str(tmp_path), route=turn_route(None),
                 cancel_path=str(tmp_path / "cc"))
  frame(c, 0., plan=None)
  d = 120.
  for i in range(100):
    c.update_turn(i * 0.05, v_ego=20. * MPH, v_cruise=MIN_SET, cruise_on=True, brake=False, gas=False,
                  nxt=(10. * MPH, d), lead_d=None)
    d -= 20. * MPH * 0.05
  assert not (tmp_path / "cc").exists()
