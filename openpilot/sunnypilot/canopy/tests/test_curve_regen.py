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
