import json
import math
import os
from types import SimpleNamespace

import pytest

from openpilot.sunnypilot.canopy import route_turn
from openpilot.sunnypilot.canopy import route_turn_habits as habits
from openpilot.sunnypilot.canopy.route_turn import RouteTurn

LAT0, LON0 = 33.4, -111.8
M_LON = habits.M_PER_DEG * math.cos(math.radians(LAT0))
WALL = 1_800_000_000.
TOD, DAY = habits.context(WALL)


def ll(north, east=0.):
  return [LAT0 + north / habits.M_PER_DEG, LON0 + east / M_LON]


def key(north, pred, hdg=0., east=0.):
  lat, lon = ll(north, east)
  return {"lat": lat, "lon": lon, "hdg": hdg, "n": 9, "pred": pred}


def write_habits(path, keys, asof=WALL - 3600):
  path.write_text(json.dumps({"v": 1, "asof": asof, "keys": keys}))
  return path


def cs(left=False, right=False, pressed=False, torque=0.):
  return SimpleNamespace(leftBlinker=left, rightBlinker=right, steeringPressed=pressed, steeringTorque=torque,
                         leftBlindspot=False, rightBlindspot=False)


@pytest.fixture(autouse=True)
def paths(tmp_path, monkeypatch):
  monkeypatch.setattr(route_turn.learn, "LEARNED_PATH", str(tmp_path / "learned.json"))
  monkeypatch.setattr(route_turn.learn, "PASSES_PATH", str(tmp_path / "passes.jsonl"))
  monkeypatch.setattr(route_turn.learn, "_publish", lambda rec: None)
  monkeypatch.setattr(route_turn, "LIVE_PATH", str(tmp_path / "route_turn_live.json"))
  monkeypatch.setattr(route_turn, "MATCH_PATH", str(tmp_path / "route_turn_match.json"))


@pytest.fixture
def logged(monkeypatch):
  out = []
  monkeypatch.setattr(route_turn, "_log_decision", lambda *a, **k: out.append((a, k)))
  return out


def make(tmp_path, keys, **kw):
  write_habits(tmp_path / "turn_habits.json", keys, **kw)
  return RouteTurn(path=str(tmp_path / "nav.json"), base_dir=str(tmp_path),
                   habits_path=str(tmp_path / "turn_habits.json"))


class Drive:
  def __init__(self, rt):
    self.rt, self.now = rt, 0.

  def at(self, north, v=8., heading=0., east=0., car=None):
    self.now += 0.05
    return self.rt.update(car or cs(), (*ll(north, east), heading), v, False, now=self.now, wall=WALL)


RIGHT = [{"ctx": "*", "dir": "right", "p": 0.9}]


def test_confident_key_leans_in_the_turn_window(tmp_path, logged):
  rt = make(tmp_path, {"K1": key(100., RIGHT)})
  d = Drive(rt)
  assert d.at(0.) is None and rt.why == "far"
  assert d.at(70.) is None and rt.why == "far"     # 90 deg at 8 m/s: 28 m
  assert d.at(75.) == "turnRight"
  assert d.at(110.) == "turnRight"                  # inside the 15 m release
  assert d.at(116.) is None
  a, k = logged[0]
  assert a[0] == "route_turn" and a[1] == "turnRight"
  assert a[3]["source"] == "habit" and a[3]["p"] == 0.9 and a[3]["key"] == "K1" and a[3]["ctx"] == "*"


def test_speed_cap_and_off_line_keys(tmp_path, logged):
  rt = make(tmp_path, {"K1": key(100., RIGHT), "K2": key(300., RIGHT, east=60.), "K3": key(500., RIGHT, hdg=90.)})
  d = Drive(rt)
  assert d.at(80., v=14.) is None and rt.why == "too_fast"
  d = Drive(make(tmp_path, {"K2": key(100., RIGHT, east=60.), "K3": key(100., RIGHT, hdg=90.)}))
  assert d.at(80.) is None and d.rt.why == "missing"


def test_not_below_p_08(tmp_path, logged):
  rt = make(tmp_path, {"K1": key(100., [{"ctx": "*", "dir": "right", "p": 0.79}])})
  d = Drive(rt)
  d.at(0.)
  assert d.at(85.) is None and rt.why == "habit_unsure"


def test_route_active_wins(tmp_path, logged):
  p = [ll(10. * k) for k in range(60)]
  (tmp_path / "nav.json").write_text(json.dumps({"v": 1, "asof": WALL - 60, "active": True, "rid": "r1", "p": p,
                                                 "steps": [{"i": 0, "a": "depart"}]}))
  rt = make(tmp_path, {"K1": key(100., RIGHT)})
  d = Drive(rt)
  d.at(0.)
  assert d.at(85.) is None and rt.why == "no_step"
  assert all(a[3].get("source") != "habit" for a, _ in logged)


def test_context_fallback(tmp_path, logged):
  pred = [{"ctx": f"{TOD}|{DAY}|K0", "dir": "left", "p": 0.95}, {"ctx": "*", "dir": "right", "p": 0.85}]
  keys = {"K0": key(0., []), "K1": key(100., pred)}
  d = Drive(make(tmp_path, keys))
  d.at(-200.)
  d.at(0.)
  assert d.at(85.) == "turnLeft"                    # came through K0: its own context
  d = Drive(make(tmp_path, {"K1": key(100., pred)}))
  d.at(0.)
  assert d.at(85.) == "turnRight"                   # no K0 before it: falls back to "*"
  pred = [{"ctx": f"{TOD}|{DAY}", "dir": "left", "p": 0.9}, {"ctx": "*", "dir": "right", "p": 0.9}]
  d = Drive(make(tmp_path, {"K1": key(100., pred)}))
  d.at(0.)
  assert d.at(85.) == "turnLeft"


def test_context_buckets():
  assert habits.context(1797107400.) == ("mid", "we")     # Sat 2026-12-12 13:30 Phoenix
  assert habits.context(1796739300.) == ("am", "wd")      # Tue 2026-12-08 07:15
  assert habits.context(1796774340.) == ("pm", "wd")      # Tue 2026-12-08 16:59


@pytest.mark.parametrize("asof,why", [(WALL - 15 * 86400., "missing"), (None, "missing")])
def test_stale_or_missing_file(tmp_path, logged, asof, why):
  rt = make(tmp_path, {"K1": key(100., RIGHT)}, asof=asof or WALL)
  if asof is None:
    os.remove(tmp_path / "turn_habits.json")
  d = Drive(rt)
  d.at(0.)
  assert d.at(85.) is None and rt.why == why


def test_setting_off(tmp_path, logged):
  rt = make(tmp_path, {"K1": key(100., RIGHT)})
  (tmp_path / "route_turn_habits_off").write_text("")
  d = Drive(rt)
  d.at(0.)
  assert d.at(85.) is None and rt.why == "missing"


@pytest.mark.parametrize("car,why", [(cs(left=True), "opposite_blinker"), (cs(pressed=True, torque=1.), "torque_against")])
def test_overrides_cancel_and_count_as_passes(tmp_path, logged, car, why):
  rt = make(tmp_path, {"K1": key(100., RIGHT)})
  d = Drive(rt)
  d.at(0.)
  assert d.at(80.) == "turnRight"
  assert d.at(82., car=car) is None and rt.why == why
  assert d.at(85.) is None and rt.why == "cancelled"
  d.at(100.)
  for e in range(5, 80, 5):
    d.at(100., heading=90., east=float(e))
  recs = [json.loads(x) for x in open(tmp_path / "passes.jsonl")]
  assert len(recs) == 1
  assert recs[0]["rid"] == "habit" and recs[0]["step"] == "K1" and recs[0]["intent"] == "turnRight"
  assert recs[0]["went"] == "right" and why in recs[0]["overrides"]


def test_lane_change_and_same_blinker(tmp_path, logged):
  rt = make(tmp_path, {"K1": key(100., RIGHT)})
  d = Drive(rt)
  d.at(0.)
  assert d.at(85., car=cs(right=True)) is None and rt.why == "blinker"
  d.now += 0.05
  assert rt.update(cs(), (*ll(86.), 0.), 8., True, now=d.now, wall=WALL) is None and rt.why == "lane_change"


def test_exit_heading_for_the_side_turned(tmp_path):
  p = write_habits(tmp_path / "h.json", {"k": key(0., [{"ctx": "*", "dir": "left", "p": 0.9, "exit_hdg": 250}]),
                                         "old": key(0., [{"ctx": "*", "dir": "right", "p": 0.9}], east=900.)})
  h = habits.Habits(str(p))
  h.refresh(0.)
  assert h.exit_heading("k", WALL, "left") == 250.
  assert h.exit_heading("k", WALL, "right") is None
  assert h.exit_heading("old", WALL, "right") is None, "a file from before exit_hdg"
  assert h.exit_heading("nope", WALL, "left") is None
