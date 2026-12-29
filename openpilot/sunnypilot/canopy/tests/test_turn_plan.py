"""Tests for canopy/turn_plan.py: the planned turn from a stop. Shadow only: it logs, it never steers."""
import ast
import json
import math
import os

import numpy as np
import pytest

from openpilot.sunnypilot.canopy import turn_plan as tp

LA0, LO0, DS = 33.38, -111.88, 0.5
R = 8.0


def track(x0=0.0, corner_y=0.0, side=1, r=R, before=45.0, after=40.0):
  """north up x = x0 to the corner, a turn of radius r (left for side 1), then away: xy, heading, mid on the 0.5 m grid"""
  xy, h = [], []
  arc = math.pi * r / 2
  s = -before
  while s <= arc + after + 1e-9:
    if s < 0:
      x, y, a = x0, corner_y + s, math.pi / 2
    elif s < arc:
      t = s / r
      x, y, a = x0 - side * (r - r * math.cos(t)), corner_y + r * math.sin(t), math.pi / 2 + side * t
    else:
      x, y, a = x0 - side * (r + (s - arc)), corner_y + r, math.pi / 2 + side * math.pi / 2
    xy.append((x, y))
    h.append(a)
    s += DS
  mid = int((before + arc / 2) / DS)
  return dict(r="t", xy=np.array(xy), h=np.array(h), mid=mid, tot=side * math.pi / 2)


def lib_of(*passes):
  for i, p in enumerate(passes):
    p["r"] = "d%02d" % i
  return tp.Library(list(passes), LA0, LO0, DS)


class Car:
  """A car that steers exactly as told (curvature, left negative) and reports the GPS a real one would."""

  def __init__(self, lib, x=0.0, y=-120.0, h=math.pi / 2):
    self.lib, self.x, self.y, self.h, self.t = lib, x, y, h, 0.0

  def gps(self):
    return LA0 + self.y / self.lib.my, LO0 + self.x / self.lib.mx, (90 - math.degrees(self.h)) % 360

  def go(self, plan, v, side, seconds, camera=0.0, steer=True, dt=0.05):
    evs, outs = [], []
    for _ in range(int(seconds / dt)):
      self.t += dt
      cam = camera(self) if callable(camera) else camera
      out = plan.step(self.t, v, *self.gps(), True, side, cam, 0.2)
      if plan.ev:
        evs.append(dict(plan.ev))
      outs.append(out)
      c = out if (out is not None and steer) else cam
      self.h += -c * v * dt
      self.x += v * math.cos(self.h) * dt
      self.y += v * math.sin(self.h) * dt
    return evs, outs


def approach(car, plan, side=1, stop_y=-6.0):
  """drive up at 8 m/s with the turn asked for, slow, and stop short of the corner"""
  ev, _ = car.go(plan, 8.0, side, (stop_y - 20 - car.y) / 8.0)
  e2, _ = car.go(plan, 3.0, side, (stop_y - car.y) / 3.0)
  e3, _ = car.go(plan, 0.0, side, 3.0)
  return ev + e2 + e3


def test_from_a_stop_it_follows_his_line_round_the_corner():
  lib = lib_of(track(), track(0.3), track(-0.3))
  car, plan = Car(lib), tp.TurnPlan(lib)
  ev = approach(car, plan)
  assert [e["e"] for e in ev] == ["start", "stopped"]          # rolling under 4 m/s it starts; stopping short ends that
  ev, outs = car.go(plan, 3.0, 1, 30.0)
  assert ev[0]["e"] == "start" and ev[0]["n"] == 3 and ev[0]["side"] == 1
  assert ev[-1]["e"] == "end" and ev[-1]["why"] == "end"
  assert min(o for o in outs if o is not None) < -0.08          # a left is a negative command
  assert abs(tp.wrap(car.h - math.pi)) < math.radians(8)        # it came round to west
  assert abs(car.y - R) < 1.0                                   # in his lane out of the corner
  assert ev[-1]["d"] > 55                                       # and the plan ran to the end of his line


def test_the_plan_is_by_distance_so_a_slower_car_gets_the_same_turn():
  ends = []
  for v in (1.5, 3.5):
    lib = lib_of(track(), track(0.2))
    car, plan = Car(lib), tp.TurnPlan(lib)
    approach(car, plan)
    car.go(plan, v, 1, 60.0 / v)
    ends.append((car.y, car.h))
  assert abs(ends[0][0] - ends[1][0]) < 0.6 and abs(tp.wrap(ends[0][1] - ends[1][1])) < math.radians(5)


def test_it_hands_back_to_the_camera_once_the_camera_sees_the_exit():
  lib = lib_of(track(), track(0.2))
  car, plan = Car(lib), tp.TurnPlan(lib)
  approach(car, plan)
  cam = lambda c: -0.1 if abs(tp.wrap(c.h - math.pi / 2)) > math.radians(40) and abs(tp.wrap(c.h - math.pi)) > 0.05 else 0.0
  ev, outs = car.go(plan, 3.0, 1, 10.0, camera=cam)
  end = [e for e in ev if e["e"] == "end"][0]
  assert end["why"] == "camera" and 35 < end["a"] < 80
  assert plan.handover and plan.state == "done"


def test_camera_disagreeing_in_sign_does_not_take_the_car_back():
  lib = lib_of(track())
  car, plan = Car(lib), tp.TurnPlan(lib)
  approach(car, plan)
  ev, _ = car.go(plan, 3.0, 1, 30.0, camera=0.1, steer=True)
  assert [e for e in ev if e["e"] == "end"][0]["why"] == "end"


def test_right_turn_is_positive_and_needs_right_passes():
  lib = lib_of(track(side=-1), track(0.2, side=-1))
  car, plan = Car(lib), tp.TurnPlan(lib)
  approach(car, plan, side=-1)
  ev, outs = car.go(plan, 3.0, -1, 12.0)
  assert ev[0]["e"] == "start" and max(o for o in outs if o is not None) > 0.08
  car2, plan2 = Car(lib), tp.TurnPlan(lib)
  ev = approach(car2, plan2, side=1)                            # a left asked for where he has only gone right
  assert [e["e"] for e in ev] == ["no_line"]
  ev, outs = car2.go(plan2, 3.0, 1, 5.0)
  assert all(o is None for o in outs)


def test_no_pass_here_means_the_camera_drives_as_today():
  lib = lib_of(track(x0=500.0))
  car, plan = Car(lib), tp.TurnPlan(lib)
  ev = approach(car, plan)
  ev2, outs = car.go(plan, 3.0, 1, 5.0)
  assert "no_line" in [e["e"] for e in ev + ev2]
  assert all(o is None for o in outs) and plan.out is None


def test_a_pass_pointing_another_way_is_not_his_line_here():
  crossing = track()
  crossing["h"] = crossing["h"] + math.radians(40)
  lib = lib_of(crossing)
  car, plan = Car(lib), tp.TurnPlan(lib)
  assert "start" not in [e["e"] for e in approach(car, plan)]


def test_above_four_metres_a_second_it_never_starts():
  lib = lib_of(track())
  car, plan = Car(lib), tp.TurnPlan(lib)
  ev, outs = car.go(plan, 6.0, 1, 25.0)
  assert ev == [] and all(o is None for o in outs)


def test_no_turn_asked_for_nothing_happens():
  lib = lib_of(track())
  car, plan = Car(lib), tp.TurnPlan(lib)
  ev = approach(car, plan, side=0)
  ev2, outs = car.go(plan, 3.0, 0, 10.0)
  assert ev + ev2 == [] and all(o is None for o in outs)


def test_the_bigger_group_of_passes_wins():
  near = [track(corner_y=0.0, r=5.0) for _ in range(1)]          # one pass into a driveway
  far = [track(x0=0.1 * k, corner_y=14.0) for k in range(4)]     # four at the corner beyond it
  lib = lib_of(*(near + far))
  car, plan = Car(lib), tp.TurnPlan(lib)
  approach(car, plan, stop_y=-8.0)
  ev, _ = car.go(plan, 3.0, 1, 1.0)
  assert ev[0]["e"] == "start" and ev[0]["n"] == 4 and ev[0]["others"] == 1


def test_no_gps_track_yet_no_plan():
  lib = lib_of(track())
  car, plan = Car(lib, y=-6.0), tp.TurnPlan(lib)
  ev, outs = car.go(plan, 0.0, 1, 2.0)
  ev2, outs2 = car.go(plan, 2.0, 1, 1.0)
  assert [e["e"] for e in ev + ev2] == ["no_place"] and all(o is None for o in outs + outs2)


def test_turn_request_dropped_before_turning_ends_the_plan():
  lib = lib_of(track())
  car, plan = Car(lib), tp.TurnPlan(lib)
  approach(car, plan, stop_y=-30.0)
  ev, _ = car.go(plan, 2.0, 1, 1.0)
  assert ev[0]["e"] == "start"
  ev, outs = car.go(plan, 2.0, 0, 5.0)
  assert [e for e in ev if e["e"] == "end"][0]["why"] == "dropped" and outs[-1] is None


def test_the_pushed_file_round_trips(tmp_path):
  p = track()
  d = dict(v=1, asof=1, la0=LA0, lo0=LO0, ds=DS, passes=[dict(r="8b", mid=p["mid"], tot=int(round(p["tot"] * 1000)),
           xy=np.round(p["xy"] * 10).astype(int).tolist(), h=np.round(p["h"] * 1000).astype(int).tolist())])
  f = tmp_path / "turn_plans.json"
  f.write_text(json.dumps(d))
  lib = tp.Library.load(str(f))
  assert len(lib.passes) == 1 and abs(lib.passes[0]["xy"] - p["xy"]).max() < 0.06
  head = dict(d)
  one = json.dumps(head.pop("passes")[0], separators=(",", ":"))
  f.write_text(json.dumps(head, separators=(",", ":"))[:-1] + ',"passes":[\n' + one + ",\n" + one + "\n]}")   # as Forge writes it
  assert json.loads(f.read_text())["passes"][1]["r"] == "8b"                 # still one JSON document
  lib2 = tp.Library.load(str(f))
  assert len(lib2.passes) == 2 and abs(lib2.passes[1]["h"] - lib.passes[0]["h"]).max() == 0
  assert tp.Library.load(str(tmp_path / "missing.json")) is None
  f.write_text("{not json")
  assert tp.Library.load(str(f)) is None


class Msg:
  def __init__(self, lat, lon, brg, fused=True):
    self.latitude, self.longitude, self.bearingDeg, self.hasFix, self.fused = lat, lon, brg, True, fused


def shadow_drive(tmp_path, lib_passes, **kw):
  f = tmp_path / "turn_plans.json"
  f.write_text(json.dumps(dict(v=1, asof=1, la0=LA0, lo0=LO0, ds=DS, passes=[
    dict(r="d%d" % i, mid=p["mid"], tot=int(round(p["tot"] * 1000)), xy=np.round(p["xy"] * 10).astype(int).tolist(),
         h=np.round(p["h"] * 1000).astype(int).tolist()) for i, p in enumerate(lib_passes)])))
  clock = [0.0]
  sh = tp.TurnPlanShadow(lib_path=str(f), log_path=str(tmp_path / "shadow.jsonl"), off_path=str(tmp_path / "off"),
                         clock=lambda: clock[0], wall=lambda: 1000.0 + clock[0], threads=False, **kw)
  return sh, clock


def run_shadow(sh, clock, lib, fused=True):
  car = Car(lib)
  rets = []
  for v, secs in ((8.0, 11.0), (3.0, 8.6), (0.0, 2.0), (3.0, 30.0)):
    for _ in range(int(secs / 0.05)):
      clock[0] += 0.05
      rets.append(sh.frame(v, Msg(*car.gps(), fused=fused), 1, 0.0, 0.2))
      c = sh.plan.out if sh.plan.out is not None else 0.0
      car.h += -c * v * 0.05
      car.x += v * math.cos(car.h) * 0.05
      car.y += v * math.sin(car.h) * 0.05
  return rets


def test_shadow_logs_the_turn_and_returns_nothing(tmp_path):
  passes = [track(), track(0.2)]
  sh, clock = shadow_drive(tmp_path, passes)
  rets = run_shadow(sh, clock, tp.Library(passes, LA0, LO0, DS))
  assert set(rets) == {None}
  recs = [json.loads(x) for x in open(tmp_path / "shadow.jsonl")]
  assert recs[0]["e"] == "loaded" and recs[0]["n"] == 2
  kinds = [r.get("e", "frames") for r in recs]
  assert kinds.count("start") == 2 and "stopped" in kinds and kinds[-2:] == ["end", "frames"]
  f = recs[-1]["f"]
  assert len(f) > 50 and all(len(row) == 8 for row in f) and min(row[3] for row in f) < -0.08
  assert sh.errors == 0


def test_shadow_ignores_gps_that_is_not_fused(tmp_path):
  passes = [track()]
  sh, clock = shadow_drive(tmp_path, passes)
  run_shadow(sh, clock, tp.Library(passes, LA0, LO0, DS), fused=False)
  recs = [json.loads(x) for x in open(tmp_path / "shadow.jsonl")]
  assert [r["e"] for r in recs] == ["loaded"]


def test_shadow_off_switch(tmp_path):
  (tmp_path / "off").write_text("")
  sh, clock = shadow_drive(tmp_path, [track()])
  run_shadow(sh, clock, tp.Library([track()], LA0, LO0, DS))
  assert not os.path.exists(tmp_path / "shadow.jsonl") and sh.plan.lib is None


def test_shadow_never_raises_and_gives_up_after_a_few_errors(tmp_path):
  sh, clock = shadow_drive(tmp_path, [track()])
  for _ in range(10):
    clock[0] += 0.05
    assert sh.frame("fast", object(), 1, None, 0.2) is None
  assert sh.errors == 4


def test_shadow_with_no_file_on_the_car(tmp_path):
  clock = [0.0]
  sh = tp.TurnPlanShadow(lib_path=str(tmp_path / "none.json"), log_path=str(tmp_path / "s.jsonl"), off_path=str(tmp_path / "off"),
                         clock=lambda: clock[0], wall=lambda: 5.0, threads=False)
  run_shadow(sh, clock, tp.Library([track()], LA0, LO0, DS))
  recs = [json.loads(x) for x in open(tmp_path / "s.jsonl")]
  assert recs[0]["e"] == "no_file" and all(r["e"] in ("no_file", "no_place") for r in recs) and sh.errors == 0


def test_log_stops_growing_at_the_cap(tmp_path, monkeypatch):
  monkeypatch.setattr(tp, "MAX_BYTES", 10)
  sh, clock = shadow_drive(tmp_path, [track()])
  size = os.path.getsize(tmp_path / "shadow.jsonl")
  run_shadow(sh, clock, tp.Library([track()], LA0, LO0, DS))
  assert os.path.getsize(tmp_path / "shadow.jsonl") == size


def test_modeld_only_logs_it():
  """In modeld the shadow is built once and its frame() is called as a bare statement: nothing it returns is used."""
  here = os.path.dirname(os.path.abspath(__file__))
  src = open(os.path.join(here, "..", "..", "..", "selfdrive", "modeld", "modeld.py")).read()
  tree = ast.parse(src)
  uses = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "TPS"]
  assert len(uses) == 2
  stmts = [n for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and
           isinstance(n.value.func, ast.Attribute) and isinstance(n.value.func.value, ast.Name) and n.value.func.value.id == "TPS"]
  assert len(stmts) == 1 and stmts[0].value.func.attr == "frame"
  assigns = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TPS" for t in n.targets)]
  assert len(assigns) == 1
  call = src[src.index("TPS.frame("):]
  assert "action.desiredCurvature" in call[:400] and "action.desiredCurvature =" not in src[src.index("TPS.frame("):]


def test_the_module_imports_nothing_from_the_car():
  here = os.path.dirname(os.path.abspath(__file__))
  tree = ast.parse(open(os.path.join(here, "..", "turn_plan.py")).read())
  mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | \
         {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
  assert mods <= {"json", "math", "os", "queue", "threading", "time", "numpy"}
