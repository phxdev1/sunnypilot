"""Tests for canopy/mark_line.py: Mark's line next to Canopy's command, logged only, never steering."""
import ast
import json
import math
import os

import pytest

from openpilot.sunnypilot.canopy import mark_line as ml

NODE = (33.4, -111.9)
M = ml.M_PER_DEG
ANG = [None] * 20 + [float(min(200, max(0, 10 * (k - 20)))) for k in range(20, 101)]   # into the turn, 1 m grid
ANG = [None if a is None else (a if k <= 70 else max(0.0, 200 - 10 * (k - 70))) for k, a in enumerate(ANG)]


def lines_file(tmp_path, asof=1000.0, **over):
  ln = dict(id="n|180|270", node=list(NODE), arm_in=180.0, arm_out=270.0, side=1, n=5, d0=0.0, ang=ANG)
  ln.update(over)
  d = {"v": 1, "asof": asof, "s0": -50.0, "ds": 1.0, "lines": [ln]}
  p = tmp_path / "mark_lines.json"
  p.write_text(json.dumps(d))
  return str(p)


def to_gps(x, y, hdg):
  """x east, y north of the node (m) -> (lat, lon, bearing)"""
  return (NODE[0] + y / M, NODE[1] + x / (M * math.cos(math.radians(NODE[0]))), hdg % 360)


def left_turn(r=8.0, v=5.0, dt=0.1):
  """north up the entry road to the node, a left turn of radius r round it, then west: (gps, v) per 0.1 s"""
  out, s = [], -70.0
  while True:
    if s < -r:
      x, y, h = 0.0, s, 0.0
    elif s < -r + math.pi * r / 2:
      a = (s + r) / r
      x, y, h = -r + r * math.cos(a), -r + r * math.sin(a), -math.degrees(a)
    else:
      x, y, h = -r - (s - (-r + math.pi * r / 2)), 0.0, -90.0
      if x < -70:
        break
    out.append((to_gps(x, y, h), v))
    s += v * dt
  return out


def straight_through(v=5.0, dt=0.1):
  return [(to_gps(0.0, -70.0 + k * v * dt, 0.0), v) for k in range(int(140 / (v * dt)))]


class Clock:
  def __init__(self):
    self.t = 0.0

  def __call__(self):
    return self.t


def run(tmp_path, path, cmd=lambda k: 30.0, pressed=False, side=1, lines=None):
  clock = Clock()
  log = tmp_path / "shadow.jsonl"
  sh = ml.MarkLineShadow(lines_path=lines or lines_file(tmp_path), log_path=str(log), clock=clock, wall=lambda: 1001.0,
                         drive_fn=lambda: "drive1")
  out = []
  for k, (gps, v) in enumerate(path):
    clock.t = k * 0.1
    out += sh.step(gps, v, True, cmd(k), 10.0, pressed, side)
  recs = [json.loads(x) for x in log.read_text().splitlines() if x.startswith("{")] if log.exists() else []
  return out, recs, sh


def test_a_left_turn_is_logged_with_marks_line_and_canopys_command(tmp_path):
  # radius 8 round the node: the car comes within 3.3 m of it, which is what Forge's d0 says
  frames, recs, _ = run(tmp_path, left_turn(), lines=lines_file(tmp_path, d0=3.3))
  assert frames and all(f["id"] == "n|180|270" and f["drive"] == "drive1" for f in frames)
  assert frames[0]["s"] == pytest.approx(-(50.0 - 3.3), abs=1.5)
  near = [f for f in frames if abs(f["s"]) < 1.0]
  assert near and all(f["mark"] == pytest.approx(ANG[50], abs=12) for f in near)
  s = [f["s"] for f in frames]
  assert all(b >= a - 0.01 for a, b in zip(s, s[1:], strict=False))     # distance never runs backwards
  assert max(b - a for a, b in zip(s, s[1:], strict=False)) < 1.0      # nor jumps
  assert all(f["mark"] is None or f["mark"] >= 0 for f in frames)      # left turn: positive wheel
  assert all(f["gap"] is None or f["gap"] == pytest.approx(30.0 - f["mark"], abs=0.11) for f in frames)
  passes = [r for r in recs if r["type"] == "pass"]
  assert len(passes) == 1 and passes[0]["why"] == "done" and passes[0]["peak_mark"] == 200.0


def test_a_right_turn_line_logs_a_negative_wheel(tmp_path):
  lines = lines_file(tmp_path, arm_out=90.0, side=-1)
  mirror = [((g[0], 2 * NODE[1] - g[1], (360 - g[2]) % 360), v) for g, v in left_turn()]
  frames, recs, _ = run(tmp_path, mirror, lines=lines, side=-1)
  assert frames and max(f["mark"] for f in frames if f["mark"] is not None) <= 0
  assert min(f["mark"] for f in frames if f["mark"] is not None) == pytest.approx(-200.0)


def test_straight_through_ends_as_through(tmp_path):
  frames, recs, _ = run(tmp_path, straight_through(), side=0)
  passes = [r for r in recs if r["type"] == "pass"]
  assert passes and passes[0]["why"] == "through"
  assert all(f["s"] <= 26 for f in frames)


def test_wrong_entry_road_is_not_a_pass(tmp_path):
  lines = lines_file(tmp_path, arm_in=90.0)   # its entry road is to the east; the car comes from the south
  frames, recs, _ = run(tmp_path, left_turn(), lines=lines)
  assert frames == [] and recs == []


def test_no_lines_stale_or_bad_file_logs_nothing(tmp_path):
  frames, recs, _ = run(tmp_path, left_turn(), lines=str(tmp_path / "missing.json"))
  assert frames == [] and recs == []
  stale = lines_file(tmp_path, asof=1001.0 - ml.STALE_S - 10)
  frames, recs, _ = run(tmp_path, left_turn(), lines=stale)
  assert frames == []
  bad = tmp_path / "bad.json"
  bad.write_text("{not json")
  frames, recs, _ = run(tmp_path, left_turn(), lines=str(bad))
  assert frames == []


def test_gps_loss_ends_the_pass(tmp_path):
  path = left_turn()
  cut = [(g if k < 200 else None, v) for k, (g, v) in enumerate(path)]
  frames, recs, sh = run(tmp_path, cut)
  assert [r["why"] for r in recs if r["type"] == "pass"] == ["gps"]
  assert sh.eps == {}


def test_never_raises_and_returns_nothing_on_garbage(tmp_path):
  sh = ml.MarkLineShadow(lines_path=lines_file(tmp_path), log_path=str(tmp_path / "x.jsonl"))
  assert sh.step(("a", None, object()), 5.0, True, 1.0, 1.0, False) == []
  assert sh.step((float("nan"), 1.0, 2.0), float("nan"), True, None, 1.0, False) == []


def test_log_stops_growing_at_max_bytes(tmp_path, monkeypatch):
  monkeypatch.setattr(ml, "MAX_BYTES", 10)
  log = tmp_path / "shadow.jsonl"
  log.write_text("x" * 20)
  run(tmp_path, left_turn())
  assert log.read_text() == "x" * 20


def test_line_at_interpolates_and_is_none_off_the_grid():
  ln = dict(ang=[0.0, 10.0, None], s0=-1.0, ds=1.0)
  assert ml.line_at(ln, -0.5) == pytest.approx(5.0)
  assert ml.line_at(ln, 0.5) is None
  assert ml.line_at(ln, -2.0) is None


def test_it_cannot_steer():
  # nothing in it can reach an actuator: no messaging, no car, no params, no controls
  src = open(ml.__file__).read()
  mods = set()
  for n in ast.walk(ast.parse(src)):
    if isinstance(n, ast.Import):
      mods |= {a.name for a in n.names}
    elif isinstance(n, ast.ImportFrom):
      mods.add(n.module or "")
  assert mods <= {"json", "math", "os", "time"}


def test_hudd_calls_it_inside_a_try():
  path = os.path.join(os.path.dirname(ml.__file__), "hudd.py")
  tree = ast.parse(open(path).read())
  calls = [n for n in ast.walk(tree) if isinstance(n, ast.Try)
           and any(isinstance(c, ast.Call) and getattr(c.func, "id", None) == "_mark_line_step"
                   for b in n.body for c in ast.walk(b))]
  assert calls
