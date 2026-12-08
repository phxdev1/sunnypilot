import json
import math

import pytest

from openpilot.sunnypilot.canopy import route_turn, route_turn_curve as curve
from openpilot.sunnypilot.canopy.route_turn import RouteTurn
from openpilot.sunnypilot.canopy.tests.test_route_turn import (  # noqa: F401
  WALL, cs, learn_paths, ll, logged, rt, write_nav)


@pytest.fixture(autouse=True)
def bus(monkeypatch):
  out = []
  monkeypatch.setattr(curve, "_publish", out.append)
  return out


def arc(r, left=True, n=200, step=1.):
  """Car-frame path from the car along a circle of radius r: x forward, y left (right when not left)."""
  sign = 1. if left else -1.
  th = [k * step / r for k in range(n)]
  return [r * math.sin(t) for t in th], [sign * r * (1. - math.cos(t)) for t in th]


@pytest.mark.parametrize("r", [15., 50., 200.])
@pytest.mark.parametrize("left", [True, False])
def test_plan_profile_on_a_known_arc(r, left):
  xs, ys = arc(r, left, n=int(80 / 1.) + 1)
  prof = curve.plan_profile(xs, ys)
  want = (1. if left else -1.) / r
  # station 0 sees the straight run-in behind the car, so it is half way to the arc at most
  for k in prof[1:]:
    assert k == pytest.approx(want, rel=0.02)
  assert 0. < prof[0] / want < 1.


def test_straight_is_zero_and_short_plan_is_none():
  prof = curve.plan_profile([float(x) for x in range(0, 100)], [0.] * 100)
  assert prof == [pytest.approx(0., abs=1e-9)] * len(curve.STATIONS_M)
  short = curve.plan_profile([float(x) for x in range(0, 35)], [0.] * 35)
  assert short[:3] == [pytest.approx(0., abs=1e-9)] * 3 and short[3:] == [None] * 4


def test_menger_signs_and_degenerate():
  assert curve.menger((0, 0), (1, 1), (0, 2)) == pytest.approx(1.)     # counter-clockwise, r 1
  assert curve.menger((0, 2), (1, 1), (0, 0)) == pytest.approx(-1.)
  assert curve.menger((0, 0), (0, 0), (1, 1)) is None


def write_arc_nav(path, r, left=False):
  """200 m north, then a quarter circle of radius r, then 200 m on; the maneuver at the arc's middle."""
  sign = 1. if left else -1.
  p = [ll(10. * k) for k in range(21)]
  n = int(math.pi / 2 * r / 2.)
  for k in range(1, n + 1):
    t = k * (math.pi / 2) / n
    p.append(ll(200. + r * math.sin(t), -sign * r * (1. - math.cos(t))))
  end_n, end_e = 200. + r, -sign * r
  p += [ll(end_n, end_e - sign * 10. * k) for k in range(1, 21)]
  d = json.loads(write_nav(path, slug="turn-left" if left else "turn-right").read_text())
  d.update(p=p, steps=[{"i": 0, "a": "depart"}, {"i": 21 + n // 2, "a": "turn-left" if left else "turn-right"}])
  path.write_text(json.dumps(d))
  return path


@pytest.mark.parametrize("left", [True, False])
def test_route_profile_on_a_known_arc(tmp_path, logged, left):
  r = 40.
  rt = RouteTurn(path=str(write_arc_nav(tmp_path / "nav.json", r, left)), base_dir=str(tmp_path))
  rt.refresh(0.)
  start = rt.cum[21]                       # where the arc begins
  prof = curve.profile(rt.xy, rt.cum, start + 5.)
  want = (1. if left else -1.) / r
  for k in prof[1:5]:                      # stations 10-40 m: windows wholly on the arc (it is 63 m)
    assert k == pytest.approx(want, rel=0.03)
  assert curve.profile(rt.xy, rt.cum, 0.)[3] == pytest.approx(0., abs=1e-6)   # the straight run-in


def drive_turn(rt, plan, car=None, live=None):
  """Up to the right turn at 500 m north and 80 m on east at 6 m/s: the desire each frame, and the
  live arrow file after each when given."""
  car, outs, files, now = car or cs(), [], [], 0.
  for north, east, hdg in [(float(n), 0., 0.) for n in range(380, 500, 2)] + \
                          [(500., float(e), 90.) for e in range(2, 80, 2)]:
    now += 0.05
    outs.append(rt.update(car, (*ll(north, east), hdg), 6., False, now=now, wall=WALL, plan_xy=plan))
    if live is not None:
      files.append(live.read_text() if live.exists() else None)
  return outs, files


def test_shadow_publishes_one_record_per_maneuver(tmp_path, logged, bus):
  rt = RouteTurn(path=str(write_nav(tmp_path / "nav.json")), base_dir=str(tmp_path))
  drive_turn(rt, arc(1e6))
  assert len(bus) == 1
  rec = bus[0]
  assert rec["step"] == 1 and rec["slug"] == "turn-right" and rec["frames"] > 0
  # the corner's 10 m chord reads 0.14 1/m against a straight plan; it is reached from ~60 m out
  assert rec["max_gap"] == pytest.approx(0.1414, abs=0.002)
  assert rec["at_m"] in curve.STATIONS_M and abs(rec["at_m"] - rec["dist"]) <= 2.
  assert len(rec["route"].split(",")) == len(rec["plan"].split(",")) == len(curve.STATIONS_M)
  assert "lat" not in rec and "lon" not in rec
  shadow = [(a, k) for a, k in logged if a[0] == curve.BUS_TOPIC]
  assert len(shadow) == 1 and shadow[0][0][1] == "shadow" and shadow[0][0][3] == rec
  turn_logs = [a[3] for a, _ in logged if a[0] == route_turn.FEATURE and a[1] != "none"]
  assert turn_logs and "curve_route" in turn_logs[0] and "curve_plan" in turn_logs[0]


def test_no_plan_no_shadow(rt, logged, bus):
  drive_turn(rt, None)
  assert bus == [] and not [a for a, _ in logged if a[0] == curve.BUS_TOPIC]


def test_shadow_writes_no_control_output(tmp_path, logged, bus):
  """Same drive with no plan, a plan bending the other way, and a garbage plan: the desire every frame,
  the live arrow file and the car state are the same; the shadow only logs and publishes."""
  runs = []
  for k, plan in enumerate((None, arc(20., left=True), ("bad",))):
    live = tmp_path / f"live{k}.json"
    rt = RouteTurn(path=str(write_nav(tmp_path / "nav.json")), base_dir=str(tmp_path), live_path=str(live),
                   learned_path=str(tmp_path / f"learned{k}.json"), passes_path=str(tmp_path / f"passes{k}.jsonl"))
    car = cs()
    before = dict(vars(car))
    outs, files = drive_turn(rt, plan, car, live)
    assert vars(car) == before
    runs.append((outs, files, rt._cancelled, rt.why))
  assert runs[0] == runs[1] == runs[2]
  assert "turnRight" in runs[0][0]
  assert {a[0] for a, _ in logged} <= {route_turn.FEATURE, curve.BUS_TOPIC}
  assert len(bus) == 1      # the opposite-bending plan; none from no plan or the garbage one


def test_shadow_record_needs_a_compared_frame():
  s = curve.Shadow()
  assert s.frame(("r", 1), {}, [None] * 7, [0.] * 7, 30.) is None
  assert s.close() is None
  s.frame(("r", 1), {"step": 1}, [0.01] * 7, [0.] * 7, 30.)
  rec = s.frame(("r", 2), {"step": 2}, [0.02] * 7, [0.] * 7, 20.)
  assert rec["step"] == 1 and rec["max_gap"] == pytest.approx(0.01) and rec["at_m"] == 0. and rec["frames"] == 1
  assert s.close()["step"] == 2
