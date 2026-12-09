import itertools
import json

import pytest

from openpilot.sunnypilot.canopy import route_turn, route_turn_learn as learn
from openpilot.sunnypilot.canopy.route_turn import RouteTurn
from openpilot.sunnypilot.canopy.tests.test_route_turn import WALL, cs, ll, write_nav

DAY = 86400.


@pytest.fixture
def published(tmp_path, monkeypatch):
  out = []
  monkeypatch.setattr(learn, "LEARNED_PATH", str(tmp_path / "learned.json"))
  monkeypatch.setattr(learn, "PASSES_PATH", str(tmp_path / "passes.jsonl"))
  monkeypatch.setattr(learn, "_publish", out.append)
  return out


@pytest.fixture
def logged(monkeypatch):
  out = []
  monkeypatch.setattr(route_turn, "_log_decision", lambda *a, **k: out.append((a, k)))
  return out


def make(tmp_path, slug="turn-right"):
  nav = tmp_path / "nav.json"
  if not nav.exists():
    write_nav(nav, slug=slug)
  return RouteTurn(path=str(nav), base_dir=str(tmp_path))


class Car:
  def __init__(self, rt, wall=WALL):
    self.rt, self.now, self.wall = rt, 0., wall

  def step(self, north, east=0., heading=0., car=None, curv=0.):
    self.now += 0.05
    return self.rt.update(car or cs(), (*ll(north, east), heading), 8., False, now=self.now, wall=self.wall,
                          curvature=curv)

  def drive(self, went="right", onset=40., release=20., fight_at=None):
    """Up the 500 m leg to the right turn and through it, his own turn-in from onset metres out."""
    sign = {"left": 1., "right": -1., "straight": 0.}[went]
    outs = {}
    for n in range(300, 501, 5):
      dist = 500 - n
      car = cs(pressed=True, torque=1.) if fight_at is not None and onset < dist <= fight_at else None
      outs[dist] = self.step(n, car=car, curv=sign * 0.02 if dist <= onset else 0.)
    for k in range(5, 76, 5):
      curv = sign * 0.02 if k < release else 0.
      if went == "right":
        self.step(500, east=k, heading=90., curv=curv)
      elif went == "left":
        self.step(500, east=-k, heading=270., curv=curv)
      else:
        self.step(500 + k, curv=0.)
    return outs


def passes(tmp_path):
  return [json.loads(x) for x in (tmp_path / "passes.jsonl").read_text().splitlines()]


def spot(rt):
  return rt.book.spots[learn.spot_key(*ll(500.), 0.)]


def test_pass_record_and_bus_event(tmp_path, published, logged):
  rt = make(tmp_path)
  Car(rt).drive(onset=40., release=20.)
  [rec] = passes(tmp_path)
  assert set(rec) == {"t", "rid", "step", "slug", "lat", "lon", "heading_in", "heading_out", "intent", "went",
                      "onset_m", "fight_m", "release_m", "corner_v", "override", "overrides", "engaged"}
  lat, lon = ll(500.)
  assert (rec["lat"], rec["lon"]) == (round(lat, 4), round(lon, 4))
  assert rec["rid"] == "r1" and rec["step"] == 1 and rec["slug"] == "turn-right" and rec["intent"] == "turnRight"
  assert rec["heading_in"] == 0. and rec["heading_out"] == 90. and rec["went"] == "right"
  assert rec["onset_m"] == 40. and rec["release_m"] == 20. and rec["override"] is False
  assert published == [rec]


def test_override_by_going_the_other_way(tmp_path, published, logged):
  Car(make(tmp_path)).drive(went="left")
  [rec] = passes(tmp_path)
  assert rec["went"] == "left" and rec["override"] and rec["overrides"] == ["went_other_way"]


def test_passes_file_rotates(tmp_path, published, logged, monkeypatch):
  monkeypatch.setattr(learn, "PASSES_MAX_BYTES", 5)
  p = str(tmp_path / "p.jsonl")
  learn.append_pass({"a": 1}, p)
  learn.append_pass({"a": 2}, p)
  assert (tmp_path / "p.jsonl.1").read_text() == '{"a":1}\n'
  assert (tmp_path / "p.jsonl").read_text() == '{"a":2}\n'


def test_onset_ema_moves_earlier_and_later(tmp_path, published, logged):
  rt = make(tmp_path)
  car = Car(rt)
  car.drive(onset=40.)
  assert spot(rt)["onset"] == 40.
  car.drive(onset=80.)                       # turned in before the lean: earlier
  assert spot(rt)["onset"] == pytest.approx(0.3 * 80 + 0.7 * 40)
  car.drive(onset=20.)                       # later
  assert spot(rt)["onset"] == pytest.approx(0.3 * 20 + 0.7 * 52)


def test_early_fight_moves_onset_later(tmp_path, published, logged):
  rt = make(tmp_path)
  car = Car(rt)
  car.drive(onset=100.)
  car.drive(onset=100.)
  outs = car.drive(onset=30., fight_at=90.)  # lean from 100 m, he fights it, his own turn-in at 30
  assert outs[95] == "turnRight" and outs[85] is None
  rec = passes(tmp_path)[-1]
  assert rec["fight_m"] == 90. and "torque_against" in rec["overrides"] and rec["onset_m"] == 30.
  assert spot(rt)["onset"] == pytest.approx(0.3 * 30 + 0.7 * 100)


def test_learned_timing_only_from_two_passes(tmp_path, published, logged):
  car = Car(make(tmp_path))
  outs = car.drive(onset=80.)
  assert outs[35] is None and outs[25] == "turnRight"
  outs = car.drive(onset=80.)                # one pass learned: still computed
  assert outs[35] is None and outs[25] == "turnRight"
  outs = car.drive(onset=80.)
  assert outs[85] is None and outs[75] == "turnRight"
  ctx = [a[3] for a, _ in logged if a[1] == "turnRight"][-1]
  assert ctx["timing"] == "learned" and ctx["direction"] == "computed" and ctx["passes"] == 2
  # loaded at start
  outs = Car(make(tmp_path)).drive(onset=80.)
  assert outs[85] is None and outs[75] == "turnRight"


def test_corner_v_ema_published_from_two_passes(tmp_path, published, logged):
  match = tmp_path / "match.json"
  write_nav(tmp_path / "nav.json", slug="turn-right")
  rt = RouteTurn(path=str(tmp_path / "nav.json"), base_dir=str(tmp_path), match_path=str(match))
  car = Car(rt)
  car.drive()
  assert passes(tmp_path)[-1]["corner_v"] == 8. and spot(rt)["corner_v"] == 8.
  rt.book.spots[learn.spot_key(*ll(500.), 0.)]["corner_v"] = 10.
  car.drive()
  assert spot(rt)["corner_v"] == pytest.approx(0.3 * 8. + 0.7 * 10.)
  car.now += 5.
  car.step(300.)
  [st] = [s for s in json.loads(match.read_text())["steps_ahead"] if s["slug"] == "turn-right"]
  assert st["corner_v"] == pytest.approx(9.4)


def test_corner_v_only_from_two_passes_and_clamped():
  mph = learn.MS_PER_MPH
  assert learn.learned_corner_v({"n": 1, "corner_v": 7.}) is None
  assert learn.learned_corner_v({"n": 2}) is None
  assert learn.learned_corner_v({"n": 2, "corner_v": 7.}) == 7.
  assert learn.learned_corner_v({"n": 2, "corner_v": 1.}) == pytest.approx(8. * mph)
  assert learn.learned_corner_v({"n": 3, "corner_v": 40.}) == pytest.approx(30. * mph)


def test_onset_clamped(tmp_path, published, logged):
  assert learn.learned_onset({"n": 2, "onset": 400.}) == 150.
  assert learn.learned_onset({"n": 2, "onset": 1.}) == 10.
  assert learn.learned_onset({"n": 1, "onset": 60.}) is None


def test_direction_flips_after_two_of_three_and_back(tmp_path, published, logged):
  rt = make(tmp_path)
  car = Car(rt)
  car.drive(went="left")
  assert car.drive(went="left")[20] == "turnRight"      # one the other way: the route's side
  assert car.drive(went="right")[20] == "turnLeft"      # two of two: his side wins
  ctx = [a[3] for a, _ in logged if a[1] == "turnLeft"][-1]
  assert ctx["direction"] == "learned" and ctx["route_desire"] == "turnRight" and ctx["desire"] == "turnLeft"
  assert car.drive(went="left")[20] == "turnRight"      # the route's way pulled it back
  assert car.drive(went="left")[20] == "turnLeft"       # left, right, left: two of three again
  assert spot(rt)["dirs"] == ["right", "left", "left"]


def test_heading_buckets_keep_directions_apart(tmp_path):
  lat, lon = ll(500.)
  assert learn.spot_key(lat, lon, 0.) == learn.spot_key(lat, lon, 350.) == learn.spot_key(lat, lon, 20.)
  assert learn.spot_key(lat, lon, 0.) != learn.spot_key(lat, lon, 180.)
  assert learn.spot_key(lat, lon, 0.) != learn.spot_key(lat, lon, 45.)
  book = learn.SpotBook(str(tmp_path / "l.json"))
  rec = {"went": "left", "onset_m": 80., "release_m": 20.}
  book.learn(learn.spot_key(lat, lon, 0.), rec, "right", WALL)
  book.learn(learn.spot_key(lat, lon, 0.), rec, "right", WALL)
  assert book.get(learn.spot_key(lat, lon, 180.), WALL) is None
  assert learn.learned_side(book.get(learn.spot_key(lat, lon, 180.), WALL), "right") == "right"
  assert learn.learned_side(book.get(learn.spot_key(lat, lon, 0.), WALL), "right") == "left"


def test_spot_decays_after_90_days(tmp_path, published, logged):
  rt = make(tmp_path)
  car = Car(rt)
  car.drive(onset=80.)
  car.drive(onset=80.)
  write_nav(tmp_path / "nav.json", asof=WALL + 91 * DAY)
  later = Car(make(tmp_path), wall=WALL + 91 * DAY)
  outs = later.drive(onset=60.)
  assert outs[35] is None and outs[25] == "turnRight"   # computed again
  s = spot(later.rt)
  assert s["n"] == 1 and s["onset"] == 60.              # starts over


def test_never_skips(tmp_path, published, logged):
  for dirs in itertools.product(["left", "right", "straight"], repeat=3):
    for route_side in ("left", "right"):
      assert learn.learned_side({"n": 3, "dirs": list(dirs)}, route_side) in ("left", "right")
  car = Car(make(tmp_path))
  for _ in range(4):
    outs = car.drive(went="straight")
    assert outs[20] == "turnRight"
  for _ in range(3):
    outs = car.drive(went="left")
  assert outs[20] == "turnLeft"
  assert all(a[3].get("why") != "skip" for a, _ in logged)
  assert "skip" not in json.dumps(car.rt.book.spots)


def test_writes_leave_the_model_loop(monkeypatch):
  """Dec 9: a slow write must never hold modeld's loop; on the car background() returns at once."""
  import time as _t
  from openpilot.sunnypilot.canopy import route_turn_learn as L
  monkeypatch.setattr(L, "SYNC", False)
  done = []
  t0 = _t.monotonic()
  L.background(lambda: (_t.sleep(0.3), done.append(1)))
  assert _t.monotonic() - t0 < 0.02
  for _ in range(100):
    if done:
      break
    _t.sleep(0.01)
  assert done == [1]
