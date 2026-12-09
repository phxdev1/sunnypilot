import json
import math
import time

from openpilot.sunnypilot.canopy import turn_geometry as tg
from openpilot.sunnypilot.canopy.turn_geometry import TurnGeometry

LAT0, LON0 = 33.4055, -111.9055   # mid-tile, mid-cell
M_LON = tg.M_PER_DEG * math.cos(math.radians(LAT0))
LEFT, RIGHT = 1, -1


def ll(north, east=0.):
  return LAT0 + north / tg.M_PER_DEG, LON0 + east / M_LON


def write_tile(geo_dir, nodes, lat=LAT0, lon=LON0):
  """nodes: [(north, east, [[bearing, flags], ..])] metres from (LAT0, LON0), into the tile holding (lat, lon)"""
  t = tg.tile_of(lat, lon)
  rows = [[*(round(x, 6) for x in ll(n, e)), arms] for n, e, arms in nodes]
  (geo_dir / (t + ".json")).write_text(json.dumps({"v": 1, "tile": t, "names": [], "nodes": rows}))
  return t


def loaded(tmp_path, nodes, **kw):
  g = TurnGeometry(geo_dir=str(tmp_path), **kw)
  write_tile(tmp_path, nodes)
  g.load((math.floor(LAT0 * 100), math.floor(LON0 * 100)))
  return g


# a northbound car 20 m short of each intersection
CROSS = [(0., 0., [[0, 0], [90, 0], [180, 0], [270, 0]])]
SHARP_LEFT = [(0., 0., [[0, 0], [180, 0], [240, 0]])]          # a left of 120 deg
SLIP_RIGHT = [(0., 0., [[0, 0], [45, 0], [180, 0]])]           # a right of 45 deg


def test_map_four_way(tmp_path):
  g = loaded(tmp_path, CROSS)
  lat, lon = ll(-20.)
  assert g.target(lat, lon, 0., RIGHT) == (90., "map")
  assert g.target(lat, lon, 0., LEFT) == (90., "map")


def test_map_turn_of_120_and_slip_of_45(tmp_path):
  lat, lon = ll(-20.)
  assert loaded(tmp_path, SHARP_LEFT).target(lat, lon, 3., LEFT) == (120., "map")
  assert loaded(tmp_path, SLIP_RIGHT).target(lat, lon, 3., RIGHT) == (45., "map")


def test_map_uses_the_entry_road_not_the_gps_heading(tmp_path):
  g = loaded(tmp_path, SHARP_LEFT)
  rot, source = g.target(*ll(-20.), 15., LEFT)   # GPS heading off by 15 deg: still the road's 120
  assert (rot, source) == (120., "map")


def test_map_skips_in_only_and_wrong_side(tmp_path):
  g = loaded(tmp_path, [(0., 0., [[0, 0], [90, tg.IN_ONLY], [180, 0], [300, 0]])])
  lat, lon = ll(-20.)
  assert g.target(lat, lon, 0., RIGHT) == (90., "default"), "a one-way coming at the car is no exit"
  assert g.target(lat, lon, 0., LEFT) == (60., "map")


def test_map_picks_the_habit_exit_among_several(tmp_path):
  g = loaded(tmp_path, [(0., 0., [[0, 0], [45, 0], [100, 0], [180, 0]])])
  lat, lon = ll(-20.)
  assert g.target(lat, lon, 0., RIGHT) == (100., "map"), "nearest 90 with no habit"
  assert g.target(lat, lon, 0., RIGHT, habit=50.) == (45., "map")


def test_map_only_ahead_and_on_the_cars_line(tmp_path):
  lat, lon = ll(-50.)
  assert loaded(tmp_path, CROSS).target(lat, lon, 0., RIGHT)[1] == "default", "50 m short: not yet"
  assert loaded(tmp_path, CROSS).target(*ll(5.), 0., RIGHT)[1] == "map", "under the car"
  assert loaded(tmp_path, CROSS).target(*ll(20.), 0., RIGHT)[1] == "default", "behind the car"
  assert loaded(tmp_path, CROSS).target(*ll(-20., 25.), 0., RIGHT)[1] == "default", "another road"
  tee = [(0., 0., [[0, 0], [90, 0], [270, 0]])]
  assert loaded(tmp_path, tee).target(*ll(-20.), 0., RIGHT)[1] == "default", "no arm the car came in on"


def test_precedence(tmp_path):
  g = loaded(tmp_path, SHARP_LEFT)
  lat, lon = ll(-20.)
  assert g.target(lat, lon, 0., LEFT, route=-100., habit=300.) == (100., "route")
  assert g.target(lat, lon, 0., LEFT, route=None, habit=300.) == (120., "map")
  assert g.target(lat, lon, 0., LEFT, route=30., habit=300.) == (120., "map"), "a route turn the other way"
  bare = TurnGeometry(geo_dir=str(tmp_path / "none"))
  assert bare.target(lat, lon, 0., LEFT, habit=300.) == (60., "habit")
  assert bare.target(lat, lon, 0., LEFT, habit=10.) == (90., "default"), "a habit heading the other way"
  assert bare.target(lat, lon, 0., LEFT) == (90., "default")
  assert bare.target(None, None, None, LEFT) == (90., "default")
  assert bare.target(lat, lon, 0., 0) == (90., "default")


def test_bad_tile_is_default(tmp_path):
  (tmp_path / (tg.tile_of(LAT0, LON0) + ".json")).write_text("{not json")
  g = TurnGeometry(geo_dir=str(tmp_path))
  g.load((math.floor(LAT0 * 100), math.floor(LON0 * 100)))
  assert g.target(*ll(-20.), 0., RIGHT) == (90., "default")


def test_at_most_nine_tiles(tmp_path):
  c = (math.floor(LAT0 * 100), math.floor(LON0 * 100))
  for dy in range(-2, 3):
    for dx in range(-2, 3):
      (tmp_path / f"{c[0] + dy}_{c[1] + dx}.json").write_text(json.dumps({"v": 1, "nodes": []}))
  g = TurnGeometry(geo_dir=str(tmp_path))
  g.load(c)
  assert len(g._tiles) == 9
  g.load((c[0] + 2, c[1] + 2))
  assert len(g._tiles) == 4 and f"{c[0] + 2}_{c[1] + 2}" in g._tiles
  g.load((c[0] + 1, c[1] + 1))
  assert len(g._tiles) == 9


def test_lazy_load_never_blocks(tmp_path):
  started = []

  def slow(path):
    started.append(path)
    time.sleep(0.5)
    return tg.read_tile(path)

  g = TurnGeometry(geo_dir=str(tmp_path), loader=slow)
  write_tile(tmp_path, SHARP_LEFT)
  lat, lon = ll(-20.)
  t0 = time.monotonic()
  g.request(lat, lon)
  first = g.target(lat, lon, 0., LEFT)
  assert time.monotonic() - t0 < 0.1
  assert first == (90., "default"), "nothing loaded yet: the caller gets the last answer"
  for _ in range(100):
    if g.target(lat, lon, 0., LEFT)[1] == "map":
      break
    time.sleep(0.02)
  assert g.target(lat, lon, 0., LEFT) == (120., "map") and started


def test_request_wakes_only_on_tile_change_or_recheck(tmp_path):
  g = TurnGeometry(geo_dir=str(tmp_path))
  wakes = []
  g._start = lambda: None
  g._wake.set = lambda: wakes.append(1)
  g.request(LAT0, LON0, now=0.)
  g.request(*ll(10.), now=1.)
  assert len(wakes) == 1
  g.request(LAT0 + 0.02, LON0, now=2.)
  g.request(LAT0 + 0.02, LON0, now=2. + tg.RECHECK_S)
  assert len(wakes) == 3


def test_changed_tile_is_reread(tmp_path):
  g = loaded(tmp_path, CROSS)
  lat, lon = ll(-20.)
  assert g.target(lat, lon, 3., LEFT) == (90., "map")
  import os
  write_tile(tmp_path, SHARP_LEFT)
  path = tmp_path / (tg.tile_of(LAT0, LON0) + ".json")
  os.utime(path, (time.time() + 5, time.time() + 5))
  g.load((math.floor(LAT0 * 100), math.floor(LON0 * 100)))
  assert g.target(lat, lon, 3., LEFT) == (120., "map")


def test_a_driveway_joint_nearer_than_the_intersection_is_skipped(tmp_path):
  # Dec 9, real tile 3349_-11207: a service road's own node 9 m from the car, beside its line, no arm it came in on
  g = loaded(tmp_path, SHARP_LEFT + [(-12., 4., [[90, 0], [270, 0], [45, 0]])])
  assert g.target(*ll(-20.), 0., LEFT) == (120., "map")
