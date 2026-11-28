"""Tests for canopy/lot.py: the area test, the start hold, and every way it ends."""
import json
import math

import pytest

from openpilot.sunnypilot.canopy import lot

CELL = 0.01
LAT, LON = 33.4000, -111.9000   # middle of the test lot


def square(lat, lon, half_deg=0.002):
  pts = [(lon - half_deg, lat - half_deg), (lon + half_deg, lat - half_deg),
         (lon + half_deg, lat + half_deg), (lon - half_deg, lat + half_deg)]
  flat = [int(round(x * 1e5)) for p in pts for x in p]
  return flat + flat[:2]


def make_index(*rings):
  polys = [square(LAT, LON)] if not rings else list(rings)
  cells = {}
  for pid, flat in enumerate(polys):
    lons, lats = flat[0::2], flat[1::2]
    for cy in range(math.floor(min(lats) / 1e5 / CELL), math.floor(max(lats) / 1e5 / CELL) + 1):
      for cx in range(math.floor(min(lons) / 1e5 / CELL), math.floor(max(lons) / 1e5 / CELL) + 1):
        cells.setdefault(f"{cx},{cy}", []).append(pid)
  return {"cell_deg": CELL, "polys": polys, "cells": cells}


class Gps:
  def __init__(self, lat=LAT, lon=LON, fix=True):
    self.latitude, self.longitude, self.hasFix = lat, lon, fix


class CS:
  def __init__(self, gear="drive", steer=0.0):
    self.gearShifter = gear
    self.steeringAngleDeg = steer

  def set(self, gear):
    self.gearShifter = gear


@pytest.fixture
def paths(tmp_path, monkeypatch):
  idx = tmp_path / "lot_index.json"
  live = tmp_path / "lot_live.json"
  log = tmp_path / "lot_parks.jsonl"
  posts, clears = [], []

  def post(*a, **k):
    posts.append((a, k))
    return None

  def clear(source, now=None):
    clears.append(source)
    return True

  bays = tmp_path / "lot_bays.json"
  m = lot.LotMode(path=str(idx), post=post, clear=clear, live_path=str(live), log_path=str(log),
                  bays_path=str(bays))
  return m, idx, live, posts, clears, log, bays


def write_index(path, rings=()):
  path.write_text(json.dumps(make_index(*rings)))


def test_no_index_starts_nothing(paths):
  m, idx, live, posts, _, log, bays = paths
  assert m.update(Gps(), CS(), 3.0, now=1000.0) is False
  assert not m.active and not posts and not live.exists()


def test_corrupt_index_is_a_no_op(paths):
  m, idx, live, posts, _, log, bays = paths
  idx.write_text("{not json")
  assert m.update(Gps(), CS(), 3.0, now=1000.0) is False
  idx.write_text(json.dumps({"polys": "nope", "cells": {}}))
  m._idx_t = -1e9
  assert m.update(Gps(), CS(), 3.0, now=1001.0) is False
  assert not m.active and not posts


def test_index_is_not_loaded_at_speed(paths):
  m, idx, live, posts, _, log, bays = paths
  write_index(idx)
  assert m.update(Gps(), CS(), 40.0, now=1000.0) is False
  assert m.idx is None


def test_outside_the_lot_starts_nothing(paths):
  m, idx, live, posts, _, log, bays = paths
  write_index(idx)
  far = Gps(LAT + 0.05, LON + 0.05)
  for i in range(6):
    assert m.update(far, CS(), 3.0, now=1000.0 + i * 0.5) is False
  assert not m.active and not posts


def test_needs_a_gps_fix(paths):
  m, idx, live, posts, _, log, bays = paths
  write_index(idx)
  for i in range(6):
    assert m.update(Gps(fix=False), CS(), 3.0, now=1000.0 + i * 0.5) is False
  assert not m.active and not posts


def test_starts_only_in_drive(paths):
  m, idx, live, posts, _, log, bays = paths
  write_index(idx)
  for i in range(6):
    assert m.update(Gps(), CS("park"), 3.0, now=1000.0 + i * 0.5) is False
  assert not m.active


def test_starts_after_the_hold_and_shows_the_lot_banner(paths):
  m, idx, live, posts, _, log, bays = paths
  write_index(idx)
  assert m.update(Gps(), CS(), 3.0, now=1000.0) is False
  assert m.update(Gps(), CS(), 3.0, now=1001.0) is False   # inside the 1.5 s hold
  assert m.update(Gps(), CS(), 3.0, now=1001.6) is True
  assert m.active
  kind, info = m.last_event
  assert kind == "start" and info["area"] == 0
  assert posts and posts[0][0] == (lot.SOURCE, lot.TEXT, "lot", lot.BANNER_TIMEOUT_S)
  st = json.loads(live.read_text())
  assert st["active"] is True and "lat" not in st and "lon" not in st


def test_reverse_ends_it_at_once(paths):
  m, idx, live, posts, clears, log, bays = paths
  write_index(idx)
  m.update(Gps(), CS(), 3.0, now=1000.0)
  assert m.update(Gps(), CS(), 3.0, now=1001.6)
  assert m.update(Gps(), CS("reverse"), 2.0, now=1002.0) is True
  assert not m.active and m.last_event[0] == "end" and m.last_event[1]["reason"] == "reverse"
  assert clears == [lot.SOURCE]


def test_park_ends_it(paths):
  m, idx, live, posts, _, log, bays = paths
  write_index(idx)
  m.update(Gps(), CS(), 3.0, now=1000.0)
  m.update(Gps(), CS(), 3.0, now=1001.6)
  assert m.update(Gps(), CS("park"), 0.0, now=1010.0) is True
  assert m.last_event[1]["reason"] == "parked"


def test_speed_over_the_exit_ends_it(paths):
  m, idx, live, posts, _, log, bays = paths
  write_index(idx)
  m.update(Gps(), CS(), 3.0, now=1000.0)
  m.update(Gps(), CS(), 3.0, now=1001.6)
  assert m.update(Gps(), CS(), 9.0, now=1020.0) is True  # 20 mph
  assert m.last_event[1]["reason"] == "drove_off"


def test_leaving_the_area_ends_it_after_the_hold(paths):
  m, idx, live, posts, _, log, bays = paths
  write_index(idx)
  out = Gps(LAT + 0.05, LON + 0.05)
  m.update(Gps(), CS(), 3.0, now=1000.0)
  m.update(Gps(), CS(), 3.0, now=1001.6)
  assert m.update(out, CS(), 3.0, now=1005.0) is False
  assert m.active
  assert m.update(out, CS(), 3.0, now=1007.2) is True
  assert m.last_event[1]["reason"] == "left_lot"


def test_returning_inside_resets_the_out_timer(paths):
  m, idx, live, posts, _, log, bays = paths
  write_index(idx)
  out = Gps(LAT + 0.05, LON + 0.05)
  m.update(Gps(), CS(), 3.0, now=1000.0)
  m.update(Gps(), CS(), 3.0, now=1001.6)
  m.update(out, CS(), 3.0, now=1005.0)
  m.update(Gps(), CS(), 3.0, now=1006.0)   # back inside resets it
  assert m.update(out, CS(), 3.0, now=1007.0) is False
  assert m.active
  assert m.update(out, CS(), 3.0, now=1009.2) is True


def test_point_in_poly_and_hole():
  # the test lot covers the whole square, so a point near its middle is in and one far out is not
  assert lot.point_in_poly(square(LAT, LON), LAT, LON)
  assert not lot.point_in_poly(square(LAT, LON), LAT + 0.01, LON + 0.01)


def rows(log):
  return [json.loads(line) for line in log.read_text().splitlines()]


def test_a_stop_in_the_lot_is_logged_with_the_creep_into_it(paths):
  m, idx, live, posts, _, log, bays = paths
  write_index(idx)
  m.update(Gps(), CS(), 2.2, now=1000.0)
  m.update(Gps(), CS(), 2.2, now=1001.6)                 # start
  for i in range(1, 6):
    m.update(Gps(), CS(), 2.2, now=1001.6 + i)           # 5 s of creep, about 11 m
  for i in range(1, 4):
    assert m.update(Gps(), CS(), 0.0, now=1007 + i) is False   # stopped, logged after 2 s
  r = rows(log)
  assert len(r) == 1 and r[0]["kind"] == "stop"
  assert 9.0 < r[0]["travel_m"] < 13.0
  assert r[0]["lat"] == pytest.approx(LAT) and r[0]["lon"] == pytest.approx(LON)
  assert r[0]["area"] == 0


def test_the_visit_row_counts_stops_and_ends_on_park(paths):
  m, idx, live, posts, _, log, bays = paths
  write_index(idx)
  m.update(Gps(), CS(), 2.2, now=1000.0)
  m.update(Gps(), CS(), 2.2, now=1001.6)
  for i in range(1, 4):
    m.update(Gps(), CS(), 2.2, now=1001.6 + i)           # 3 s, about 6.6 m
  for i in range(1, 4):
    m.update(Gps(), CS(), 0.0, now=1006 + i)             # stop, logged
  assert m.update(Gps(), CS("park"), 0.0, now=1010.0) is True
  r = rows(log)
  assert [x["kind"] for x in r] == ["stop", "visit"]
  assert r[1]["reason"] == "parked" and r[1]["stops"] == 1 and r[1]["dist_m"] > 5


def write_bays(path, lat=LAT, lon=LON, axis=0.0, ident="a0b0"):
  path.write_text(json.dumps({"v": 1, "bays": [{"id": ident, "area": 0, "lat": lat, "lon": lon,
                                                "axis_deg": axis, "visits": 3}]}))


def start(m, now=1000.0):
  m.update(Gps(), CS(), 2.2, now=now)
  assert m.update(Gps(), CS(), 2.2, now=now + 1.6)


def test_cue_fires_once_at_his_learned_stop_point(paths):
  m, idx, live, posts, _, log, bays = paths
  write_index(idx)
  write_bays(bays)
  start(m)
  # 3 m short of the point: nothing yet
  m.update(Gps(LAT - 0.000027, LON), CS(), 1.34, now=1002.0)   # about 3 m south
  assert m.cue is None
  # at the point, creeping forward: one cue
  m.update(Gps(), CS(), 1.34, now=1003.0)
  assert m.cue is not None and m.cue[0] == "full_in" and m.cue[1]["bay"] == "a0b0"
  m.cue = None
  # still there a second later: no second cue for the same bay in this visit
  m.update(Gps(), CS(), 1.34, now=1004.0)
  assert m.cue is None


def test_cue_rearms_after_he_moves_away_and_comes_back(paths):
  m, idx, live, posts, _, log, bays = paths
  write_index(idx)
  write_bays(bays)
  start(m)
  m.update(Gps(), CS(), 1.34, now=1002.0)
  assert m.cue is not None
  m.cue = None
  m.update(Gps(LAT - 0.00006, LON), CS(), 1.34, now=1003.0)     # 6 m away, re-arms
  m.update(Gps(), CS(), 1.34, now=1004.0)
  assert m.cue is not None


def test_no_cue_when_facing_the_wrong_way(paths):
  m, idx, live, posts, _, log, bays = paths
  write_index(idx)
  write_bays(bays, axis=90.0)

  class G2(Gps):
    bearingDeg = 0.0

  start(m)
  m.update(G2(), CS(), 1.34, now=1002.0)
  assert m.cue is None


def test_no_cue_without_a_bay_file(paths):
  m, idx, live, posts, _, log, bays = paths
  write_index(idx)
  start(m)
  m.update(Gps(), CS(), 1.34, now=1002.0)
  assert m.cue is None


def test_no_cue_while_stopped_or_at_speed(paths):
  m, idx, live, posts, _, log, bays = paths
  write_index(idx)
  write_bays(bays)
  start(m)
  m.update(Gps(), CS(), 0.0, now=1002.0)
  assert m.cue is None
  m.update(Gps(), CS(), 5.0, now=1003.0)      # 11 mph
  assert m.cue is None


def test_starts_on_the_manoeuvre_with_no_map_underneath(paths):
  """A pull-in in an unmapped lot: creeping, one stop, the wheel worked. No polygon involved."""
  m, idx, live, posts, _, log, bays = paths
  write_index(idx)
  far = Gps(LAT + 0.05, LON + 0.05)
  t = 1000.0
  for mph_v, steer in ((6.0, 0.0), (4.0, 20.0), (1.5, 35.0), (0.2, 40.0), (2.0, 55.0), (3.0, 70.0),
                       (3.0, 70.0), (3.0, 70.0), (3.0, 70.0)):
    t += 0.6
    m.update(far, CS(steer=steer), mph_v / 2.23694, now=t)
  assert m.active and m.trigger == "maneuver"
  assert posts and posts[0][0][2] == "lot"


def test_a_slow_crawl_with_no_stop_and_no_wheel_does_not_start(paths):
  m, idx, live, posts, _, log, bays = paths
  write_index(idx)
  far = Gps(LAT + 0.05, LON + 0.05)
  t = 1000.0
  for _ in range(12):
    t += 0.6
    assert m.update(far, CS(steer=0.0), 5.0 / 2.23694, now=t) is False
  assert not m.active and not m.trigger


def test_a_slow_stop_without_wheel_work_does_not_start(paths):
  m, idx, live, posts, _, log, bays = paths
  write_index(idx)
  far = Gps(LAT + 0.05, LON + 0.05)
  t = 1000.0
  for mph_v in (6.0, 4.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0):
    t += 0.6
    assert m.update(far, CS(steer=0.0), mph_v / 2.23694, now=t) is False
  assert not m.active


def test_the_stop_row_carries_the_approach_trace(paths):
  m, idx, live, posts, _, log, bays = paths
  write_index(idx)
  write_bays(bays)
  start(m)
  m.update(Gps(), CS(), 1.34, now=1002.6, lane_prob=0.42)
  for i in range(1, 5):
    m.update(Gps(), CS(), 0.0, now=1002 + i, lane_prob=0.11)
  r = rows(log)
  stop = [x for x in r if x["kind"] == "stop"]
  assert stop and len(stop[0]["trace"]) >= 3
  assert all(len(e) == 3 for e in stop[0]["trace"])
  assert any(e[2] is not None and abs(e[2] - 0.42) < 0.01 for e in stop[0]["trace"])


def test_an_unmapped_visit_survives_a_creep_and_ends_on_speed(paths):
  """The 21:54Z bug: with no polygon, leaving was tested as an edge crossing, so every unmapped
  visit died 2 s in. It must last while he creeps and end when he actually drives away."""
  m, idx, live, posts, _, log, bays = paths
  write_index(idx)
  far = Gps(LAT + 0.05, LON + 0.05)
  t = 1000.0
  for mph_v, steer in ((6.0, 0.0), (4.0, 20.0), (1.5, 35.0), (0.2, 40.0), (2.0, 55.0), (3.0, 70.0),
                       (3.0, 70.0), (3.0, 70.0), (3.0, 70.0), (3.0, 70.0)):
    t += 0.6
    m.update(far, CS(steer=steer), mph_v / 2.23694, now=t)
  assert m.active
  for _ in range(6):                       # creeping on, 5 mph, well past the old 2 s exit
    t += 0.6
    assert m.update(far, CS(steer=70.0), 5.0 / 2.23694, now=t) is False
  assert m.active and m.last_event is None
  for _ in range(6):                       # drives off, 12 mph held
    t += 0.6
    m.update(far, CS(steer=0.0), 12.0 / 2.23694, now=t)
  assert not m.active and m.last_event[1]["reason"] == "drove_off"
