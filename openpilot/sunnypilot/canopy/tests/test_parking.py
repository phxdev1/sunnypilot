"""Tests for canopy/parking.py: one Parking Mode, four ways in, and every way it ends."""
import json
import math
import os
import time

import pytest

from openpilot.sunnypilot.canopy import parking, parking_release

CELL = 0.01
LAT, LON = 33.4000, -111.9000   # middle of the test lot
HOME_HEADING = 0.0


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
  def __init__(self, lat=LAT, lon=LON, fix=True, bearing=HOME_HEADING):
    self.latitude, self.longitude, self.hasFix = lat, lon, fix
    self.bearingDeg = bearing


class CS:
  def __init__(self, gear="drive", steer=0.0):
    self.gearShifter = gear
    self.steeringAngleDeg = steer

  def set(self, gear):
    self.gearShifter = gear


class Ctx:
  pass


@pytest.fixture
def ctx(tmp_path, monkeypatch):
  c = Ctx()
  c.garage = tmp_path / "garage.json"
  c.idx = tmp_path / "lot_index.json"
  c.live = tmp_path / "parking_live.json"
  c.log = tmp_path / "lot_parks.jsonl"
  c.req = tmp_path / "parking_request.json"
  c.bays = tmp_path / "lot_bays.json"
  c.flag = tmp_path / "parking_release_on"
  c.token = tmp_path / "parking_release.json"
  c.posts, c.clears = [], []

  def post(*a, **k):
    c.posts.append((a, k))
    return None

  def clear(source, now=None):
    c.clears.append(source)
    return True

  monkeypatch.setattr(parking_release, "FLAG", str(c.flag))
  monkeypatch.setattr(parking_release, "REQ", str(c.token))
  c.m = parking.Parking(garage_path=str(c.garage), index_path=str(c.idx), bays_path=str(c.bays),
                        request_path=str(c.req), post=post, clear=clear, live_path=str(c.live),
                        log_path=str(c.log))
  c.m.left_origin = True   # these tests arrive at the lot; leaving is tested on its own below (Dec 2)
  c.post, c.clear = post, clear
  return c


def write_index(path, rings=()):
  path.write_text(json.dumps(make_index(*rings)))


def write_garage(path, heading=HOME_HEADING, zone=40.0):
  path.write_text(json.dumps({"lat": LAT, "lon": LON, "heading_deg": heading, "zone_m": zone}))


def write_bays(path, lat=LAT, lon=LON, axis=0.0, ident="a0b0", radius=None):
  bay = {"id": ident, "area": 0, "lat": lat, "lon": lon, "axis_deg": axis, "visits": 3}
  if radius is not None:
    bay["radius_m"] = radius
  path.write_text(json.dumps({"v": 1, "bays": [bay]}))


def tap(path, i=1):
  """One tap on the car screen: the button writes the request with the wall clock."""
  path.write_text(json.dumps({"t": round(time.time(), 3), "n": i}))
  os.utime(path, (1e9 + i, 1e9 + i))


def far():
  return Gps(LAT + 0.05, LON + 0.05)


def start_lot(m, now=1000.0):
  m.update(Gps(), CS(), 2.2, now=now)
  assert m.update(Gps(), CS(), 2.2, now=now + 1.6)


def rows(log):
  return [json.loads(line) for line in log.read_text().splitlines()]


# ---- nothing to go on ---------------------------------------------------------------------

def test_no_files_and_no_gps_starts_nothing(ctx):
  assert ctx.m.update(None, CS(), 3.0, now=1000.0) is False
  assert not ctx.m.active


def test_corrupt_index_is_a_no_op(ctx):
  ctx.idx.write_text("{not json")
  assert ctx.m.update(far(), CS(), 3.0, now=1000.0) is False
  ctx.idx.write_text(json.dumps({"polys": "nope", "cells": {}}))
  ctx.m._idx_t = -1e9
  assert ctx.m.update(far(), CS(), 3.0, now=1001.0) is False
  assert not ctx.m.active and not ctx.posts


def test_index_is_not_loaded_at_speed(ctx):
  write_index(ctx.idx)
  assert ctx.m.update(far(), CS(), 40.0, now=1000.0) is False
  assert ctx.m.idx is None


def test_needs_a_gps_fix(ctx):
  write_index(ctx.idx)
  for i in range(6):
    assert ctx.m.update(Gps(fix=False), CS(), 3.0, now=1000.0 + i * 0.5) is False
  assert not ctx.m.active


# ---- a mapped lot -------------------------------------------------------------------------

def test_outside_the_lot_starts_nothing(ctx):
  write_index(ctx.idx)
  for i in range(6):
    assert ctx.m.update(far(), CS(), 3.0, now=1000.0 + i * 0.5) is False
  assert not ctx.m.active


def test_starts_only_in_drive(ctx):
  write_index(ctx.idx)
  for i in range(6):
    assert ctx.m.update(Gps(), CS("park"), 3.0, now=1000.0 + i * 0.5) is False
  assert not ctx.m.active


def test_starts_after_the_hold_and_shows_one_parking_banner(ctx):
  write_index(ctx.idx)
  m = ctx.m
  assert m.update(Gps(), CS(), 3.0, now=1000.0) is False
  assert m.update(Gps(), CS(), 3.0, now=1001.0) is False   # inside the 1.5 s hold
  assert m.update(Gps(), CS(), 3.0, now=1001.6) is True
  assert m.active and m.where == "lot" and m.trigger == "lot_map"
  kind, info = m.last_event
  assert kind == "start" and info["area"] == 0 and info["why"] == "lot_map"
  assert ctx.posts and ctx.posts[0][0] == (parking.SOURCE, parking.TEXT, parking.STYLE, parking.BANNER_TIMEOUT_S)
  assert parking.STYLE == "parking" and parking.TEXT == "Parking mode"
  st = json.loads(ctx.live.read_text())
  assert st["active"] is True and st["where"] == "lot"
  assert "lat" not in st and "lon" not in st   # the screen never sees a coordinate


def test_reverse_ends_it_at_once(ctx):
  write_index(ctx.idx)
  m = ctx.m
  m.update(Gps(), CS(), 3.0, now=1000.0)
  assert m.update(Gps(), CS(), 3.0, now=1001.6)
  assert m.update(Gps(), CS("reverse"), 2.0, now=1002.0) is True
  assert not m.active and m.last_event[0] == "end" and m.last_event[1]["reason"] == "reverse"
  assert ctx.clears == [parking.SOURCE]


def test_park_ends_it(ctx):
  write_index(ctx.idx)
  start_lot(ctx.m)
  assert ctx.m.update(Gps(), CS("park"), 0.0, now=1010.0) is True
  assert ctx.m.last_event[1]["reason"] == "parked"


def test_speed_over_the_exit_ends_it(ctx):
  write_index(ctx.idx)
  start_lot(ctx.m)
  assert ctx.m.update(Gps(), CS(), 9.0, now=1020.0) is True  # 20 mph
  assert ctx.m.last_event[1]["reason"] == "drove_off"


def test_leaving_the_area_ends_it_after_the_hold(ctx):
  write_index(ctx.idx)
  start_lot(ctx.m)
  assert ctx.m.update(far(), CS(), 3.0, now=1005.0) is False
  assert ctx.m.active
  assert ctx.m.update(far(), CS(), 3.0, now=1007.2) is True
  assert ctx.m.last_event[1]["reason"] == "left_lot"


def test_returning_inside_resets_the_out_timer(ctx):
  write_index(ctx.idx)
  start_lot(ctx.m)
  ctx.m.update(far(), CS(), 3.0, now=1005.0)
  ctx.m.update(Gps(), CS(), 3.0, now=1006.0)   # back inside resets it
  assert ctx.m.update(far(), CS(), 3.0, now=1007.0) is False
  assert ctx.m.active
  assert ctx.m.update(far(), CS(), 3.0, now=1009.2) is True


def test_point_in_poly():
  assert parking.point_in_poly(square(LAT, LON), LAT, LON)
  assert not parking.point_in_poly(square(LAT, LON), LAT + 0.01, LON + 0.01)


# ---- the pull-in itself --------------------------------------------------------------------

def test_starts_on_the_manoeuvre_with_no_map_underneath(ctx):
  """A pull-in in an unmapped lot: creeping, one stop, the wheel worked. No polygon involved."""
  write_index(ctx.idx)
  m = ctx.m
  t = 1000.0
  for mph_v, steer in ((6.0, 0.0), (4.0, 20.0), (1.5, 35.0), (0.2, 40.0), (2.0, 55.0), (3.0, 70.0),
                       (3.0, 70.0), (3.0, 70.0), (3.0, 70.0)):
    t += 0.6
    m.update(far(), CS(steer=steer), mph_v / 2.23694, now=t)
  assert m.active and m.trigger == "maneuver" and m.where == "lot"
  assert ctx.posts and ctx.posts[0][0][2] == "parking"


PULL_IN = ((6.0, 0.0), (4.0, 20.0), (1.5, 35.0), (0.2, 40.0), (2.0, 55.0), (3.0, 70.0),
           (3.0, 70.0), (3.0, 70.0), (3.0, 70.0))


def test_a_turn_from_a_light_after_driving_does_not_start(ctx):
  """Dec 9: it fired mid-intersection. 35 mph, stop at the light, then the wheel worked for the turn."""
  write_index(ctx.idx)
  m = ctx.m
  t = 1000.0
  for _ in range(20):
    t += 0.6
    m.update(far(), CS(steer=0.0), 35.0 / 2.23694, now=t)
  for mph_v, steer in PULL_IN:
    t += 0.6
    m.update(far(), CS(steer=steer), mph_v / 2.23694, now=t)
  assert not m.active


def test_waiting_in_an_intersection_on_a_named_road_does_not_start(ctx):
  """A long red then the turn: the approach is old, but mapd says he is on a public road."""
  write_index(ctx.idx)
  m = ctx.m
  t = 1000.0
  for mph_v, steer in PULL_IN:
    t += 0.6
    m.update(far(), CS(steer=steer), mph_v / 2.23694, now=t, road_name="W Baseline Rd" if t < 1001.0 else None)
  assert not m.active


def test_the_road_name_goes_stale_and_a_lot_pull_in_starts_again(ctx):
  write_index(ctx.idx)
  m = ctx.m
  m.update(far(), CS(), 3.0 / 2.23694, now=1000.0, road_name="W Baseline Rd")
  t = 1000.0 + parking.ROAD_FRESH_S + 1.0
  for mph_v, steer in PULL_IN:
    t += 0.6
    m.update(far(), CS(steer=steer), mph_v / 2.23694, now=t)
  assert m.active and m.trigger == "maneuver"


def test_a_slow_crawl_with_no_stop_and_no_wheel_does_not_start(ctx):
  write_index(ctx.idx)
  t = 1000.0
  for _ in range(12):
    t += 0.6
    assert ctx.m.update(far(), CS(steer=0.0), 5.0 / 2.23694, now=t) is False
  assert not ctx.m.active and not ctx.m.trigger


def test_a_slow_stop_without_wheel_work_does_not_start(ctx):
  write_index(ctx.idx)
  t = 1000.0
  for mph_v in (6.0, 4.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0):
    t += 0.6
    assert ctx.m.update(far(), CS(steer=0.0), mph_v / 2.23694, now=t) is False
  assert not ctx.m.active


def test_an_unmapped_visit_survives_a_creep_and_ends_on_speed(ctx):
  """With no polygon, leaving is a matter of speed, not an edge crossing."""
  write_index(ctx.idx)
  m = ctx.m
  t = 1000.0
  for mph_v, steer in ((6.0, 0.0), (4.0, 20.0), (1.5, 35.0), (0.2, 40.0), (2.0, 55.0), (3.0, 70.0),
                       (3.0, 70.0), (3.0, 70.0), (3.0, 70.0), (3.0, 70.0)):
    t += 0.6
    m.update(far(), CS(steer=steer), mph_v / 2.23694, now=t)
  assert m.active
  for _ in range(6):                       # creeping on, 5 mph, well past a 2 s exit
    t += 0.6
    assert m.update(far(), CS(steer=70.0), 5.0 / 2.23694, now=t) is False
  assert m.active and m.last_event is None
  for _ in range(6):                       # drives off, 12 mph held
    t += 0.6
    m.update(far(), CS(steer=0.0), 12.0 / 2.23694, now=t)
  assert not m.active and m.last_event[1]["reason"] == "drove_off"


# ---- rows for the bay lanes ----------------------------------------------------------------

def test_a_stop_in_the_lot_is_logged_with_the_creep_into_it(ctx):
  write_index(ctx.idx)
  m = ctx.m
  m.update(Gps(), CS(), 2.2, now=1000.0)
  m.update(Gps(), CS(), 2.2, now=1001.6)                 # start
  for i in range(1, 6):
    m.update(Gps(), CS(), 2.2, now=1001.6 + i)           # 5 s of creep, about 11 m
  for i in range(1, 4):
    assert m.update(Gps(), CS(), 0.0, now=1007 + i) is False   # stopped, logged after 2 s
  r = rows(ctx.log)
  assert len(r) == 1 and r[0]["kind"] == "stop"
  assert 9.0 < r[0]["travel_m"] < 13.0
  assert r[0]["lat"] == pytest.approx(LAT) and r[0]["lon"] == pytest.approx(LON)
  assert r[0]["area"] == 0 and r[0]["where"] == "lot" and r[0]["why"] == "lot_map"


def test_the_visit_row_counts_stops_and_ends_on_park(ctx):
  write_index(ctx.idx)
  m = ctx.m
  m.update(Gps(), CS(), 2.2, now=1000.0)
  m.update(Gps(), CS(), 2.2, now=1001.6)
  for i in range(1, 4):
    m.update(Gps(), CS(), 2.2, now=1001.6 + i)           # 3 s, about 6.6 m
  for i in range(1, 4):
    m.update(Gps(), CS(), 0.0, now=1006 + i)             # stop, logged
  assert m.update(Gps(), CS("park"), 0.0, now=1010.0) is True
  r = rows(ctx.log)
  assert [x["kind"] for x in r] == ["stop", "visit"]
  assert r[1]["reason"] == "parked" and r[1]["stops"] == 1 and r[1]["dist_m"] > 5
  assert r[1]["where"] == "lot"


def test_the_stop_row_carries_the_approach_trace(ctx):
  write_index(ctx.idx)
  write_bays(ctx.bays)
  start_lot(ctx.m)
  ctx.m.update(Gps(), CS(), 1.34, now=1002.6, lane_prob=0.42)
  for i in range(1, 5):
    ctx.m.update(Gps(), CS(), 0.0, now=1002 + i, lane_prob=0.11)
  stop = [x for x in rows(ctx.log) if x["kind"] == "stop"]
  assert stop and len(stop[0]["trace"]) >= 3
  assert all(len(e) == 3 for e in stop[0]["trace"])
  assert any(e[2] is not None and abs(e[2] - 0.42) < 0.01 for e in stop[0]["trace"])


# ---- the cue at his own bay ----------------------------------------------------------------

def test_cue_fires_once_at_his_learned_stop_point(ctx):
  write_index(ctx.idx)
  write_bays(ctx.bays)
  start_lot(ctx.m)
  ctx.m.update(Gps(LAT - 0.000027, LON), CS(), 1.34, now=1002.0)   # about 3 m south
  assert ctx.m.cue is None
  ctx.m.update(Gps(), CS(), 1.34, now=1003.0)
  assert ctx.m.cue is not None and ctx.m.cue[0] == "full_in" and ctx.m.cue[1]["bay"] == "a0b0"
  ctx.m.cue = None
  ctx.m.update(Gps(), CS(), 1.34, now=1004.0)                      # one cue per bay per visit
  assert ctx.m.cue is None


def test_cue_rearms_after_he_moves_away_and_comes_back(ctx):
  write_index(ctx.idx)
  write_bays(ctx.bays)
  start_lot(ctx.m)
  ctx.m.update(Gps(), CS(), 1.34, now=1002.0)
  assert ctx.m.cue is not None
  ctx.m.cue = None
  ctx.m.update(Gps(LAT - 0.00006, LON), CS(), 1.34, now=1003.0)     # 6 m away, re-arms
  ctx.m.update(Gps(), CS(), 1.34, now=1004.0)
  assert ctx.m.cue is not None


def test_the_cue_ring_is_the_bay_own_measured_scatter(ctx):
  """A bay learned from 0.5 Hz GPS scatters 2.9 to 3.3 m rms, so 3 m off its mean is still the bay."""
  write_index(ctx.idx)
  write_bays(ctx.bays, radius=4.9)
  start_lot(ctx.m)
  ctx.m.update(Gps(LAT - 0.000027, LON), CS(), 1.34, now=1002.0)   # about 3 m south
  assert ctx.m.cue is not None


def test_a_bay_without_a_radius_keeps_the_old_1_5_m_ring(ctx):
  write_index(ctx.idx)
  write_bays(ctx.bays)
  start_lot(ctx.m)
  ctx.m.update(Gps(LAT - 0.000027, LON), CS(), 1.34, now=1002.0)
  assert ctx.m.cue is None


def test_a_wide_bay_rearms_outside_its_own_ring(ctx):
  """Re-arming inside the ring would chime again on the same approach, on GPS noise alone."""
  write_index(ctx.idx)
  write_bays(ctx.bays, radius=4.9)
  start_lot(ctx.m)
  ctx.m.update(Gps(), CS(), 1.34, now=1002.0)
  assert ctx.m.cue is not None
  ctx.m.cue = None
  ctx.m.update(Gps(LAT - 0.000027, LON), CS(), 1.34, now=1003.0)   # 3 m away, inside the ring
  assert ctx.m.cue is None
  ctx.m.update(Gps(LAT - 0.00008, LON), CS(), 1.34, now=1004.0)   # about 9 m away, outside
  ctx.m.update(Gps(), CS(), 1.34, now=1005.0)
  assert ctx.m.cue is not None


def test_a_radius_beyond_the_cap_is_clamped(ctx):
  from openpilot.sunnypilot.canopy import parking
  write_index(ctx.idx)
  write_bays(ctx.bays, radius=99.0)
  start_lot(ctx.m)
  ctx.m.update(Gps(), CS(), 1.34, now=1002.0)
  assert ctx.m.bays[0]["radius"] == parking.CUE_RADIUS_MAX_M


def test_no_cue_when_facing_the_wrong_way(ctx):
  write_index(ctx.idx)
  write_bays(ctx.bays, axis=90.0)
  start_lot(ctx.m)
  ctx.m.update(Gps(bearing=0.0), CS(), 1.34, now=1002.0)
  assert ctx.m.cue is None


def test_no_cue_while_stopped_or_at_speed(ctx):
  write_index(ctx.idx)
  write_bays(ctx.bays)
  start_lot(ctx.m)
  ctx.m.update(Gps(), CS(), 0.0, now=1002.0)
  assert ctx.m.cue is None
  ctx.m.update(Gps(), CS(), 5.0, now=1003.0)      # 11 mph
  assert ctx.m.cue is None


# ---- his own spot at home -----------------------------------------------------------------

def test_home_spot_starts_when_the_nose_is_right(ctx):
  write_garage(ctx.garage)
  m = ctx.m
  assert m.update(Gps(), CS(), 1.0, now=1000.0) is False    # inside the 1 s hold
  assert m.update(Gps(), CS(), 1.0, now=1001.1) is True
  assert m.active and m.where == "home" and m.trigger == "home_spot"
  assert m.last_event[1]["why"] == "home_spot"
  assert ctx.posts and ctx.posts[0][0][2] == "parking"
  st = json.loads(ctx.live.read_text())
  assert st["where"] == "home" and st["dist_m"] is not None and "lat" not in st


def test_home_spot_needs_the_nose_and_the_zone(ctx):
  write_garage(ctx.garage, heading=180.0)                  # the spot points the other way
  for i in range(4):
    assert ctx.m.update(Gps(bearing=0.0), CS(), 1.0, now=1000.0 + i * 0.5) is False
  assert not ctx.m.active
  write_garage(ctx.garage)
  ctx.m.garage = None
  ctx.m._garage_t = -1e9
  for i in range(3):
    assert ctx.m.update(Gps(LAT + 0.002, LON), CS(), 1.0, now=1010.0 + i * 0.5) is False   # 220 m out
  assert not ctx.m.active


def test_home_ends_past_the_exit_distance(ctx):
  write_garage(ctx.garage)
  ctx.m.update(Gps(), CS(), 1.0, now=1000.0)
  assert ctx.m.update(Gps(), CS(), 1.0, now=1001.1)
  assert ctx.m.update(Gps(LAT + 0.0005, LON), CS(), 1.0, now=1003.0) is False   # 55 m, still home
  assert ctx.m.active
  assert ctx.m.update(Gps(LAT + 0.001, LON), CS(), 1.0, now=1004.0) is True     # 111 m, past EXIT_M
  assert ctx.m.last_event[1]["reason"] == "drove_off"


def test_home_releases_steering_and_a_lot_does_not(ctx):
  ctx.flag.write_text("1")
  write_garage(ctx.garage)
  ctx.m.update(Gps(), CS(), 1.0, now=1000.0)
  assert ctx.m.update(Gps(), CS(), 1.0, now=1001.1) is True
  assert [p[0][0] for p in ctx.posts] == ["parking", "parking_release"]
  token = json.loads(ctx.token.read_text())
  assert token["source"] == "parking"

  write_index(ctx.idx)
  os.remove(ctx.garage)   # a lot that is not also his own spot
  m2 = parking.Parking(garage_path=str(ctx.garage), index_path=str(ctx.idx), bays_path=str(ctx.bays),
                       request_path=str(ctx.req), post=ctx.post, clear=ctx.clear,
                       live_path=None, log_path=None)
  m2.left_origin = True
  start_lot(m2)
  assert m2.where == "lot" and not any(p[0][0] == "parking_release" for p in ctx.posts[2:])


# ---- the tap on the car screen ------------------------------------------------------------

def test_tap_starts_parking_with_no_gps_and_no_files(ctx):
  tap(ctx.req)
  assert ctx.m.update(None, CS(), 1.0, now=1000.0) is True
  assert ctx.m.active and ctx.m.where == "tap" and ctx.m.trigger == "tap"
  assert ctx.posts and ctx.posts[0][0] == ("parking", "Parking mode", "parking", parking.BANNER_TIMEOUT_S)
  assert json.loads(ctx.live.read_text())["where"] == "tap"


def test_tap_again_ends_it(ctx):
  tap(ctx.req, 1)
  assert ctx.m.update(None, CS(), 1.0, now=1000.0) is True
  tap(ctx.req, 2)
  assert ctx.m.update(None, CS(), 1.0, now=1000.1) is False   # same press, inside the gap
  assert ctx.m.active
  tap(ctx.req, 3)
  assert ctx.m.update(None, CS(), 1.0, now=1003.0) is True
  assert not ctx.m.active and ctx.m.last_event[1]["reason"] == "tap"


def test_a_stale_tap_does_nothing(ctx):
  ctx.req.write_text(json.dumps({"t": time.time() - 60.0}))   # from another drive
  assert ctx.m.update(None, CS(), 1.0, now=1000.0) is False
  assert not ctx.m.active


def test_tap_needs_drive_and_parking_speed(ctx):
  tap(ctx.req, 1)
  assert ctx.m.update(None, CS("park"), 0.0, now=1000.0) is False
  tap(ctx.req, 2)
  assert ctx.m.update(None, CS("reverse"), 1.0, now=1001.0) is False
  tap(ctx.req, 3)
  assert ctx.m.update(None, CS(), 8.0, now=1002.0) is False   # 18 mph
  tap(ctx.req, 4)
  assert ctx.m.update(None, CS(), 5.0, now=1003.0) is True    # 11 mph
  assert ctx.m.active and ctx.m.where == "tap"


def test_a_tapped_visit_needs_no_gps(ctx):
  tap(ctx.req)
  assert ctx.m.update(None, CS(), 1.0, now=1000.0) is True
  assert ctx.m.update(None, CS(), 1.0, now=1002.0) is False   # no fix: still his tapped visit
  assert ctx.m.active
  assert ctx.m.update(None, CS("park"), 0.0, now=1003.0) is True
  assert ctx.m.last_event[1]["reason"] == "parked"


def test_tap_visit_ends_when_he_drives_away_from_it(ctx):
  tap(ctx.req)
  assert ctx.m.update(Gps(), CS(), 1.0, now=1000.0) is True
  assert ctx.m.update(Gps(LAT + 0.005, LON), CS(), 1.0, now=1002.0) is True  # 555 m on
  assert not ctx.m.active and ctx.m.last_event[1]["reason"] == "drove_off"


# ---- a tap never cancels a mode the comma started ----------------------------------------------

def test_a_tap_does_not_end_a_lot_mode(ctx):
  """The head unit's Stop puts its camera away; it must not cancel a parking the comma started."""
  write_index(ctx.idx)
  start_lot(ctx.m)
  assert ctx.m.active and ctx.m.where == "lot"
  tap(ctx.req, 1)
  assert ctx.m.update(Gps(), CS(), 2.2, now=1001.7) is False
  assert ctx.m.active and ctx.m.where == "lot"          # still parking
  assert json.loads(ctx.live.read_text())["active"] is True
  # and the visit still ends the way a lot visit ends
  assert ctx.m.update(Gps(), CS("park"), 0.0, now=1004.0) is True
  assert ctx.m.last_event[1]["reason"] == "parked"


def test_a_tap_does_not_end_a_home_spot_mode(ctx):
  write_garage(ctx.garage)
  ctx.m.update(Gps(), CS(), 2.2, now=1000.0)
  assert ctx.m.update(Gps(), CS(), 2.2, now=1001.2) is True
  assert ctx.m.active and ctx.m.where == "home"
  tap(ctx.req, 1)
  assert ctx.m.update(Gps(), CS(), 2.2, now=1001.4) is False
  assert ctx.m.active and ctx.m.where == "home"
  assert ctx.m.update(Gps(), CS("park"), 0.0, now=1003.0) is True
  assert ctx.m.last_event[1]["reason"] == "parked"


def test_a_tap_still_ends_a_tapped_visit(ctx):
  """The one mode his press owns keeps working, so Stop still means something there."""
  tap(ctx.req, 1)
  assert ctx.m.update(None, CS(), 1.0, now=1000.0) is True
  tap(ctx.req, 2)
  assert ctx.m.update(None, CS(), 1.0, now=1000.0 + parking.TAP_GAP_S + 0.1) is True
  assert not ctx.m.active and ctx.m.last_event[1]["reason"] == "tap"


# ---- Dec 2: leaving is not parking --------------------------------------------------------------------


def test_driving_out_of_the_lot_the_drive_started_in_starts_nothing(ctx):
  write_index(ctx.idx, [square(LAT, LON)])
  ctx.m.left_origin = False   # the drive starts here, in the lot
  for t in range(0, 20):
    assert not ctx.m.update(Gps(), CS(), 2.2, now=1000.0 + t)
  assert not ctx.m.active


def test_coming_back_to_that_lot_later_starts_it(ctx):
  write_index(ctx.idx, [square(LAT, LON)])
  ctx.m.left_origin = False
  ctx.m.update(Gps(), CS(), 2.2, now=1000.0)   # started in the lot
  ctx.m.update(far(), CS(), 20.0, now=1100.0)  # drove away
  ctx.m.update(Gps(), CS(), 2.2, now=2000.0)   # came back
  assert ctx.m.update(Gps(), CS(), 2.2, now=2001.6)
  assert ctx.m.active
