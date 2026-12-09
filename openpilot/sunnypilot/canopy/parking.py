"""Canopy Parking Mode: one parking interface for the home spot, a lot, or a tap on the screen.

Shadow only. Nothing here steers, brakes or presses a button. It puts "Parking mode" on the comma
screen in amber (canopy/banner.py, style "parking"; the path turns to amber dashes,
mici/onroad/canopy_mode.py) and logs each visit, so a parking planner has a place to start from what
he does. The planner plays a cue as it starts and ends.

One mode, four ways in. Any of these held for its hold starts it, wherever he is:
  home spot: in Drive, under HOME_MAX_MPH, within ZONE_M of /data/canopy/garage.json, nose within
    HEADING_TOL_DEG of the garage heading (GPS bearing, trusted above MIN_BEARING_MPH only).
  mapped lot: in Drive, under LOT_MAX_MPH, inside a mapped parking area
    (/data/canopy/lot_index.json, built on Forge by lotcam/build_index.py).
  manoeuvre: in Drive, under MANEUVER_MAX_MPH and outside any mapped area, a pull-in's shape
    (a stop, the wheel worked, both inside the last MANEUVER_WINDOW_S).
  tap: he taps "Tap to park" on the car screen (mici/onroad/parking_tap.py writes
    /dev/shm/canopy/parking_request.json); starts at once, under TAP_MAX_MPH, no map needed, and a
    second tap ends it. No GPS needed either. A tap never ends a home-spot or mapped-lot mode the
    comma started: those are not his press to make, and the head unit's Stop only puts its camera
    away.

Ends on Park (parked), on Reverse at once (Mark, Nov 26: no blind reverse parking; the mode is
forward-only, nose-in), when he drives off (past the home spot's EXIT_M, over EXIT_MPH, out of the
mapped area for OUT_HOLD_S, or over DROVE_OFF_MPH for DROVE_OFF_S in an unmapped one), and on a
second tap when a tap started it. Steering is released only for the home spot, when
/data/canopy/parking_release_on is set (RULES.md: parking is "you steer", home garage only).

The garage spot is not in the repo: /data/canopy/garage.json
  {"lat": .., "lon": .., "heading_deg": .., "zone_m": 40}
No garage file, no home spot. No lot index, no mapped lot. A tap needs neither.
"""
import collections
import json
import math
import os
import time

from openpilot.sunnypilot.canopy import banner, parking_release

GARAGE_PATH = "/data/canopy/garage.json"
INDEX_PATH = "/data/canopy/lot_index.json"
BAYS_PATH = "/data/canopy/lot_bays.json"            # places he has parked twice, from lotcam/bays.py
REQUEST_PATH = os.path.join(banner.BANNER_DIR, "parking_request.json")  # the tap on the car screen
LOG_PATH = "/data/canopy/lot_parks.jsonl"           # the bay lanes on Forge read this name
LIVE_PATH = os.path.join(banner.BANNER_DIR, "parking_live.json")

SOURCE = "parking"
TEXT = "Parking mode"
STYLE = "parking"
RELEASE_SOURCE = "parking_release"
RELEASE_TEXT = "Parking: you steer"
MS_TO_MPH = 2.23694

# home spot
ZONE_M = 40.0
HOME_EXIT_M = 70.0
HOME_MAX_MPH = 8.0
MIN_BEARING_MPH = 1.5
HEADING_TOL_DEG = 50.0
HOME_HOLD_S = 1.0

# mapped lot and the shape of a pull-in
LOT_MAX_MPH = 12.0       # slow enough to be looking for a space, not driving past the lot
LEAVE_M = 250.0          # Dec 2: within this of where the drive started (and not yet past it) we are leaving, not parking
EXIT_MPH = 18.0          # past this he is back on the road
LOAD_MPH = 20.0          # only parse the index this slow, so it never stalls the planner on a freeway
LOT_HOLD_S = 1.5
OUT_HOLD_S = 2.0
DROVE_OFF_MPH = 8.0      # an unmapped visit has no polygon to leave: sustained speed ends it
DROVE_OFF_S = 3.0
MANEUVER_WINDOW_S = 12.0
MANEUVER_MAX_MPH = 8.0
MANEUVER_STOP_MPH = 0.7
MANEUVER_STEER_DEG = 40.0   # total wheel travel in the window: a bay needs the wheel worked
# Dec 9 (Mark: "way too aggressive", it fired mid-intersection): a stop then a worked wheel is also every turn from a
# light. A pull-in is creeping through a lot, so: no manoeuvre start on a named public road (mapd), and none if he was
# over APPROACH_MAX_MPH at any point in the last APPROACH_S (a turn from a light follows normal driving).
APPROACH_S = 25.0
APPROACH_MAX_MPH = 12.0
ROAD_FRESH_S = 10.0         # a road name seen this recently means he is on a public road
TRACE_HZ = 2.0
TRACE_S = 30.0

# the tap
TAP_MAX_MPH = 15.0       # under EXIT_MPH, so a tap never starts a mode that is already over
TAP_EXIT_M = 400.0
TAP_FRESH_S = 3.0        # a request older than this is not this tap
TAP_GAP_S = 1.5          # a second tap this soon after a start is the same tap, not an end
POLL_S = 0.2

BANNER_TIMEOUT_S = 45.0
REFRESH_S = 20.0
CONFIG_RETRY_S = 30.0
LIVE_HZ = 2.0
STOP_MPH = 0.7           # under this for STOP_HOLD_S is a stop, which is what a finished pull-in looks like
STOP_HOLD_S = 2.0

CUE_RADIUS_M = 1.5       # within this of a bay's learned stop point he is as far in as he was last time
CUE_REARM_M = 4.0
CUE_REARM_PAD_M = 2.5    # re-arm this far outside the radius, so a wide bay cannot chime on noise
CUE_RADIUS_MAX_M = 10.0
CUE_ALIGN_DEG = 35.0
CUE_MAX_MPH = 8.0


def dist_m(lat1, lon1, lat2, lon2) -> float:
  p1, p2 = math.radians(lat1), math.radians(lat2)
  dp, dl = p2 - p1, math.radians(lon2 - lon1)
  a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
  return 2 * 6371000.0 * math.asin(math.sqrt(a))


def angle_diff(a: float, b: float) -> float:
  return abs((a - b + 180.0) % 360.0 - 180.0)


def point_in_poly(flat, lat: float, lon: float) -> bool:
  """Ray cast against a flat [lon_e5, lat_e5, ...] ring that is closed (first point repeated)."""
  inside = False
  n = len(flat) // 2
  x, y = lon * 1e5, lat * 1e5
  j = n - 1
  for i in range(n):
    xi, yi = flat[2 * i], flat[2 * i + 1]
    xj, yj = flat[2 * j], flat[2 * j + 1]
    if (yi > y) != (yj > y) and x < xi + (y - yi) * (xj - xi) / (yj - yi):
      inside = not inside
    j = i
  return inside


def cell_key(idx: dict, lat: float, lon: float) -> str:
  d = idx["cell_deg"]
  return f"{math.floor(lon / d)},{math.floor(lat / d)}"


def area_at(idx: dict, lat: float, lon: float):
  """The polygon id of the parking area containing the point, or None. Never raises."""
  try:
    polys = idx["polys"]
    for pid in idx["cells"].get(cell_key(idx, lat, lon), ()):
      if 0 <= pid < len(polys) and point_in_poly(polys[pid], lat, lon):
        return pid
  except (KeyError, TypeError, ValueError, IndexError):
    pass
  return None


def request_tap(path: str = REQUEST_PATH, wall: float | None = None) -> bool:
  """One tap on a Park control, from the car screen's chip or the head unit over hudd.

  Writes the one-shot request parking.update reads. Freshness is checked there (TAP_FRESH_S), so a
  request left on tmpfs from an earlier drive does nothing. True when it was written.
  """
  try:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    wall = time.time() if wall is None else wall
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
      json.dump({"t": round(wall, 3)}, f, separators=(",", ":"))
    os.replace(tmp, path)
    return True
  except OSError:
    return False


def _gear(car_state) -> str:
  try:
    return str(car_state.gearShifter)
  except Exception:
    return "unknown"


def _float(v, default=0.0) -> float:
  try:
    return float(v)
  except (TypeError, ValueError):
    return default


class Parking:
  """One parking mode. `where` is "home", "lot" or "tap"; `trigger` is why it started."""

  def __init__(self, garage_path: str = GARAGE_PATH, index_path: str = INDEX_PATH,
               bays_path: str | None = BAYS_PATH, request_path: str | None = REQUEST_PATH,
               post=banner.post, clear=banner.clear, live_path: str | None = LIVE_PATH,
               log_path: str | None = LOG_PATH):
    self.garage_path = garage_path
    self.index_path = index_path
    self.bays_path = bays_path
    self.request_path = request_path
    self.live_path = live_path
    self.log_path = log_path
    self._post, self._clear = post, clear

    # home spot
    self.garage = None
    self._garage_t = -1e9
    self._bearing = None
    self.home_dist = None

    # Dec 2: where this drive started, so leaving a lot is not taken for arriving at one
    self.origin = None
    self.origin_area = None
    self.left_origin = False
    # mapped lot
    self.idx = None
    self._idx_t = -1e9
    self.area = None

    # bays
    self.bays = None
    self._bays_t = -1e9
    self.cued = set()
    self.cue = None        # ("full_in", {...}) once per bay per visit, for the caller to play

    # the tap
    self._tap_key = None
    self._tap_t = -1e9

    # run state
    self.active = False
    self.started_at = None
    self.where = None
    self.trigger = None
    self._cand = {}        # trigger -> the monotonic time it first held
    self._out_since = None
    self._fast_since = None
    self._live_t = -1e9
    self._last_post = -1e9
    self._last_now = None
    self._stop_since = None
    self._stop_logged = False
    self._tap_lat = self._tap_lon = None
    self.min_dist = None
    self.travel = self.total = self.stops = self.steer_max = 0.0
    self.trace = collections.deque(maxlen=int(TRACE_S * TRACE_HZ))   # (now, mph, steer_deg, lane_prob)
    self._road_t = None   # last time mapd named the road he is on
    self._trace_t = -1e9
    self.last_event = None  # ("start" | "end", dict) for the caller to log

  # ---- inputs -----------------------------------------------------------------------------

  def _load_garage(self, now):
    if self.garage is not None or now - self._garage_t < CONFIG_RETRY_S:
      return
    self._garage_t = now
    try:
      with open(self.garage_path) as f:
        c = json.load(f)
      self.garage = {"lat": float(c["lat"]), "lon": float(c["lon"]),
                     "heading": float(c["heading_deg"]) % 360.0, "zone": float(c.get("zone_m", ZONE_M))}
    except (OSError, ValueError, KeyError, TypeError):
      self.garage = None

  def _load_index(self, now, mph):
    if self.idx is not None or mph >= LOAD_MPH or now - self._idx_t < CONFIG_RETRY_S:
      return
    self._idx_t = now
    try:
      with open(self.index_path) as f:
        d = json.load(f)
      if isinstance(d, dict) and isinstance(d.get("polys"), list) and isinstance(d.get("cells"), dict):
        self.idx = {"cell_deg": float(d.get("cell_deg", 0.01)), "polys": d["polys"], "cells": d["cells"]}
    except (OSError, ValueError, TypeError):
      self.idx = None

  def _load_bays(self, now, mph):
    """His own bays, loaded once. Missing or bad file means no cue, never a failure."""
    if self.bays is not None or self.bays_path is None or mph >= LOAD_MPH or now - self._bays_t < CONFIG_RETRY_S:
      return
    self._bays_t = now
    bays = []
    try:
      with open(self.bays_path) as f:
        d = json.load(f)
      for b in (d.get("bays") or []) if isinstance(d, dict) else ():
        try:
          bays.append({"id": str(b["id"]), "lat": float(b["lat"]), "lon": float(b["lon"]),
                       "axis": None if b.get("axis_deg") is None else float(b["axis_deg"]),
                       "radius": None if b.get("radius_m") is None else
                       min(CUE_RADIUS_MAX_M, max(CUE_RADIUS_M, float(b["radius_m"])))})
        except (KeyError, TypeError, ValueError):
          continue
    except (OSError, ValueError, TypeError, AttributeError):
      bays = []
    self.bays = bays

  def _tap_request(self, now, wall) -> bool:
    """True once per tap "Tap to park" on the car screen (parking_tap.py writes the request)."""
    if self.request_path is None or now - self._tap_t < POLL_S:
      return False
    self._tap_t = now
    try:
      st = os.stat(self.request_path)
      key = (st.st_mtime_ns, st.st_size)
    except OSError:
      return False
    if key == self._tap_key:
      return False
    self._tap_key = key
    try:
      with open(self.request_path) as f:
        d = json.load(f)
      t = _float(d.get("t"))
    except (OSError, ValueError, TypeError, AttributeError):
      return False
    return abs(wall - t) <= TAP_FRESH_S

  # ---- state out --------------------------------------------------------------------------

  def _live(self, now, wall, force=False, **state):
    """Live parking state for the car screen (hudd sends it as "parking" events). No coordinates."""
    if self.live_path is None or (not force and now - self._live_t < 1.0 / LIVE_HZ):
      return
    self._live_t = now
    try:
      os.makedirs(os.path.dirname(self.live_path), exist_ok=True)
      tmp = self.live_path + ".tmp"
      with open(tmp, "w") as f:
        json.dump(dict(state, t=round(wall, 2)), f, separators=(",", ":"))
      os.replace(tmp, self.live_path)
    except OSError:
      pass

  def _log(self, row: dict) -> None:
    """Append one row to the parking log. Coordinates are his own driving, as the drives keep them."""
    if self.log_path is None:
      return
    try:
      os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
      with open(self.log_path, "a") as f:
        f.write(json.dumps(row, separators=(",", ":")) + "\n")
    except OSError:
      pass

  # ---- detectors --------------------------------------------------------------------------

  def _home_ready(self, d, gear, mph, brg) -> bool:
    """Nose into his own spot: in Drive, slow, close, and pointed the way the spot points."""
    if self.garage is None or d is None:
      return False
    if mph >= MIN_BEARING_MPH and brg is not None:
      self._bearing = float(brg)
    elif d > self.garage["zone"] * 1.5:
      self._bearing = None  # a bearing from out on the street says nothing about the driveway
    nose_ok = self._bearing is not None and angle_diff(self._bearing, self.garage["heading"]) <= HEADING_TOL_DEG
    return gear == "drive" and mph < HOME_MAX_MPH and d <= self.garage["zone"] and nose_ok

  def _home_dist(self, gps):
    self.home_dist = None
    if self.garage is None or gps is None:
      return None
    self.home_dist = dist_m(gps.latitude, gps.longitude, self.garage["lat"], self.garage["lon"])
    return self.home_dist

  def _sample_trace(self, now, mph, steer, lane):
    """Speed, wheel and lane confidence at 2 Hz for the last 20 s, kept for the stop row."""
    if now - self._trace_t < 1.0 / TRACE_HZ:
      return
    self._trace_t = now
    self.trace.append((now, round(mph, 1), round(steer, 0), None if lane is None else round(float(lane), 2)))

  def _leaving(self, gps, here) -> bool:
    """Dec 2: True while the car is still on its way out of where this drive started: inside the lot it started in, or
    within LEAVE_M of the drive's first fix, until it has once been LEAVE_M away. hudd (and this object) starts with
    the car, so the first fix is where the drive began."""
    lat, lon = gps.latitude, gps.longitude
    if self.origin is None:
      self.origin = (lat, lon)
      self.origin_area = here
    if self.left_origin:
      return False
    if self.origin_area is not None and here is not None and here == self.origin_area:
      return True   # still in the lot it started in, however big the lot
    if dist_m(self.origin[0], self.origin[1], lat, lon) > LEAVE_M:
      self.left_origin = True
      return False
    return True

  def _maneuver(self, now) -> bool:
    """The shape of a pull-in: creeping, at least one stop, the wheel worked, all inside the window."""
    if self._road_t is not None and now - self._road_t <= ROAD_FRESH_S:
      return False   # on a named public road: a stop and a turn here is an intersection, not a pull-in
    approach = [e[1] for e in self.trace if now - e[0] <= APPROACH_S]
    if approach and max(approach) > APPROACH_MAX_MPH:
      return False   # he was driving, not creeping through a lot
    win = [e for e in self.trace if now - e[0] <= MANEUVER_WINDOW_S]
    if len(win) < 6:
      return False
    mphs = [e[1] for e in win]
    if min(mphs) > MANEUVER_STOP_MPH or max(mphs) > MANEUVER_MAX_MPH:
      return False
    return sum(abs(win[i][2] - win[i - 1][2]) for i in range(1, len(win))) >= MANEUVER_STEER_DEG

  def _cue_check(self, gps, mph, v_ego):
    """Fire once per bay when the nose reaches where he stopped last time in that bay."""
    if not self.bays or mph >= CUE_MAX_MPH or v_ego < 0.2:
      return
    lat, lon = gps.latitude, gps.longitude
    for b in self.bays:
      # A bay row is the mean of his stops there, and the car logs GPS at about 0.5 Hz, so the stops
      # scatter a few metres around it (measured at 2.9 to 3.3 m rms over four bays from his drives).
      # A fixed 1.5 m ring therefore misses the bay he actually stops in, so the ring is the bay's own
      # measured scatter, and re-arming has to sit outside that or a noisy fix chimes twice.
      radius = b.get("radius") or CUE_RADIUS_M
      rearm = max(CUE_REARM_M, radius + CUE_REARM_PAD_M)
      d = dist_m(lat, lon, b["lat"], b["lon"])
      if d > rearm:
        self.cued.discard(b["id"])
        continue
      if d > radius or b["id"] in self.cued:
        continue
      brg = getattr(gps, "bearingDeg", None)
      if b["axis"] is not None and brg is not None and angle_diff(float(brg), b["axis"]) > CUE_ALIGN_DEG:
        continue
      self.cued.add(b["id"])
      self.cue = ("full_in", {"bay": b["id"], "mph": round(mph, 1), "dist_m": round(d, 2)})
      return

  # ---- run state --------------------------------------------------------------------------

  def _start(self, where, why, now, wall, gps, gear, mph) -> None:
    self.active, self.started_at, self.where, self.trigger = True, now, where, why
    self._cand.clear()
    self._out_since = self._fast_since = None
    self.travel = self.total = self.stops = self.steer_max = 0.0
    self._last_now = now
    self._stop_since = None
    self._stop_logged = False
    self.cued.clear()
    self.cue = None
    self.min_dist = None
    self.area = None
    self._tap_lat = self._tap_lon = None
    if gps is not None and why == "lot_map":
      self.area = area_at(self.idx, gps.latitude, gps.longitude) if self.idx is not None else None
    if gps is not None and where == "tap":
      self._tap_lat, self._tap_lon = gps.latitude, gps.longitude
    self._post(SOURCE, TEXT, STYLE, BANNER_TIMEOUT_S)
    self._last_post = now
    self.last_event = ("start", {"where": where, "why": why, "area": self.area,
                                 "mph": round(mph, 1), "wall": round(wall, 1)})
    self._live(now, wall, force=True, active=True, where=where, why=why, area=self.area,
               dist_m=round(self.home_dist, 1) if where == "home" and self.home_dist is not None else None,
               mph=round(mph, 1), gear=gear, secs=0.0)
    # Steering release is the home spot only (RULES.md), and only with the switch on.
    if where == "home" and parking_release.request(SOURCE, wall):
      self._post(RELEASE_SOURCE, RELEASE_TEXT, "heads_up", BANNER_TIMEOUT_S)

  def _end(self, reason, now, wall, gps=None) -> None:
    self.active = False
    self._cand.clear()
    self._out_since = self._fast_since = None
    self._stop_since = None
    if self.started_at is not None:
      self._log({"kind": "visit", "wall": round(wall, 1), "where": self.where, "why": self.trigger,
                 "area": self.area, "reason": reason, "secs": round(now - self.started_at, 1),
                 "dist_m": round(self.total, 1), "stops": self.stops, "steer_max_deg": round(self.steer_max, 1),
                 "min_dist_m": None if self.min_dist is None else round(self.min_dist, 1),
                 "lat": None if gps is None else round(gps.latitude, 6),
                 "lon": None if gps is None else round(gps.longitude, 6)})
    self._clear(SOURCE)
    self._live(now, wall, force=True, active=False, reason=reason, where=self.where, why=self.trigger)
    self.last_event = ("end", {"reason": reason, "where": self.where, "why": self.trigger,
                               "secs": round(now - (self.started_at or now), 1),
                               "area": self.area, "wall": round(wall, 1)})
    self.area = None

  def _hold(self, now) -> str | None:
    """The trigger whose hold is up, home first, or None while they are still holding."""
    holds = {"home_spot": HOME_HOLD_S, "lot_map": LOT_HOLD_S, "maneuver": LOT_HOLD_S}
    for why in ("home_spot", "lot_map", "maneuver"):
      if why in self._cand and now - self._cand[why] >= holds[why]:
        return why
    return None

  def update(self, gps, car_state, v_ego: float, lane_prob: float | None = None,
             now: float | None = None, wall: float | None = None, road_name: str | None = None) -> bool:
    """Returns True on the frame a start or an end happened (see last_event). road_name: mapd's current road, when
    it just published one (None when there is no fresh reading)."""
    now = time.monotonic() if now is None else now
    if road_name:
      self._road_t = now
    wall = time.time() if wall is None else wall
    self.last_event = None
    mph = v_ego * MS_TO_MPH
    gear = _gear(car_state)
    self._sample_trace(now, mph, abs(_float(getattr(car_state, "steeringAngleDeg", 0.0))), lane_prob)

    # A tap on the car screen starts it or ends it, GPS or not.
    if self._tap_request(now, wall):
      if self.active:
        # A tap ends only a tapped visit. A home-spot or lot parking was not his press to make, and
        # the head unit's Stop puts the camera away without meaning to cancel the mode.
        if self.where == "tap" and now - (self.started_at or now) >= TAP_GAP_S:  # a second press on the same tap is not an end
          self._end("tap", now, wall, gps)
          return True
      elif gear == "drive" and mph < TAP_MAX_MPH:
        self._start("tap", "tap", now, wall, gps, gear, mph)
        return True

    if self.active and gear == "reverse":  # forward-only: Reverse ends it, GPS or not
      self._end("reverse", now, wall, gps)
      return True

    if gps is None or not getattr(gps, "hasFix", True):
      # A tapped visit needs no fix: it keeps its own speed and gear.
      if self.active and self.where == "tap":
        self._live(now, wall, active=True, where=self.where, why=self.trigger, mph=round(mph, 1), gear=gear,
                   secs=round(now - self.started_at, 1))
        if gear == "park":
          self._end("parked", now, wall)
          return True
        if mph > EXIT_MPH:
          self._end("drove_off", now, wall)
          return True
      return False

    self._load_garage(now)
    self._load_index(now, mph)
    self._load_bays(now, mph)
    d = self._home_dist(gps)
    here = area_at(self.idx, gps.latitude, gps.longitude) if self.idx is not None else None
    try:
      brg = getattr(gps, "bearingDeg", None)
    except Exception:
      brg = None
    leaving = self._leaving(gps, here)

    if not self.active:
      live = []
      if self._home_ready(d, gear, mph, brg):
        live.append("home_spot")
      if leaving:
        pass   # Dec 2 (Mark): on the way out of where this drive started, parking makes no sense: no lot or pull-in start
      elif here is not None:
        if gear == "drive" and mph < LOT_MAX_MPH:
          live.append("lot_map")
      elif gear == "drive" and mph < MANEUVER_MAX_MPH and self._maneuver(now):
        live.append("maneuver")
      for why in list(self._cand):
        if why not in live:
          del self._cand[why]
      for why in live:
        self._cand.setdefault(why, now)
      why = self._hold(now)
      if why is None:
        return False
      self._start("home" if why == "home_spot" else "lot", why, now, wall, gps, gear, mph)
      return True

    if self.where == "home":
      if self.home_dist is not None:
        self.min_dist = self.home_dist if self.min_dist is None else min(self.min_dist, self.home_dist)
      herr = None if self._bearing is None or self.garage is None else round(angle_diff(self._bearing, self.garage["heading"]), 1)
      self._live(now, wall, active=True, where=self.where, why=self.trigger,
                 dist_m=None if self.home_dist is None else round(self.home_dist, 1), heading_err_deg=herr,
                 mph=round(mph, 1), gear=gear, secs=round(now - self.started_at, 1))
      if self.home_dist is not None and self.home_dist > HOME_EXIT_M:
        self._end("drove_off", now, wall, gps)
        return True
    elif self.where == "lot":
      if self.area is None:
        # Unmapped visit: there is no polygon edge to cross, so leaving is a matter of speed.
        if mph > DROVE_OFF_MPH:
          self._fast_since = self._fast_since or now
          if now - self._fast_since >= DROVE_OFF_S:
            self._end("drove_off", now, wall, gps)
            return True
        else:
          self._fast_since = None
      elif here is not None:
        self._out_since = None
      else:
        self._out_since = self._out_since or now
      self._live(now, wall, active=True, where=self.where, why=self.trigger, area=self.area,
                 mph=round(mph, 1), gear=gear, secs=round(now - self.started_at, 1))
    else:  # a tap: it lives while he stays with it, and on its own speed
      off = None if (self._tap_lat is None or self._tap_lon is None) else \
          dist_m(gps.latitude, gps.longitude, self._tap_lat, self._tap_lon)
      self._live(now, wall, active=True, where=self.where, why=self.trigger,
                 dist_m=None if off is None else round(off, 1), mph=round(mph, 1), gear=gear,
                 secs=round(now - self.started_at, 1))
      if off is not None and off > TAP_EXIT_M:
        self._end("drove_off", now, wall, gps)
        return True

    dt = 0.0 if self._last_now is None else max(0.0, now - self._last_now)
    self._last_now = now
    self.travel += max(0.0, v_ego) * dt
    self.total += max(0.0, v_ego) * dt
    self.steer_max = max(self.steer_max, abs(_float(getattr(car_state, "steeringAngleDeg", 0.0))))

    if mph < STOP_MPH:
      self._stop_since = self._stop_since or now
      if not self._stop_logged and now - self._stop_since >= STOP_HOLD_S:
        # A stop inside a parking visit is what a finished pull-in looks like: how far he crept since
        # the last one is the bay depth for that bay, which the bay lanes on Forge build from.
        self._stop_logged = True
        self.stops += 1
        self._log({"kind": "stop", "wall": round(wall, 1), "where": self.where, "why": self.trigger,
                   "area": self.area, "trace": [[e[1], e[2], e[3]] for e in self.trace], "mph": round(mph, 1),
                   "travel_m": round(self.travel, 1), "secs": round(now - self.started_at, 1),
                   "steer_max_deg": round(self.steer_max, 1),
                   "bearing": None if brg is None else round(float(brg), 1),
                   "lat": round(gps.latitude, 6), "lon": round(gps.longitude, 6)})
        self.travel = 0.0
    else:
      self._stop_since = None
      self._stop_logged = False

    self._cue_check(gps, mph, v_ego)

    if gear == "park":
      self._end("parked", now, wall, gps)
      return True
    if mph > EXIT_MPH:
      self._end("drove_off", now, wall, gps)
      return True
    if self._out_since is not None and now - self._out_since >= OUT_HOLD_S:
      self._end("left_lot", now, wall, gps)
      return True
    if now - self._last_post >= REFRESH_S:
      self._post(SOURCE, TEXT, STYLE, BANNER_TIMEOUT_S)
      self._last_post = now
    return False
