"""Canopy lot parking: know when he is in a parking lot, show it, log it.

Shadow only. Nothing here steers, brakes or presses a button. It puts "Lot mode" on the comma
screen in purple (canopy/banner.py; the path turns to purple dots, mici/onroad/canopy_mode.py) and
logs each visit, so a parking planner has a place to start from what he does.

Starts when all hold for START_HOLD_S:
  in Drive, under MAX_MPH, inside a mapped parking area.
Ends on Park (parked), when he drives off (outside the area for OUT_HOLD_S, or over EXIT_MPH), and
Reverse ends it at once (Mark, Nov 26: no blind reverse parking; garage and lot modes are
forward-only, nose-in). Lot mode never releases steering: that is home garage only.

The area test is a point in polygon against a small index built on Forge from the OSM parking
layer (/opt/leaf-can/lotcam/build_index.py) and copied to the comma as /data/canopy/lot_index.json.
No index file, no banner. Nothing here stores a coordinate beyond the polygon id.
"""
import collections
import json
import math
import os
import time

from openpilot.sunnypilot.canopy import banner

INDEX_PATH = "/data/canopy/lot_index.json"
SOURCE = "lot"
TEXT = "Lot mode"
MS_TO_MPH = 2.23694

MAX_MPH = 12.0        # slow enough to be looking for a space, not driving past the lot
EXIT_MPH = 18.0       # past this he is back on the road
LOAD_MPH = 20.0       # only parse the index this slow, so it never stalls the planner on a freeway
START_HOLD_S = 1.5
OUT_HOLD_S = 2.0
INDEX_RETRY_S = 30.0
BANNER_TIMEOUT_S = 30.0
REFRESH_S = 20.0
LIVE_HZ = 2.0
LIVE_PATH = os.path.join(banner.BANNER_DIR, "lot_live.json")
LOG_PATH = "/data/canopy/lot_parks.jsonl"   # every stop and every visit, for the bay lanes on Forge
STOP_MPH = 0.7        # under this for STOP_HOLD_S is a stop, which is what a finished pull-in looks like
STOP_HOLD_S = 2.0

BAYS_PATH = "/data/canopy/lot_bays.json"   # places he has parked twice, from lotcam/bays.py
CUE_RADIUS_M = 1.5    # within this of a bay's learned stop point he is as far in as he was last time
CUE_REARM_M = 4.0     # back this far from it and the cue is armed again
CUE_ALIGN_DEG = 35.0
CUE_MAX_MPH = 8.0

# A pull-in is a manoeuvre, not a place, and his own logs prove a static map cannot see one: of the
# three park events in his eight drives with rlogs, none is inside a mapped parking area, and the
# car's own map named a road at three of four sampled park moments. So lot mode also starts on the
# shape of the manoeuvre, at thresholds set to miss a pull-in rather than fire on a slow turn.
MANEUVER_WINDOW_S = 12.0
MANEUVER_MAX_MPH = 8.0
MANEUVER_STOP_MPH = 0.7
MANEUVER_STEER_DEG = 40.0   # total wheel travel in the window: a bay needs the wheel worked
TRACE_HZ = 2.0
TRACE_S = 20.0
# An unmapped visit has no polygon to leave, so it ends the way he actually leaves: sustained speed.
DROVE_OFF_MPH = 8.0
DROVE_OFF_S = 3.0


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


def metres(lat1, lon1, lat2, lon2) -> float:
  p1, p2 = math.radians(lat1), math.radians(lat2)
  dp, dl = p2 - p1, math.radians(lon2 - lon1)
  a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
  return 2 * 6371000.0 * math.asin(math.sqrt(a))


def bearing_diff(a, b) -> float:
  return abs((a - b + 180.0) % 360.0 - 180.0)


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


def inside(idx: dict, lat: float, lon: float) -> bool:
  return area_at(idx, lat, lon) is not None


def _gear(car_state) -> str:
  try:
    return str(car_state.gearShifter)
  except Exception:
    return "unknown"


class LotMode:
  def __init__(self, path: str = INDEX_PATH, post=banner.post, clear=banner.clear, live_path: str | None = LIVE_PATH,
               log_path: str | None = LOG_PATH, bays_path: str | None = BAYS_PATH):
    self.path = path
    self.bays_path = bays_path
    self.live_path = live_path
    self._post, self._clear = post, clear
    self.idx = None
    self._idx_t = -1e9
    self.active = False
    self.started_at = None
    self.area = None
    self._cand_since = None
    self._out_since = None
    self._live_t = -1e9
    self._last_post = -1e9
    self.log_path = log_path
    self.bays = None
    self._bays_t = -1e9
    self.cued = set()
    self.cue = None       # ("full_in", {...}) once per bay per visit, for the caller to play
    self.trigger = None   # "mapped" or "maneuver", why this visit started
    self._fast_since = None
    self.trace = collections.deque(maxlen=int(TRACE_S * TRACE_HZ))   # (mph, steer_deg, lane_prob)
    self._trace_t = -1e9
    self.travel = 0.0
    self.stops = 0
    self.steer_max = 0.0
    self._last_now = None
    self._stop_since = None
    self._stop_logged = False
    self.last_event = None  # ("start" | "end", dict) for the caller to log

  def _load(self, now, mph):
    if self.idx is not None or mph >= LOAD_MPH or now - self._idx_t < INDEX_RETRY_S:
      return
    self._idx_t = now
    try:
      with open(self.path) as f:
        d = json.load(f)
      if isinstance(d, dict) and isinstance(d.get("polys"), list) and isinstance(d.get("cells"), dict):
        self.idx = {"cell_deg": float(d.get("cell_deg", 0.01)), "polys": d["polys"], "cells": d["cells"]}
    except (OSError, ValueError, TypeError):
      self.idx = None

  def _live(self, now, wall, force=False, **state):
    """Live lot state for the car screen (hudd sends it as "lot" events). No coordinates."""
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

  def _load_bays(self, now, mph):
    """His own bays, loaded once. Missing or bad file means no cue, never a failure."""
    if self.bays is not None or self.bays_path is None or mph >= LOAD_MPH or now - self._bays_t < INDEX_RETRY_S:
      return
    self._bays_t = now
    bays = []
    try:
      with open(self.bays_path) as f:
        d = json.load(f)
      for b in (d.get("bays") or []) if isinstance(d, dict) else ():
        try:
          bays.append({"id": str(b["id"]), "lat": float(b["lat"]), "lon": float(b["lon"]),
                       "axis": None if b.get("axis_deg") is None else float(b["axis_deg"])})
        except (KeyError, TypeError, ValueError):
          continue
    except (OSError, ValueError, TypeError, AttributeError):
      bays = []
    self.bays = bays

  def _sample_trace(self, now, mph, steer, lane):
    """Speed, wheel and lane confidence at 2 Hz for the last 20 s, kept for the stop row."""
    if now - self._trace_t < 1.0 / TRACE_HZ:
      return
    self._trace_t = now
    self.trace.append((now, round(mph, 1), round(steer, 0), None if lane is None else round(float(lane), 2)))

  def _maneuver(self, now) -> bool:
    """The shape of a pull-in: creeping, at least one stop, the wheel worked, all inside the window."""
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
      d = metres(lat, lon, b["lat"], b["lon"])
      if d > CUE_REARM_M:
        self.cued.discard(b["id"])
        continue
      if d > CUE_RADIUS_M or b["id"] in self.cued:
        continue
      brg = getattr(gps, "bearingDeg", None)
      if b["axis"] is not None and brg is not None and bearing_diff(float(brg), b["axis"]) > CUE_ALIGN_DEG:
        continue
      self.cued.add(b["id"])
      self.cue = ("full_in", {"bay": b["id"], "mph": round(mph, 1), "dist_m": round(d, 2)})
      return

  def _log(self, row: dict) -> None:
    """Append one row to the lot log. Coordinates are his own driving, the same as the drives keep."""
    if self.log_path is None:
      return
    try:
      os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
      with open(self.log_path, "a") as f:
        f.write(json.dumps(row, separators=(",", ":")) + "\n")
    except OSError:
      pass

  def _end(self, reason, now, wall, gps=None):
    self.active = False
    self._cand_since = self._out_since = None
    if self.started_at is not None:
      self._log({"kind": "visit", "wall": round(wall, 1), "area": self.area, "why": self.trigger, "reason": reason,
                 "secs": round(now - self.started_at, 1), "dist_m": round(self.total, 1),
                 "stops": self.stops, "steer_max_deg": round(self.steer_max, 1),
                 "lat": None if gps is None else round(gps.latitude, 6),
                 "lon": None if gps is None else round(gps.longitude, 6)})
    self._clear(SOURCE)
    self._live(now, wall, force=True, active=False, reason=reason)
    self.last_event = ("end", {"reason": reason, "secs": round(now - (self.started_at or now), 1),
                               "area": self.area, "wall": round(wall, 1)})
    self.area = None

  def update(self, gps, car_state, v_ego: float, now: float | None = None, wall: float | None = None,
             lane_prob: float | None = None) -> bool:
    """Returns True on the frame a start or an end happened (see last_event)."""
    now = time.monotonic() if now is None else now
    wall = time.time() if wall is None else wall
    self.last_event = None
    mph = v_ego * MS_TO_MPH
    gear = _gear(car_state)
    try:
      steer = abs(float(getattr(car_state, "steeringAngleDeg", 0.0) or 0.0))
    except (TypeError, ValueError):
      steer = 0.0
    self._sample_trace(now, mph, steer, lane_prob)
    if self.active and gear == "reverse":  # forward-only: Reverse ends it, GPS or not
      self._end("reverse", now, wall)
      return True

    if gps is None or not getattr(gps, "hasFix", True):
      return False

    self._load(now, mph)
    self._load_bays(now, mph)
    if self.idx is None:
      return False

    here = area_at(self.idx, gps.latitude, gps.longitude)

    if not self.active:
      mapped = here is not None
      shaped = (not mapped) and self._maneuver(now)
      if gear != "drive" or mph >= MAX_MPH or not (mapped or shaped):
        self._cand_since = None
        return False
      if self._cand_since is None:
        self._cand_since = now
      if now - self._cand_since < START_HOLD_S:
        return False
      self.active, self.started_at, self.area = True, now, here
      self.trigger = "mapped" if mapped else "maneuver"
      self._fast_since = None
      self._out_since = None
      self.travel = self.total = self.stops = self.steer_max = 0.0
      self._last_now = now
      self._stop_since = None
      self._stop_logged = False
      self.cued.clear()
      self.cue = None
      self._post(SOURCE, TEXT, "lot", BANNER_TIMEOUT_S)
      self._last_post = now
      self.last_event = ("start", {"mph": round(mph, 1), "area": here, "why": self.trigger, "wall": round(wall, 1)})
      self._live(now, wall, force=True, active=True, mph=round(mph, 1), gear=gear, secs=0.0)
      return True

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
    dt = 0.0 if self._last_now is None else max(0.0, now - self._last_now)
    self._last_now = now
    self.travel += max(0.0, v_ego) * dt
    self.total += max(0.0, v_ego) * dt
    try:
      self.steer_max = max(self.steer_max, abs(float(getattr(car_state, "steeringAngleDeg", 0.0) or 0.0)))
    except (TypeError, ValueError):
      pass
    if mph < STOP_MPH:
      self._stop_since = self._stop_since or now
      if not self._stop_logged and now - self._stop_since >= STOP_HOLD_S:
        # A stop inside the lot is what a finished pull-in looks like: how far he crept since the
        # last one is the bay depth for that bay, which the bay lanes on Forge build from.
        self._stop_logged = True
        self.stops += 1
        self._log({"kind": "stop", "wall": round(wall, 1), "area": self.area, "why": self.trigger,
                   "trace": [[e[1], e[2], e[3]] for e in self.trace], "mph": round(mph, 1),
                   "travel_m": round(self.travel, 1), "secs": round(now - self.started_at, 1),
                   "steer_max_deg": round(self.steer_max, 1),
                   "bearing": None if getattr(gps, "bearingDeg", None) is None else round(float(gps.bearingDeg), 1),
                   "lat": round(gps.latitude, 6), "lon": round(gps.longitude, 6)})
        self.travel = 0.0
    else:
      self._stop_since = None
      self._stop_logged = False
    self._cue_check(gps, mph, v_ego)
    self._live(now, wall, active=True, mph=round(mph, 1), gear=gear, secs=round(now - self.started_at, 1))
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
      self._post(SOURCE, TEXT, "lot", BANNER_TIMEOUT_S)
      self._last_post = now
    return False
