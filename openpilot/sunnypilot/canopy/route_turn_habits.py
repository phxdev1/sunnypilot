"""Canopy route turn habits: where Mark usually turns, for drives with no route set.

Forge learns them from every recorded drive (tricky/bin/turn_habits.py) and pushes
/data/canopy/lookahead/turn_habits.json:
  {"v":1, "asof":s, "keys":{key:{"lat","lon","hdg","n","pred":[{"ctx","dir","p"}]}}}
A key is an intersection (15 m grid) plus the approach heading in 45 deg buckets; ctx is "*",
"tod|day" or "tod|day|prev" with tod am/mid/pm/ev and day wd/we in Phoenix time and prev the
intersection key before it on the same drive ("-" for none). The most specific ctx present wins.

This module only reads: stat'ed at most once a second, reloaded when its mtime changes, none when
missing, bad or older than STALE_S. Never raises.
"""
import json
import math
import os
import time

HABITS_PATH = "/data/canopy/lookahead/turn_habits.json"
STALE_S = 14 * 86400.
REFRESH_S = 1.0
MIN_P = 0.8
M_PER_DEG = 111320.
CELL_M = 100.             # lookup grid
LATERAL_M = 20.           # a key this far off the car's line of travel is on another road
NEAR_M = 25.              # the car is at a key this close (turn_habits.py's snap distance)
PHOENIX_UTC_S = -7 * 3600.  # no DST in Arizona


def bucket(h):
  """turn_habits.py's approach bucket: 0..7, 45 deg each, centred on north"""
  return int(round(float(h) / 45.)) % 8


def dist_m(lat1, lon1, lat2, lon2):
  dy = (lat2 - lat1) * M_PER_DEG
  dx = (lon2 - lon1) * M_PER_DEG * math.cos(math.radians((lat1 + lat2) / 2))
  return math.hypot(dx, dy)


def offset(klat, klon, hdg, lat, lon):
  """(metres from the car to the key along heading hdg, metres off that line)"""
  dy = (klat - lat) * M_PER_DEG
  dx = (klon - lon) * M_PER_DEG * math.cos(math.radians(lat))
  s, c = math.sin(math.radians(hdg)), math.cos(math.radians(hdg))
  return dx * s + dy * c, abs(dx * c - dy * s)


def context(wall):
  """(tod, day) for a wall time, Phoenix time"""
  t = time.gmtime(wall + PHOENIX_UTC_S)
  h = t.tm_hour
  tod = "am" if 6 <= h < 10 else "mid" if 10 <= h < 15 else "pm" if 15 <= h < 19 else "ev"
  return tod, "we" if t.tm_wday >= 5 else "wd"


def lookup(pred, tod, day, prev):
  """The most specific published prediction for this context, else None (turn_habits.lookup)."""
  by = {x.get("ctx"): x for x in pred if isinstance(x, dict)}
  for ctx in (f"{tod}|{day}|{prev or '-'}", f"{tod}|{day}", "*"):
    if ctx in by:
      return by[ctx]
  return None


class Habits:
  def __init__(self, path=None):
    self.path = path or HABITS_PATH
    self.mtime = None
    self.status = "missing"
    self.asof = 0.
    self.keys = {}
    self._cells = {}
    self._next_stat = -1e9
    self._seen = []           # the last two distinct keys the car went through, newest last

  def refresh(self, now):
    if now < self._next_stat:
      return
    self._next_stat = now + REFRESH_S
    try:
      mtime = os.stat(self.path).st_mtime
    except OSError:
      self.mtime, self.status, self.keys, self._cells = None, "missing", {}, {}
      return
    if mtime == self.mtime:
      return
    self.mtime = mtime
    try:
      with open(self.path) as f:
        d = json.load(f)
      keys, cells = {}, {}
      for k, e in d["keys"].items():
        e = dict(e, lat=float(e["lat"]), lon=float(e["lon"]), hdg=float(e["hdg"]), pred=list(e.get("pred") or []))
        keys[k] = e
        cells.setdefault(self._cell(e["lat"], e["lon"]), []).append(k)
      self.keys, self._cells = keys, cells
      self.asof = float(d.get("asof") or mtime)
      self.status = "ok"
    except Exception:
      self.keys, self._cells, self.status = {}, {}, "bad"

  def usable(self, wall):
    return self.status == "ok" and wall - self.asof <= STALE_S

  @staticmethod
  def _cell(lat, lon):
    return int(lat * M_PER_DEG // CELL_M), int(lon * M_PER_DEG * math.cos(math.radians(lat)) // CELL_M)

  def _near(self, lat, lon, radius):
    cy, cx = self._cell(lat, lon)
    r = int(radius // CELL_M) + 1
    for dy in range(-r, r + 1):
      for dx in range(-r, r + 1):
        yield from self._cells.get((cy + dy, cx + dx), ())

  def ahead(self, lat, lon, heading, max_m):
    """(key, metres) of the first key ahead on the car's line within max_m, approached on its heading."""
    b, best = bucket(heading), None
    for k in self._near(lat, lon, max_m):
      e = self.keys[k]
      if bucket(e["hdg"]) != b:
        continue
      along, side = offset(e["lat"], e["lon"], e["hdg"], lat, lon)
      if 0. < along <= max_m and side <= LATERAL_M and (best is None or along < best[1]):
        best = (k, along)
    return best

  def observe(self, lat, lon, heading):
    """Track the keys the car goes through, for the prev context. Call while moving."""
    b = bucket(heading)
    for k in self._near(lat, lon, NEAR_M):
      e = self.keys[k]
      if bucket(e["hdg"]) == b and dist_m(lat, lon, e["lat"], e["lon"]) <= NEAR_M:
        if not self._seen or self._seen[-1] != k:
          self._seen = (self._seen + [k])[-2:]
        return

  def prev(self, key):
    """The intersection before key on this drive, else None."""
    for k in reversed(self._seen):
      if k != key:
        return k
    return None

  def exit_heading(self, key, wall, direction):
    """The heading Mark usually leaves key on when he turns `direction` ("left"/"right") in the current context
    (the most specific prediction for that direction carrying one), else None. Any p: turn_finish only sizes a
    turn the car is already making with it."""
    e = self.keys.get(key)
    if e is None:
      return None
    tod, day = context(wall)
    by = {x.get("ctx"): x for x in e["pred"] if isinstance(x, dict)}
    for ctx in (f"{tod}|{day}|{self.prev(key) or '-'}", f"{tod}|{day}", "*"):
      x = by.get(ctx)
      if x is not None and x.get("dir") == direction and x.get("exit_hdg") is not None:
        try:
          return float(x["exit_hdg"]) % 360.
        except (TypeError, ValueError):
          return None
    return None

  def predict(self, key, wall):
    """(dir, p, ctx) for key in the current context when it is a left or right at MIN_P, else None."""
    e = self.keys.get(key)
    if e is None:
      return None
    tod, day = context(wall)
    x = lookup(e["pred"], tod, day, self.prev(key))
    if x is None or x.get("dir") not in ("left", "right") or float(x.get("p", 0.)) < MIN_P:
      return None
    return x["dir"], float(x["p"]), x.get("ctx")
