"""Canopy turn geometry: how far round the turn ahead goes, so turn_finish holds the desire until the car points
down the exit road.

Dec 9 (Mark): "turn radius should be based on the known turn itself, we have map data we should use. Not every
turn is 90 degrees and we need to try to complete the turn with the AI, not manually."

Forge builds every intersection's arms from OSM (tricky/bin/turn_geometry_build.py) and pushes ~1 km tiles to
/data/canopy/turn_geo/<floor(lat*100)>_<floor(lon*100)>.json:
  {"v":1, "tile":.., "names":[..], "nodes":[[lat, lon, [[bearing, flags(, name)], ..]], ..]}
flags bit 0: traffic only comes in along that arm (never an exit). Bearings point from the node out along the arm.

target(lat, lon, heading, side, route, habit) -> (degrees the car must rotate toward side, source), first of:
  route    the active route's heading change across the maneuver (route_turn.maneuver_turn())
  map      the intersection within AHEAD_M ahead of the car (or under it): the car came in along the arm best
           matching its reverse heading; the exit is a drivable arm on that side turning EXIT_MIN..EXIT_MAX deg,
           the one nearest Mark's habit exit heading when known, else the one nearest 90
  habit    Mark's usual exit heading here minus the car's heading
  default  90
Tiles load on this module's own thread, the 3 x 3 around the car (at most MAX_TILES in memory); target() only
reads what is already loaded and never waits. Never raises.
"""
import json
import math
import os
import threading
import time

from openpilot.sunnypilot.canopy.threads import demote_current_thread

GEO_DIR = "/data/canopy/turn_geo"
MAX_TILES = 9
AHEAD_M = 35.
BEHIND_M = 10.            # "under it": the node can be this far behind the car's GPS fix
LATERAL_M = 20.           # a node this far off the car's line is on another road
ENTRY_DEG = 50.           # the arm the car came in on must be this close to its reverse heading
EXIT_MIN_DEG = 20.
EXIT_MAX_DEG = 170.
DEFAULT_DEG = 90.
IN_ONLY = 1
CELL_DEG = 0.001          # in-tile lookup grid, ~100 m
RECHECK_S = 60.           # tile files are re-stat'ed this often (Forge pushes changed tiles)
M_PER_DEG = 111320.


def wrap(a):
  return (a + 180.) % 360. - 180.


def tile_of(lat, lon):
  return f"{math.floor(lat * 100)}_{math.floor(lon * 100)}"


def _cell(lat, lon):
  return (math.floor(lat / CELL_DEG), math.floor(lon / CELL_DEG))


def toward(side, change):
  """rotation toward side (+1 left, -1 right) of a heading change (clockwise positive)"""
  return -side * change


def _in_window(rot):
  return rot is not None and math.isfinite(rot) and EXIT_MIN_DEG <= rot <= EXIT_MAX_DEG


def read_tile(path):
  """{cell: [(lat, lon, [(bearing, flags)])]} of one tile file, None when missing or bad"""
  try:
    with open(path) as f:
      d = json.load(f)
    cells = {}
    for lat, lon, arms in d["nodes"]:
      node = (float(lat), float(lon), [(float(a[0]), int(a[1])) for a in arms])
      cells.setdefault(_cell(node[0], node[1]), []).append(node)
    return cells
  except Exception:
    return None


def map_turn(nodes, lat, lon, heading, side, habit=None):
  """The map's rotation toward side at the intersection ahead, or None. nodes: candidate (lat, lon, arms).
  Nearest first; a node the car is not driving into (a driveway joint beside it, no arm it came in on) is skipped."""
  m_lon = M_PER_DEG * math.cos(math.radians(lat))
  h = math.radians(heading)
  near = []
  for n in nodes:
    dx, dy = (n[1] - lon) * m_lon, (n[0] - lat) * M_PER_DEG
    d = math.hypot(dx, dy)
    along = dx * math.sin(h) + dy * math.cos(h)
    lateral = abs(dx * math.cos(h) - dy * math.sin(h))
    if d <= AHEAD_M and along >= -BEHIND_M and lateral <= LATERAL_M:
      near.append((d, n))
  for _, n in sorted(near, key=lambda x: x[0]):
    rot = _node_turn(n[2], heading, side, habit)
    if rot is not None:
      return rot
  return None


def _node_turn(arms, heading, side, habit):
  back = (heading + 180.) % 360.
  entry = min(arms, key=lambda a: abs(wrap(a[0] - back)))
  if abs(wrap(entry[0] - back)) > ENTRY_DEG:
    return None
  h_in = (entry[0] + 180.) % 360.   # the entry road's own heading: GPS heading wanders at a stop
  exits = []
  for a in arms:
    if a is entry or a[1] & IN_ONLY:
      continue
    rot = toward(side, wrap(a[0] - h_in))
    if _in_window(rot):
      exits.append((a[0], rot))
  if not exits:
    return None
  if habit is not None:
    return min(exits, key=lambda e: abs(wrap(e[0] - habit)))[1]
  return min(exits, key=lambda e: abs(e[1] - DEFAULT_DEG))[1]


class TurnGeometry:
  def __init__(self, geo_dir=GEO_DIR, loader=None):
    self.geo_dir = geo_dir
    self.loader = loader or read_tile
    self._tiles = {}           # tile -> (mtime, cells); replaced whole by the loader thread, never mutated
    self._center = None        # (tile row, tile col) wanted
    self._loaded = None        # center of what _tiles holds
    self._recheck = 0.
    self._wake = threading.Event()
    self._thread = None

  def request(self, lat, lon, now=None):
    """Called every frame with the car's position: cheap; wakes the loader when the car's tile changes."""
    try:
      c = (math.floor(lat * 100), math.floor(lon * 100))
      now = time.monotonic() if now is None else now
      if c != self._center or now >= self._recheck:
        self._center = c
        self._recheck = now + RECHECK_S
        self._start()
        self._wake.set()
    except Exception:
      pass

  def _start(self):
    if self._thread is None:
      self._thread = threading.Thread(target=self._run, name="canopy_turn_geo", daemon=True)
      self._thread.start()

  def _run(self):
    demote_current_thread()
    while True:
      self._wake.wait()
      self._wake.clear()
      try:
        self.load(self._center)
      except Exception:
        pass

  def load(self, center):
    """Load the 3 x 3 tiles around center (re-reading a changed file), dropping every other one."""
    if center is None:
      return
    old, new = self._tiles, {}
    for dy in (-1, 0, 1):
      for dx in (-1, 0, 1):
        t = f"{center[0] + dy}_{center[1] + dx}"
        path = os.path.join(self.geo_dir, t + ".json")
        try:
          mtime = os.stat(path).st_mtime
        except OSError:
          continue
        if t in old and old[t][0] == mtime:
          new[t] = old[t]
          continue
        cells = self.loader(path)
        if cells is not None:
          new[t] = (mtime, cells)
    self._tiles, self._loaded = new, center

  def nodes_near(self, lat, lon):
    tiles = self._tiles
    cy, cx = _cell(lat, lon)
    out = []
    for dy in (-1, 0, 1):
      for dx in (-1, 0, 1):
        c = (cy + dy, cx + dx)
        lat_c, lon_c = (c[0] + 0.5) * CELL_DEG, (c[1] + 0.5) * CELL_DEG
        t = tiles.get(tile_of(lat_c, lon_c))
        if t is not None:
          out.extend(t[1].get(c, ()))
    return out

  def target(self, lat, lon, heading_deg, side, route=None, habit=None):
    """(rotation toward side the turn needs, source): route, then map, then habit, then default.
    route: the route's signed heading change across the maneuver (clockwise positive); habit: an exit heading."""
    try:
      if side not in (1, -1):
        return DEFAULT_DEG, "default"
      if route is not None and _in_window(toward(side, float(route))):
        return toward(side, float(route)), "route"
      if lat is not None and lon is not None and heading_deg is not None:
        lat, lon, heading_deg = float(lat), float(lon), float(heading_deg)
        rot = map_turn(self.nodes_near(lat, lon), lat, lon, heading_deg, side, habit)
        if rot is not None:
          return rot, "map"
        if habit is not None:
          rot = toward(side, wrap(float(habit) - heading_deg))
          if _in_window(rot):
            return rot, "habit"
    except Exception:
      pass
    return DEFAULT_DEG, "default"
