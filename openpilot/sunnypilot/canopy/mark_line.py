"""Canopy Mark's line, shadow only: at junctions Mark has turned by hand 3+ times, log his median line next to Canopy's
command. Nothing here steers: it reads GPS, speed and the command hudd already has, and appends to a log file.

Forge builds the lines from every recorded drive (/opt/leaf-sp/steer-ratio/mark_lines.py) and pushes
/data/canopy/lookahead/mark_lines.json:
  {"v":1, "asof":s, "s0":-50, "ds":1, "lines":[{"id","node":[lat,lon],"arm_in","arm_out","side","n","d0","ang":[...]}]}
arm_in and arm_out are bearings out of the node along the entry and exit roads; side is +1 left, -1 right; ang is
Mark's median wheel angle into the turn (deg) on a 1 m grid of distance from the car's closest approach to the node,
null where fewer than 3 passes cover it. d0 is how close to the node his passes come (m).

Per hudd frame step() opens a pass for each junction the car approaches on a known entry arm (two junctions close
together each get their own), tracks distance through it (on the way in, minus the distance to the node less d0,
dead-reckoned between GPS fixes, odometry from the closest approach on), picks the exit from the turn side (turn_phase, else the blinker) and, 10 m
past the node, from the heading; a pass that is 25 m past the node on none of its known exits ends as "through". It appends one line
per pass per frame to LOG_PATH: Mark's line at this distance as a signed wheel angle, Canopy's command, the wheel and
whether Mark is pressing, then one summary line per pass ("why" says how it ended; only "done" passes followed a known
line to the end). The file stops growing at MAX_BYTES. Never raises.
"""
import json
import math
import os
import time

LINES_PATH = "/data/canopy/lookahead/mark_lines.json"
LOG_PATH = "/data/canopy/mark_line_shadow.jsonl"
MAX_BYTES = 20 * 1024 * 1024
REFRESH_S = 1.0
STALE_S = 30 * 86400.
M_PER_DEG = 111320.
NEAR_M = 50.          # a pass starts this far out and ends this far after
ARM_DEG = 30.         # heading must match the entry road this well
AHEAD_DEG = 60.       # and the node must be ahead
MAX_MS = 30 * 0.44704
GPS_GAP_S = 2.0
PASS_MAX_S = 60.


def bdiff(a, b):
  return (a - b + 180.) % 360. - 180.


def dist_bearing(lat1, lon1, lat2, lon2):
  dy = (lat2 - lat1) * M_PER_DEG
  dx = (lon2 - lon1) * M_PER_DEG * math.cos(math.radians(lat1))
  return math.hypot(dx, dy), math.degrees(math.atan2(dx, dy)) % 360.


def load_lines(path=LINES_PATH, now=None):
  """the lines list, or None when missing, malformed or older than STALE_S"""
  try:
    with open(path, encoding="utf-8") as f:
      d = json.load(f)
    if d.get("v") != 1 or float(d["ds"]) <= 0:
      return None
    if (time.time() if now is None else now) - float(d.get("asof", 0)) > STALE_S:
      return None
    s0, ds = float(d["s0"]), float(d["ds"])
    out = []
    for ln in d["lines"]:
      out.append(dict(id=str(ln["id"]), lat=float(ln["node"][0]), lon=float(ln["node"][1]), arm_in=float(ln["arm_in"]),
                      arm_out=float(ln["arm_out"]), side=1 if ln["side"] > 0 else -1, n=int(ln["n"]),
                      d0=float(ln.get("d0", 0.0)),
                      ang=[None if a is None else float(a) for a in ln["ang"]], s0=s0, ds=ds))
    return out
  except Exception:
    return None


def line_at(ln, s):
  """Mark's into-turn angle at distance s (linear between grid points), None off the grid or where it is null"""
  x = (s - ln["s0"]) / ln["ds"]
  i = int(math.floor(x))
  if i < 0 or i + 1 >= len(ln["ang"]):
    return None
  a, b = ln["ang"][i], ln["ang"][i + 1]
  if a is None or b is None:
    return None
  return a + (b - a) * (x - i)


class MarkLineShadow:
  def __init__(self, lines_path=LINES_PATH, log_path=LOG_PATH, clock=time.monotonic, wall=time.time, drive_fn=None):
    self.lines_path, self.log_path = lines_path, log_path
    self.drive_fn = drive_fn   # this drive's name, asked once per pass
    self.clock, self.wall = clock, wall
    self.lines, self._mtime, self._next_stat = None, None, 0.0
    self.eps = {}              # one pass per (node, entry arm) in reach: junctions close together overlap
    self._fix = None
    self.n_pass = 0

  def _refresh(self, now):
    if now < self._next_stat:
      return
    self._next_stat = now + REFRESH_S
    try:
      m = os.stat(self.lines_path).st_mtime
    except OSError:
      self.lines, self._mtime = None, None
      return
    if m != self._mtime:
      self._mtime = m
      self.lines = load_lines(self.lines_path, self.wall())

  def _write(self, rec):
    try:
      if os.path.exists(self.log_path) and os.path.getsize(self.log_path) > MAX_BYTES:
        return
      parent = os.path.dirname(self.log_path)
      if parent:
        os.makedirs(parent, exist_ok=True)
      with open(self.log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    except Exception:
      pass

  def _start(self, lat, lon, hdg, now):
    """a new pass for every (node, entry arm) the car is approaching and not already in"""
    for ln in self.lines or ():
      key = (ln["lat"], ln["lon"], ln["arm_in"])
      if key in self.eps:
        continue
      d, brg = dist_bearing(lat, lon, ln["lat"], ln["lon"])
      if d > NEAR_M or abs(bdiff(hdg, (ln["arm_in"] + 180.) % 360.)) > ARM_DEG or abs(bdiff(brg, hdg)) > AHEAD_DEG:
        continue
      self.n_pass += 1
      self.eps[key] = dict(exits=[x for x in self.lines if (x["lat"], x["lon"], x["arm_in"]) == key], t0=now, t=now,
                           odo=0.0, dmin=d, odo_dmin=0.0, odo_min=None, d_fix=d, odo_fix=0.0, frames=0, pressed=0, peak_mark=0.0,
                           peak_cmd=0.0, id=None, lock=None, n=self.n_pass, drive=self.drive_fn() if self.drive_fn else None)

  @staticmethod
  def _pick(ep, side, hdg, s):
    """(line, ambiguous), or (None, False) once past the node on none of its known exits"""
    if ep["lock"] is not None:   # on its exit already: the next junction's turn does not undo it
      return ep["lock"], False
    ex = ep["exits"]
    if s > 10:
      ln = min(ex, key=lambda x: abs(bdiff(hdg, x["arm_out"])))
      if abs(bdiff(hdg, ln["arm_out"])) < 45.:
        ep["lock"] = ln
        return ln, False
      if s > 25:   # the turn is over and the car is on none of the known exits
        return None, False
    if side:
      ex = [x for x in ex if x["side"] == side] or ex
    return max(ex, key=lambda x: x["n"]), len(ex) > 1

  def _end(self, key, why):
    ep = self.eps.pop(key)
    if ep["frames"]:
      self._write({"type": "pass", "ts": round(self.wall(), 2), "drive": ep["drive"], "pass": ep["n"], "id": ep["id"],
                   "why": why, "frames": ep["frames"], "pressed": ep["pressed"], "peak_mark": round(ep["peak_mark"], 1),
                   "peak_cmd": round(ep["peak_cmd"], 1)})

  def step(self, gps, v, lat_active, cmd, wheel, pressed, side=0):
    """gps: (lat, lon, bearing) or None. side: +1 left, -1 right, 0 unknown. Returns the frame records written."""
    try:
      return self._step(gps, v, lat_active, cmd, wheel, pressed, side)
    except Exception:
      self.eps = {}
      return []

  def _step(self, gps, v, lat_active, cmd, wheel, pressed, side):
    now = self.clock()
    self._refresh(now)
    for key, ep in list(self.eps.items()):
      ep["odo"] += max(0.0, float(v)) * min(now - ep["t"], 0.5)
      ep["t"] = now
      if now - ep["t0"] > PASS_MAX_S:
        self._end(key, "timeout")
    if gps is None or not self.lines or not math.isfinite(v) or not all(math.isfinite(float(x)) for x in gps):
      for key, ep in list(self.eps.items()):
        if now - ep.get("gps_t", ep["t0"]) > GPS_GAP_S:
          self._end(key, "gps")
      return []
    lat, lon, hdg = (float(x) for x in gps)
    fresh = (lat, lon) != self._fix   # GPS may run slower than hudd: between fixes, dead-reckon
    self._fix = (lat, lon)
    if v <= MAX_MS:
      self._start(lat, lon, hdg, now)
    out = []
    for key, ep in list(self.eps.items()):
      ep["gps_t"] = now
      d, _ = dist_bearing(lat, lon, key[0], key[1])
      if fresh:
        ep["d_fix"], ep["odo_fix"] = d, ep["odo"]
        if ep["odo_min"] is None:
          if d < ep["dmin"]:
            ep["dmin"], ep["odo_dmin"] = d, ep["odo"]
          elif d > ep["dmin"] + 1.0:
            ep["odo_min"] = ep["odo_dmin"]   # past the closest approach: odometry from it
      if ep["odo_min"] is not None:
        s = ep["odo"] - ep["odo_min"]
      elif ep["d_fix"] > ep["dmin"]:   # moving away: odometry from the nearest point so far, until it is confirmed
        s = ep["odo"] - ep["odo_dmin"]
      else:
        s = ep["odo"] - ep["odo_fix"] - max(0.0, ep["d_fix"] - ep["exits"][0]["d0"])
      if s > NEAR_M or (ep["odo_min"] is None and d > NEAR_M + 10.):
        self._end(key, "done")
        continue
      ln, amb = self._pick(ep, side, hdg, s)
      if ln is None:
        self._end(key, "through")
        continue
      ep["id"] = ln["id"]
      into = line_at(ln, s)
      mark = None if into is None else ln["side"] * into
      ep["frames"] += 1
      ep["pressed"] += int(bool(pressed))
      if into is not None:
        ep["peak_mark"] = max(ep["peak_mark"], into)
      if lat_active and cmd is not None and math.isfinite(cmd):
        ep["peak_cmd"] = max(ep["peak_cmd"], ln["side"] * cmd)
      rec = {"type": "frame", "ts": round(self.wall(), 2), "drive": ep["drive"], "pass": ep["n"], "id": ln["id"],
             "n": ln["n"], "amb": amb, "s": round(s, 1), "d": round(d, 1), "odo": round(ep["odo"], 1), "v": round(float(v), 2),
             "lat": bool(lat_active), "pressed": bool(pressed), "cmd": None if cmd is None else round(float(cmd), 1),
             "wheel": round(float(wheel), 1), "mark": None if mark is None else round(mark, 1),
             "gap": None if mark is None or cmd is None or not lat_active else round(float(cmd) - mark, 1)}
      self._write(rec)
      out.append(rec)
    return out
