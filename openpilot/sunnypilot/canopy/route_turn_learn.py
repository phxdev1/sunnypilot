"""Canopy route turn learning: each spot learns from how Mark drives it, and is never skipped.

Every pass through a maneuver is recorded, not just the overrides: where his own turn-in began
(driver torque past steeringPressed toward a side, or the curvature toward it past TURN_IN_CURV,
which with openpilot in control is the plan's own), whether he overrode (opposite blinker, torque
against the intent, or going the other way at the point), which way the car went (heading out vs
heading in) and where he straightened out. Each pass is appended to PASSES_PATH (rotated to .1 past
2 MB) and sent on the canopy bus as the event "route_turn_pass", with the step point as its only
coordinates.

Per spot (step point to 4 dp + 45 deg bucket of the heading in, so the two directions of travel stay
apart) LEARNED_PATH keeps an EMA of the onset and release distances and his last three directions,
and an EMA of his speed at the step point (corner_v, m/s; curve_regen's corner target for a turn).
From the second pass the onset is the lead distance; if he went the other side from the route on 2 of
his last 3 passes that side wins, until a pass goes the route's way. Nothing here ever turns a spot
off: a learned value only moves the timing or picks the side. A spot not passed for 90 days decays
back to the computed timing.
"""
import json
import math
import os

from openpilot.sunnypilot.canopy.threads import demote_current_thread

PASSES_PATH = "/data/canopy/route_turn_passes.jsonl"
LEARNED_PATH = "/data/canopy/route_turn_learned.json"
PASSES_MAX_BYTES = 2 * 1024 * 1024
BUS_TOPIC = "route_turn_pass"

ALPHA = 0.3
MIN_PASSES = 2
ONSET_MIN_M, ONSET_MAX_M = 10., 150.
RELEASE_MIN_M, RELEASE_MAX_M = 5., 60.
DECAY_S = 90 * 86400.
BUCKET_DEG = 45.
DIR_DEG = 20.             # heading change past this is a left or a right, else straight
TURN_IN_CURV = 0.005      # 1/m, a 200 m radius toward a side
OBSERVE_M = 200.          # a pass opens this far before the point
NEAR_M = 5.               # this close to the point counts as at it (off the route; on it, along-route)
CLOSE_M = 60.             # and the pass closes this far past it
ABANDON_M = OBSERVE_M + 50.
HEADING_IN_M = 25.        # heading in is the last one at least this far before the point
FIGHT_BACK_M = 10.        # a fight with no turn-in of his own puts the onset this much nearer
MS_PER_MPH = 0.44704
CORNER_MIN_MS, CORNER_MAX_MS = 8. * MS_PER_MPH, 30. * MS_PER_MPH


def bucket(heading):
  return int(((float(heading) + BUCKET_DEG / 2.) % 360.) // BUCKET_DEG)


def spot_key(lat, lon, heading):
  return "%.4f,%.4f,%d" % (round(float(lat), 4), round(float(lon), 4), bucket(heading))


def went_way(heading_in, heading_out):
  d = (float(heading_out) - float(heading_in) + 180.) % 360. - 180.
  return "right" if d > DIR_DEG else "left" if d < -DIR_DEG else "straight"


def side_of(desire):
  return "left" if str(desire).endswith("Left") else "right"


def other(side):
  return "right" if side == "left" else "left"


def with_side(desire, side):
  """turnRight -> turnLeft for side 'left', and so on."""
  head = desire[:-5] if desire.endswith("Right") else desire[:-4]
  return head + ("Left" if side == "left" else "Right")


def _ema(old, sample):
  return sample if old is None else ALPHA * sample + (1. - ALPHA) * old


def _clamp(x, lo, hi):
  return min(max(float(x), lo), hi)


# Dec 9: route_turn runs inside modeld's 20 Hz loop. Writes to /data (flash) and the bus can stall for tens of ms,
# and a stalled loop drops camera frames, which turns locationd's inputs invalid ("TAKE CONTROL IMMEDIATELY").
# So every write leaves the loop: one daemon thread does them in order. If it falls behind, records are dropped,
# never the frame.
_Q = None
SYNC = False   # tests set this: writes happen inline so a test can read them back at once


def background(fn, *args):
  """Run fn(*args) on the writer thread; never blocks, drops when the queue is full."""
  global _Q
  if SYNC:
    try:
      fn(*args)
    except Exception:
      pass
    return
  import queue
  import threading
  if _Q is None:
    _Q = queue.Queue(maxsize=256)

    def run():
      demote_current_thread()
      while True:
        f, a = _Q.get()
        try:
          f(*a)
        except Exception:
          pass

    threading.Thread(target=run, daemon=True, name="canopy-route-turn-writer").start()
  try:
    _Q.put_nowait((fn, args))
  except Exception:
    pass


def _publish(rec):
  background(_publish_now, rec)


def _publish_now(rec):
  try:
    from openpilot.sunnypilot.canopy import bus as canopy_bus
    canopy_bus.bus().publish(BUS_TOPIC, rec)
  except Exception:
    pass  # telemetry only


def append_pass(rec, path=None):
  background(_append_pass_now, rec, path)


def _append_pass_now(rec, path=None):
  p = path or PASSES_PATH
  try:
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    try:
      if os.path.getsize(p) >= PASSES_MAX_BYTES:
        os.replace(p, p + ".1")
    except OSError:
      pass
    with open(p, "a") as f:
      f.write(json.dumps(rec, separators=(",", ":")) + "\n")
  except OSError:
    pass


class SpotBook:
  """Learned state per spot, loaded at start and written atomically after each pass."""

  def __init__(self, path=None):
    self.path = path or LEARNED_PATH
    self.spots = {}
    try:
      with open(self.path) as f:
        d = json.load(f)
      if isinstance(d, dict) and isinstance(d.get("spots"), dict):
        self.spots = d["spots"]
    except Exception:
      pass

  def get(self, key, wall):
    s = self.spots.get(key)
    if not isinstance(s, dict) or wall - float(s.get("updated", 0.)) > DECAY_S:
      return None
    return s

  def learn(self, key, rec, route_side, wall):
    s = self.get(key, wall) or {"n": 0, "dirs": []}
    s["n"] = int(s.get("n", 0)) + 1
    went = rec["went"]
    sample = rec.get("onset_m")
    if sample is None and rec.get("fight_m") is not None:
      sample = rec["fight_m"] - FIGHT_BACK_M
    if sample is not None:
      s["onset"] = round(_ema(s.get("onset"), _clamp(sample, ONSET_MIN_M, ONSET_MAX_M)), 1)
      s["onset_n"] = int(s.get("onset_n", 0)) + 1
    if rec.get("release_m") is not None and went != "straight":
      s["release"] = round(_ema(s.get("release"), _clamp(rec["release_m"], RELEASE_MIN_M, RELEASE_MAX_M)), 1)
      s["release_n"] = int(s.get("release_n", 0)) + 1
    if rec.get("corner_v") is not None:
      s["corner_v"] = round(_ema(s.get("corner_v"), float(rec["corner_v"])), 2)
    s["dirs"] = (list(s.get("dirs", [])) + [went])[-3:]
    s["route"] = route_side
    s["updated"] = round(wall, 1)
    self.spots[key] = s
    self.spots = {k: v for k, v in self.spots.items() if self.get(k, wall) is not None}
    self.save()
    return s

  def save(self):
    background(self._save_now, json.loads(json.dumps(self.spots)))   # a copy: the loop keeps learning meanwhile

  def _save_now(self, spots):
    tmp = self.path + ".tmp"
    try:
      os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
      with open(tmp, "w") as f:
        json.dump({"v": 1, "spots": spots}, f, separators=(",", ":"))
      os.replace(tmp, self.path)
    except OSError:
      pass


def learned_onset(s):
  if s and int(s.get("n", 0)) >= MIN_PASSES and s.get("onset") is not None:
    return _clamp(s["onset"], ONSET_MIN_M, ONSET_MAX_M)
  return None


def learned_release(s):
  if s and int(s.get("n", 0)) >= MIN_PASSES and s.get("release") is not None:
    return _clamp(s["release"], RELEASE_MIN_M, RELEASE_MAX_M)
  return None


def learned_corner_v(s):
  """His speed (m/s) at the step point once the spot has MIN_PASSES, clamped; else None."""
  if s and int(s.get("n", 0)) >= MIN_PASSES and s.get("corner_v") is not None:
    return _clamp(s["corner_v"], CORNER_MIN_MS, CORNER_MAX_MS)
  return None


def learned_side(s, route_side):
  """The side for this spot: his, when 2 of his last 3 went the other side and the last did not go
  the route's way; else the route's. Always a side, never none."""
  dirs = list(s.get("dirs", []))[-3:] if s else []
  if dirs and dirs[-1] != route_side and dirs.count(other(route_side)) >= 2:
    return other(route_side)
  return route_side


class Pass:
  """One pass through one maneuver, fed every frame from OBSERVE_M before its point until CLOSE_M past."""

  def __init__(self, rid, j, slug, intent, lat, lon, heading, engaged):
    self.id = (rid, j)
    self.rid, self.j, self.slug, self.intent = rid, j, slug, intent
    self.plat, self.plon = float(lat), float(lon)
    self.lat, self.lon = round(self.plat, 4), round(self.plon, 4)
    self.heading_in = float(heading)
    self.heading_out = None
    self.passed = False
    self.onset = {}           # side -> metres before the point his turn-in first began
    self.fight_m = None
    self.release_m = None
    self.corner_v = None      # m/s at the point
    self.overrides = set()
    self.engaged = bool(engaged)

  def key(self):
    return spot_key(self.lat, self.lon, self.heading_in)

  def feed(self, d_point, ahead, heading, turn_in, against, opposite, leaning, engaged, v=None):
    """d_point: metres from the point; ahead: along-route metres to it while on the route, else None.
    turn_in: the side he (or the plan) is turning toward past threshold, or None.
    v: speed (m/s); the first frame at the point is his corner speed.
    Returns 'closed' when the pass is done, 'abandoned' when it never reached the point, else None."""
    self.engaged = self.engaged or bool(engaged)
    if opposite:
      self.overrides.add("opposite_blinker")
    if against:
      self.overrides.add("torque_against")
    if not self.passed:
      if d_point > ABANDON_M:
        return "abandoned"
      if d_point <= NEAR_M or (ahead is not None and ahead <= 0.):
        self.passed = True
        self.corner_v = None if v is None else round(float(v), 2)
      else:
        d_point = ahead if ahead is not None else d_point
        if d_point >= HEADING_IN_M:
          self.heading_in = float(heading)
        if turn_in is not None:
          self.onset.setdefault(turn_in, round(d_point, 1))
        if against and leaning and self.fight_m is None and side_of(self.intent) not in self.onset:
          self.fight_m = round(d_point, 1)
        return None
    self.heading_out = float(heading)
    if turn_in is None:
      if self.release_m is None:
        self.release_m = round(d_point, 1)
    else:
      self.release_m = None
    return "closed" if d_point >= CLOSE_M else None

  def record(self, wall):
    went = went_way(self.heading_in, self.heading_out if self.heading_out is not None else self.heading_in)
    if went == other(side_of(self.intent)):
      self.overrides.add("went_other_way")
    return {"t": round(wall, 1), "rid": self.rid, "step": self.j, "slug": self.slug,
            "lat": self.lat, "lon": self.lon, "heading_in": round(self.heading_in, 1),
            "heading_out": round(self.heading_out, 1) if self.heading_out is not None else None,
            "intent": self.intent, "went": went,
            "onset_m": self.onset.get(went), "fight_m": self.fight_m,
            "release_m": self.release_m if went != "straight" else None, "corner_v": self.corner_v,
            "override": bool(self.overrides), "overrides": sorted(self.overrides), "engaged": self.engaged}
