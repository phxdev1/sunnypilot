"""The cars the Leaf's two rear corner radars track, as a list for the screens. Display and logging only.

Pure: stdlib only, no messaging, no params. hudd feeds it the bus 0 frames and serves the answer on /hud
("rear"), GET /rear and the Forge bus (topic "rear"). Nothing in steering, lane change or the planner reads it;
the live blind spot keeps coming from leaf_bsm.py.

Layout (decoded Dec 19 2026 from 112 drives, /opt/leaf-sp/leaf_rear_radar.dbc, sensor-audit.md sections 6 and 7):
  unit A = LEFT radar: status 0x3F0, objects 0x3F2 / 0x3F1 (zone), 0x3FC / 0x3FB (main tracks)
  unit B = RIGHT radar: status 0x3F3, objects 0x3F5 / 0x3F4 (zone), 0x3FE / 0x3FD (main tracks)
  The sides come from road edges (a curb on the left silences 0x3F0 on 40k frames, sensor-audit 7).
  Every object frame is one target in a common car frame: x + = ahead of the Leaf (nearest point of the car),
  y + = LEFT of the centreline, 0.02 m per bit, 13 bit signed; speeds 0.1 m/s per bit, 9 bit signed,
  longitudinal zero at raw -107. EF FF 7F F8 7F BF FF is an empty slot.
Scale confidence: lateral medium-high, longitudinal medium (it could be half), speeds medium-high.
"""
import math

STATUS = {0x3F0: "left", 0x3F3: "right"}
# address -> (side of the unit, slot). Zone slots are filled only while that unit's status bit is on.
SLOTS = {
  0x3F2: ("left", "zone"), 0x3F1: ("left", "zone"), 0x3FC: ("left", "track"), 0x3FB: ("left", "track"),
  0x3F5: ("right", "zone"), 0x3F4: ("right", "zone"), 0x3FE: ("right", "track"), 0x3FD: ("right", "track"),
}
ADDRS = frozenset(SLOTS) | frozenset(STATUS)

POS_SCALE = 0.02
SPEED_SCALE = 0.1
LONG_SPEED_ZERO = -107
POS_INVALID = 4095
SPEED_INVALID = 255
INIT_TRACK_STATE = 7

MS_TO_MPH = 2.23694
M_TO_FT = 3.28084

STALE_NS = 250_000_000  # five missed 20 Hz frames: the slot is empty
SIDE_Y_M = 1.2          # past this the car is in a neighbouring lane, inside it is behind (or ahead of) us
SAME_CAR_X_M = 2.0      # two slots this close are one car seen twice (zone and track, or both radars)
SAME_CAR_Y_M = 1.2
KEEP_ID_M = 4.0         # a car keeps its id from one read to the next while it moved less than this
MAX_TRACKS = 8


def _signed(v, bits):
  return v - (1 << bits) if v & (1 << (bits - 1)) else v


def decode_object(addr, dat):
  """One object frame to a dict, or None for an empty slot, the boot frame or a short frame."""
  if addr not in SLOTS or len(dat) < 8:
    return None
  b = dat
  long_raw = _signed(((b[0] & 0x1F) << 8) | b[1], 13)
  lat_raw = _signed((b[2] << 5) | (b[3] >> 3), 13)
  vlong_raw = _signed((b[4] << 1) | (b[5] >> 7), 9)
  vlat_raw = _signed(((b[5] & 0x7F) << 2) | (b[6] >> 6), 9)
  if long_raw == POS_INVALID or lat_raw == POS_INVALID or vlong_raw == SPEED_INVALID or (b[0] >> 5) == INIT_TRACK_STATE:
    return None
  unit, slot = SLOTS[addr]
  return {"addr": addr, "unit": unit, "slot": slot,
          "x": long_raw * POS_SCALE, "y": lat_raw * POS_SCALE,
          "v": (vlong_raw - LONG_SPEED_ZERO) * SPEED_SCALE,   # m/s, + = it moves forward relative to us
          "vy": vlat_raw * SPEED_SCALE,                        # m/s, + = toward the left
          "q": b[6] & 0x3F}


def decode_status(addr, dat):
  """Status byte 0 bits 2,3: something in that side's blind zone (the bit leaf_bsm.py reads)."""
  if addr not in STATUS or len(dat) < 1:
    return None
  return bool(dat[0] & 0x0C)


def side_of(x, y):
  """left / right past SIDE_Y_M, else behind or ahead in our own lane. A raw 0 y (angle not resolved, far behind)
  reads as behind: it is not evidence of a side."""
  if y > SIDE_Y_M:
    return "left"
  if y < -SIDE_Y_M:
    return "right"
  return "ahead" if x > 0.0 else "behind"


def closing_mps(x, v):
  """+ = the gap is shrinking. A car behind closes when it moves forward relative to us, one ahead when it falls back."""
  return v if x <= 0.0 else -v


class RearTracks:
  """Latest frame per slot in, merged cars with stable ids out."""

  def __init__(self):
    self._slots = {}   # addr -> (t_ns, obj or None)
    self._status = {}  # side -> (t_ns, bool)
    self._prev = []    # last answer's cars, for ids
    self._prev_t = None
    self._next_id = 1

  def update(self, t_ns, addr, dat):
    if addr in SLOTS:
      self._slots[addr] = (t_ns, decode_object(addr, dat))
    elif addr in STATUS:
      s = decode_status(addr, dat)
      if s is not None:
        self._status[STATUS[addr]] = (t_ns, s)

  def update_many(self, t_ns, frames):
    """frames: (addr, dat, bus) as card.py's can list carries them. Bus 0 only."""
    for addr, dat, bus in frames:
      if bus == 0 and addr in ADDRS:
        self.update(t_ns, addr, dat)

  def blind_spot(self, t_ns):
    out = {}
    for side in ("left", "right"):
      ts = self._status.get(side)
      out[side] = None if ts is None or t_ns - ts[0] > STALE_NS else ts[1]
    return out

  def _objects(self, t_ns):
    objs = [o for ts, o in self._slots.values() if o is not None and t_ns - ts <= STALE_NS]
    # zone slots first, then the steadier track: the first of each pair stands for the car
    objs.sort(key=lambda o: (o["slot"] != "zone", -o["q"]))
    cars = []
    for o in objs:
      if any(abs(o["x"] - c["x"]) < SAME_CAR_X_M and abs(o["y"] - c["y"]) < SAME_CAR_Y_M for c in cars):
        continue
      cars.append(o)
    cars.sort(key=lambda o: math.hypot(o["x"], o["y"]))
    return cars[:MAX_TRACKS]

  def _ids(self, cars, t_ns):
    dt = 0.0 if self._prev_t is None else max(0.0, (t_ns - self._prev_t) / 1e9)
    free = list(self._prev)
    out = []
    for o in cars:
      best, bd = None, KEEP_ID_M
      for p in free:
        d = math.hypot(o["x"] - (p["x"] + p["v"] * dt), o["y"] - p["y"])
        if d < bd:
          best, bd = p, d
      if best is not None:
        free.remove(best)
        o["id"] = best["id"]
      else:
        o["id"] = self._next_id
        self._next_id += 1
      out.append(o)
    self._prev, self._prev_t = out, t_ns
    return out

  def tracks(self, t_ns):
    """Cars nearest first: id, side, x / y in m (y + = left), ft (signed, + = ahead), closing / rel / lat in mph."""
    cars = self._ids(self._objects(t_ns), t_ns)
    return [{"id": o["id"],
             "side": side_of(o["x"], o["y"]),
             "x": round(o["x"], 2), "y": round(o["y"], 2),
             "ft": round(o["x"] * M_TO_FT),
             "closing_mph": round(closing_mps(o["x"], o["v"]) * MS_TO_MPH, 1),
             "rel_mph": round(o["v"] * MS_TO_MPH, 1),
             "lat_mph": round(o["vy"] * MS_TO_MPH, 1),
             "zone": o["slot"] == "zone",
             "radar": o["unit"],
             "q": o["q"]} for o in cars]

  def snapshot(self, t_ns):
    return {"tracks": self.tracks(t_ns), "blind_spot": self.blind_spot(t_ns)}


def moved(prev, cur, tol_m=0.3):
  """True when the rear list is worth sending again: a car came or went, or one moved tol_m."""
  pt, ct = (prev or {}).get("tracks") or [], (cur or {}).get("tracks") or []
  if [t["id"] for t in pt] != [t["id"] for t in ct]:
    return True
  if (prev or {}).get("blind_spot") != (cur or {}).get("blind_spot"):
    return True
  return any(abs(a["x"] - b["x"]) >= tol_m or abs(a["y"] - b["y"]) >= tol_m for a, b in zip(pt, ct))
