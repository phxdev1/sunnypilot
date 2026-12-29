"""Canopy merge plan (Mark, Dec 24 2026: "Do we plan a merge before we attempt it?" Today: no).

Before any lane change starts, DesireHelper asks plan() with what it knows this frame and only starts on "go".
Pure: stdlib only, no openpilot imports, so it is unit tested as it runs. Every verdict is logged with its inputs
(cloudlog `canopy_merge_plan`, decisions.jsonl feature `merge_plan`) by the caller, so it can be scored after a drive.

Verdicts
  "no"   something structural: no lane that way, a turn too close, the brake, too slow. Nothing to wait for.
  "wait" something that may clear: a car in the blind spot, a car coming up in the target lane.
  "go"   nothing in the way that Canopy can see.
A "no" beats a "wait". Bad or missing input fails closed except where the fallback is today's rule (below).

Lane there?  blinker_intent.lanes_now's count toward the road edge on that side (n, conf), the model's road edge
  flag on that side, and the route or map lane count where known. Edge -> no. A confident count of 0 -> no. Map
  says 0 -> no. Camera and map disagreeing -> no. Unknown (no confident count, no map) passes under the freeway
  rule (today's 50+ mph change does not need a count) and fails under require_lanes (the city rule, B).
Rear.  hudd decodes the rear corner radars (rear_radar.py) and writes the tracks to REAR_PATH with a monotonic
  stamp (RearWriter, like turn_phase.py). plan() takes the record: a tracked car behind us (x < 0) in the next-lane
  band (LANE_BAND_M) on the change's own side (radar y + is left, settled Dec 29, bsm_abort.py) closing so that it
  reaches our rear bumper inside TTA_MIN_S is "wait rear_closing"; one inside GAP_MIN_M is "wait rear_close". A car
  the radar tracks ahead of the bumper in that band (it reaches about 12 m ahead on the recorded merges) is beside us:
  inside GAP_MIN_M "wait ahead_close", falling back onto us inside TTA_MIN_S "wait ahead_closing". Missing, stale or
  bad rear data is "unknown": the verdict falls back to exactly today's blind spot rule and says so (rear =
  "unknown"), so the freeway changes that work today keep working.
  Thresholds from Mark's 297 recorded changes (/opt/leaf-sp/merge-plan/data/measure.json): at the start of the
  159 changes that went through, the nearest closing car in the band had TTA p10 1.7 s, p25 3.3 s and gap p5 6.8 m;
  of the cancelled ones TTA p5 0.75 s. TTA_MIN_S 2.5 sits between what he took and what got pulled back;
  GAP_MIN_M 5 is under every accepted gap.
Ahead.  The change needs need_m = v x (PAUSE_S + CHANGE_S) before the next route maneuver, lane drop or stop line
  the caller knows (route["next_m"]). CHANGE_S is the measured time from the start of the lateral move to the
  line crossing: city (25 to 50 mph) p95 3.94 s of 93 changes, freeway p95 3.74 s of 66 (measure.json).
Pedals.  The brake, or slowing harder than ACCEL_MIN, is "no" (the same limits his nudge has today).
"""
import json
import math
import os
import time

MPH = 0.44704
SPEED_MIN = 25 * MPH
CITY_MAX = 50 * MPH
PAUSE_S = 2.0            # lc_announce.PAUSE_S
CHANGE_S_CITY = 4.0      # p95 of 93 recorded city changes, start of move to line crossing
CHANGE_S_FWY = 3.8       # p95 of 66 recorded freeway changes
ACCEL_MIN = -1.0         # desire_helper.NUDGE_MIN_ACCEL
LANE_CONF_MIN = 0.5      # route_turn.LANE_CONF_MIN
LANE_BAND_M = (1.2, 5.5)  # |y| of a car in the next lane (rear_radar.SIDE_Y_M to a lane and a half beyond)
TTA_MIN_S = 2.5
GAP_MIN_M = 5.0
CLOSING_MIN_MPS = 0.3    # slower than this is not closing
BSM_EITHER_SIDE = False  # bsm_abort.BSM_EITHER_SIDE (kept here so this module stays stdlib only): own side counts

SHM_DIR = os.environ.get("CANOPY_BANNER_DIR", "/dev/shm/canopy")
REAR_PATH = os.path.join(SHM_DIR, "rear_tracks")
REAR_STALE_S = 0.5       # the radar is 20 Hz and hudd writes at its rear rate (4 Hz)
MERGE_PATH = os.path.join(SHM_DIR, "merge.json")
MERGE_STALE_S = 2.0

WHY_TEXT = {
  "ok": "Clear to merge",
  "not_active": "Canopy is not steering",
  "speed": "Too slow to merge",
  "changing": "Lane change under way",
  "edge": "No lane that way, road edge",
  "no_lane": "No lane that way",
  "lanes_unknown": "Can't see the lanes that way yet",
  "lanes_disagree": "Camera and map disagree about the lanes",
  "blind_spot": "Car in the blind spot",
  "rear_closing": "Car coming up fast behind",
  "rear_close": "Car right behind in that lane",
  "ahead_close": "Car right beside, ahead in that lane",
  "ahead_closing": "Car ahead in that lane falling back",
  "turn_ahead": "Turn coming up too soon",
  "brake": "Brake is on",
  "slowing": "Slowing down",
  "city_off": "City merges are off, nudge to change",
  "no_route": "No lane guidance on this route",
  "in_lane": "Already in a lane the route accepts",
  "blinker_off": "Signal turned off",
  "opposite_blinker": "Other signal on",
  "torque_against": "Steered against it",
  "nav_swipe": "Cancelled on Nav",
  "blocked_too_long": "Waited too long after the tap",
  "slowed_to_turn": "Slowed or turned, not a merge",
  "error": "Merge check failed",
}
WHY_CODES = tuple(WHY_TEXT)


def _f(x):
  v = float(x)
  if not math.isfinite(v):
    raise ValueError("not finite")
  return v


def _lanes(lanes, require_lanes):
  """("no", why) or None, plus the count to report."""
  if lanes is None:
    lanes = {}
  if bool(lanes.get("edge", False)):
    return ("no", "edge"), 0
  n, conf, map_n = lanes.get("n"), lanes.get("conf"), lanes.get("map_n")
  n = None if n is None else int(n)
  conf = 0.0 if conf is None else _f(conf)
  map_n = None if map_n is None else int(map_n)
  cam = n if (n is not None and conf >= LANE_CONF_MIN) else None
  if cam is not None and map_n is not None and (cam > 0) != (map_n > 0):
    return ("no", "lanes_disagree"), cam
  if (map_n is not None and map_n <= 0) or (cam is not None and cam <= 0):
    return ("no", "no_lane"), 0
  if cam is None and map_n is None and require_lanes:
    return ("no", "lanes_unknown"), None
  return None, (cam if cam is not None else map_n)


def _in_band(y, side):
  """A track in the next lane on the change's own side (radar y + is left; both sides while BSM_EITHER_SIDE)."""
  lo, hi = LANE_BAND_M
  if not (lo < abs(y) < hi):
    return False
  if BSM_EITHER_SIDE:
    return True
  return y > 0.0 if side == "left" else y < 0.0


def _rear(rear, side):
  """(("wait", why) or None, closing summary, "ok" | "unknown"). rear None or malformed is "unknown".
  Behind (x < 0): gap = -x, closing when v > 0 (it gains on us). Ahead of the bumper (x >= 0, the radar's reach is
  about 12 m): gap = x, closing when v < 0 (it falls back onto us). The summary is the nearest car behind (gap, closing,
  tta) and `ahead_m`, the nearest beside or ahead."""
  if rear is None or not isinstance(rear, dict) or not isinstance(rear.get("tracks"), list):
    return None, {"n": None, "gap_m": None, "closing_mps": None, "tta_s": None, "ahead_m": None}, "unknown"
  n, worst, ahead = 0, None, None   # worst = (tta, gap, closing) behind
  hit = None
  for t in rear["tracks"]:
    x, y, v = _f(t["x"]), _f(t["y"]), _f(t["v"])
    if not _in_band(y, side):
      continue
    n += 1
    if x < 0.0:
      gap = -x
      tta = gap / v if v > CLOSING_MIN_MPS else math.inf
      if worst is None or tta < worst[0]:
        worst = (tta, gap, v)
      if gap < GAP_MIN_M:
        hit = "rear_close" if hit is None else hit
      elif tta < TTA_MIN_S:
        hit = "rear_closing" if hit is None else hit
    else:
      gap = x
      tta = gap / -v if v < -CLOSING_MIN_MPS else math.inf
      ahead = gap if ahead is None else min(ahead, gap)
      if gap < GAP_MIN_M:
        hit = "ahead_close" if hit is None else hit
      elif tta < TTA_MIN_S:
        hit = "ahead_closing" if hit is None else hit
  summary = {"n": n, "gap_m": None if worst is None else round(worst[1], 1),
             "closing_mps": None if worst is None else round(worst[2], 2),
             "tta_s": None if worst is None or not math.isfinite(worst[0]) else round(worst[0], 2),
             "ahead_m": None if ahead is None else round(ahead, 1)}
  return (("wait", hit) if hit else None), summary, "ok"


def clear(side, blind_spot, rear):
  """The clear check alone, for a change toward side now: (why or None, closing summary, rear state). The blind spot
  on the change's own side (bsm_abort.side_occupied), then the rear radar band. Never raises: a fault is "error"."""
  try:
    going_left = side == "left"
    bs_l, bs_r = bool(blind_spot[0]), bool(blind_spot[1])
    occupied = (bs_l or bs_r) if BSM_EITHER_SIDE else (bs_l if going_left else bs_r)
    rear_wait, closing, rear_state = _rear(rear, side)
    if occupied:
      return "blind_spot", closing, rear_state
    return (rear_wait[1] if rear_wait else None), closing, rear_state
  except Exception:
    return "error", {"n": None, "gap_m": None, "closing_mps": None, "tta_s": None, "ahead_m": None}, "unknown"


def plan(side, v_ego, lanes, blind_spot, rear, route, brake, accel, *, require_lanes=False, lateral_active=True):
  """One verdict for a change toward side ("left" | "right") right now. Never raises: a fault is ("no", "error")."""
  out = {"verdict": "no", "why": "error", "side": side, "lanes_to_go": None, "need_m": None, "room_m": None,
         "closing": {"n": None, "gap_m": None, "closing_mps": None, "tta_s": None}, "rear": "unknown"}
  try:
    v = _f(v_ego)
    band = "city" if v < CITY_MAX else "fwy"
    need = v * (PAUSE_S + (CHANGE_S_CITY if band == "city" else CHANGE_S_FWY))
    out["need_m"] = round(need, 1)
    out["band"] = band
    nos, waits = [], []
    if not lateral_active:
      nos.append("not_active")
    if v < SPEED_MIN:
      nos.append("speed")
    if bool(brake):
      nos.append("brake")
    if accel is not None and _f(accel) < ACCEL_MIN:
      nos.append("slowing")
    lane_no, count = _lanes(lanes, require_lanes)
    if lane_no:
      nos.append(lane_no[1])
    out["lanes_to_go"] = 1 if count is None else max(1, int(count)) if count else count
    if route is not None and route.get("next_m") is not None:
      room = _f(route["next_m"])
      out["room_m"] = round(room, 1)
      if room < need:
        nos.append("turn_ahead")
    clear_why, closing, rear_state = clear(side, blind_spot, rear)
    out["closing"], out["rear"] = closing, rear_state
    if clear_why == "error":
      raise ValueError("clear check failed")
    if clear_why:
      waits.append(clear_why)
    if nos:
      out["verdict"], out["why"] = "no", nos[0]
    elif waits:
      out["verdict"], out["why"] = "wait", waits[0]
    else:
      out["verdict"], out["why"] = "go", "ok"
    return out
  except Exception as e:   # fail closed, and say so
    out["verdict"], out["why"], out["error"] = "no", "error", f"{type(e).__name__}: {e}"[:80]
    return out


# --- rear tracks, hudd -> modeld ---------------------------------------------------------------------------------

class RearWriter:
  """hudd writes the decoded rear tracks here every rear step. Never raises."""

  def __init__(self, path=REAR_PATH, clock=time.monotonic):
    self.path, self.clock = path, clock

  def publish(self, tracks):
    try:
      rec = {"t": round(float(self.clock()), 3),
             "tracks": [{"x": round(float(t["x"]), 2), "y": round(float(t["y"]), 2), "v": round(float(t["v"]), 2),
                         "side": t.get("side")} for t in tracks]}
      parent = os.path.dirname(self.path)
      if parent:
        os.makedirs(parent, exist_ok=True)
      tmp = f"{self.path}.tmp"
      with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(rec, separators=(",", ":")))
      os.replace(tmp, self.path)
    except Exception:
      pass


def read_rear(path=REAR_PATH, now=None):
  """(record, "ok") only when fresh and well formed, else (None, "missing" | "stale" | "bad")."""
  try:
    with open(path, encoding="utf-8") as f:
      rec = json.loads(f.read(8192))
  except FileNotFoundError:
    return None, "missing"
  except Exception:
    return None, "bad"
  try:
    t = float(rec["t"])
    now = time.monotonic() if now is None else now
    if not math.isfinite(t) or not (0.0 <= now - t <= REAR_STALE_S):
      return None, "stale"
    if not isinstance(rec.get("tracks"), list):
      return None, "bad"
    for tr in rec["tracks"]:
      _f(tr["x"]), _f(tr["y"]), _f(tr["v"])
  except Exception:
    return None, "bad"
  return rec, "ok"


# --- the merge record, modeld -> hudd -> Nav ------------------------------------------------------------------

class MergeLive:
  """DesireHelper publishes ready / auto / plan for Nav (hudd /hud "merge", GET /merge). Never raises."""

  def __init__(self, path=MERGE_PATH, wall=time.time):
    self.path, self._wall = path, wall
    self._last = None

  def publish(self, ready, auto, plan, force=False):
    try:
      key = json.dumps([ready, auto, plan], sort_keys=True, separators=(",", ":"))
      now = self._wall()
      if not force and self._last is not None and key == self._last[0] and now - self._last[1] < 0.5:
        return
      self._last = (key, now)
      rec = {"t": round(float(now), 2), "ready": ready, "auto": auto, "plan": plan}
      parent = os.path.dirname(self.path)
      if parent:
        os.makedirs(parent, exist_ok=True)
      tmp = f"{self.path}.tmp"
      with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(rec, separators=(",", ":")))
      os.replace(tmp, self.path)
    except Exception:
      pass


def read_merge(path=MERGE_PATH, wall=None):
  """The record while under MERGE_STALE_S old and well formed, else None."""
  try:
    with open(path, encoding="utf-8") as f:
      d = json.load(f)
    wall = time.time() if wall is None else wall
    if not isinstance(d, dict) or wall - float(d.get("t", 0.0)) > MERGE_STALE_S:
      return None
    if not isinstance(d.get("ready"), dict) or not isinstance(d.get("auto"), dict):
      return None
    return d
  except Exception:
    return None


# --- the blinker lamp, for Nav's pulse -------------------------------------------------------------------------

LAMP_ADDR = 0x60D        # bus 0; byte 1 bit 5 = left lamp, bit 6 = right lamp, flashing with the real lamp
LAMP_PERIOD_S = 0.7      # 13,622 recorded flashes: p10 to p90 all 0.70 s (/opt/leaf-sp/lc-announce/timing/results.json)
LAMP_STALE_S = 2.0


class LampTracker:
  """The turn signal lamp off CAN 0x60D (carState's blinker is the steady stalk status, not the lamp). hudd feeds it
  every 0x60D frame; view() is the "lamp" field of /hud "merge"."""

  def __init__(self):
    self.on = False
    self.t_edge = None
    self.t_seen = None

  def update(self, addr, dat, now):
    if addr != LAMP_ADDR or len(dat) < 2:
      return
    on = bool(dat[1] & 0x60)
    self.t_seen = now
    if on != self.on or self.t_edge is None:
      self.on, self.t_edge = on, now

  def view(self, now):
    if self.t_seen is None or now - self.t_seen > LAMP_STALE_S:
      return {"on": False, "t": None, "period_s": LAMP_PERIOD_S}
    return {"on": self.on, "t": round(self.t_edge, 3), "period_s": LAMP_PERIOD_S}


def merge_view(path=MERGE_PATH, lamp=None, wall=None, now=None):
  """The /hud "merge" object: modeld's record with the lamp joined, or None when the record is stale or missing."""
  d = read_merge(path, wall=wall)
  if d is None:
    return None
  now = time.monotonic() if now is None else now
  out = {k: d.get(k) for k in ("t", "ready", "auto", "plan")}
  out["lamp"] = lamp.view(now) if lamp is not None else {"on": False, "t": None, "period_s": LAMP_PERIOD_S}
  return out
