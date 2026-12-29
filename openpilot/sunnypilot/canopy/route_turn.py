"""Canopy route turn: the route leans the model's turn intent.

Zia pushes the active route to /data/canopy/lookahead/nav.json:
  {"v":1, "asof":s, "active":bool, "rid":str, "p":[[lat,lon],...],
   "steps":[{"i":index into p, "a":slug, "t":text, "lane":text, "lat", "lon"}]}

Coming up on a left or right the route takes, this gives DesireHelper the desire the blinker-driven
lane turn would (turnLeft / turnRight), or keepLeft / keepRight before a keep, fork or ramp, so the
model's planned path bends that way with no blinker. Not a lane change and not a steer of its own:
the wheel still follows the model.

Turns: from max(20 m, lead at v_ego) out until 15 m past the point, below 30 mph only. The lead is
1.5 s plus 2 s per 90 deg the route turns (bearing 30 m before the point vs 30 m after), 1.5 to 4.5 s;
under 25 deg it is a bend the model follows already and gets no turn desire. Keep, fork,
ramp: from max(150 m, 6 s) out until 30 m past, any speed. The opposite blinker, or his torque
against the lean past the car's steeringPressed threshold, drops it for the rest of that step. A
same-side blinker leaves the lane turn in charge, and a lane change in progress always wins.

Lead-in: from LEAD_IN_M out to that window, when the step's lane text names a side ("use the left 2
lanes") and blinker_intent's lane count says the car is surely not in one of those lanes, keepLeft /
keepRight toward them, any speed. Intent only: it never starts a lane change. No lane text, "any lane",
or an unsure count: nothing. Cancelled as above, and the cancel goes on that step's pass as an override.

Each spot learns from how he drives it (route_turn_learn): from its second pass the lead is where
his own turn-in began and the release where he straightened out, and a side he took on 2 of his last 3
passes against the route's wins there. A spot is never skipped; the log names learned or computed.

Off with /data/canopy/route_turn_off (settings page "route turn"). Each change of output goes to the
decision log, with why when it is none. No network, never raises; nav.json and the off flag are
stat'ed at most once a second and nav.json is reloaded only when its mtime changes.

No active route: the intersection ahead on the car's line (route_turn_habits, same approach bucket) leans
the way his habits say when the most specific context has p >= 0.8, with the turn window, speed cap,
overrides and learning above (no route geometry: a 90 deg turn). A route, when active, always wins.
Off with /data/canopy/route_turn_habits_off (settings page "route turn habits").

While the output is not none, the comma screen's arrow reads it and the feet to the maneuver from
route_turn_live.json on tmpfs (LIVE_HZ, once more when it goes back to none). No coordinates.

Inside a maneuver's window, given the plan's path, the route's curvature through it is compared with the
plan's (route_turn_curve), logged and published per maneuver. Shadow: it never changes the output.
"""
import bisect
import json
import re
import math
import os
import time

try:
  from openpilot.sunnypilot.canopy.decision_log import log_decision as _log_decision
except Exception:
  _log_decision = None
try:
  from openpilot.sunnypilot.canopy import settings_store
except Exception:
  settings_store = None
try:
  from openpilot.sunnypilot.canopy.banner import BANNER_DIR
except Exception:
  BANNER_DIR = "/dev/shm/canopy"
LANE_CONF_MIN = 0.5      # blinker_intent's lane_conf_min
_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


def blindspot_busy(cs):
  """True unless both rear radars report clear. A car state without the fields counts as busy (fail closed)."""
  try:
    return bool(cs.leftBlindspot) or bool(cs.rightBlindspot)
  except AttributeError:
    return True


def parse_lane(text):
  """(side, lanes) from lane guidance text, either may be None. side is 'any' for "any lane"."""
  t = str(text or "").lower()
  if not t.strip():
    return None, None
  if "any lane" in t:
    return "any", None
  i_l, i_r = t.find("left"), t.find("right")
  side = None
  if i_l >= 0 and (i_r < 0 or i_l < i_r):
    side = "left"
  elif i_r >= 0:
    side = "right"
  m = re.search(r"\b(\d|one|two|three|four|five)\b", t)
  if m:
    k = int(m.group(1)) if m.group(1).isdigit() else _NUMBERS[m.group(1)]
  elif re.search(r"\blane\b", t):
    k = 1
  else:
    k = None
  return side, k
from openpilot.sunnypilot.canopy import route_turn_learn as learn
from openpilot.sunnypilot.canopy import route_turn_curve as curve
from openpilot.sunnypilot.canopy import route_turn_habits as habits

FEATURE = "route_turn"
HABITS_FEATURE = "route_turn_habits"
HABIT_RID = "habit"       # pass and cancel ids of a habit lean: (HABIT_RID, key)
NAV_PATH = "/data/canopy/lookahead/nav.json"
STALE_S = 6 * 3600.
REFRESH_S = 1.0
MATCH_M = 40.
MATCH_DEG = 45.
STOPPED_MS = 1.0          # below this the GPS bearing wanders: keep the last match
MS_PER_MPH = 0.44704

# turn lead: clamp(LEAD_BASE_S + LEAD_PER_90_S * heading change / 90, LEAD_MIN_S, LEAD_MAX_S) at v_ego
LEAD_BASE_S, LEAD_PER_90_S, LEAD_MIN_S, LEAD_MAX_S = 1.5, 2.0, 1.5, 4.5
TURN_FROM_M, TURN_PAST_M = 20., 15.
SHARP_M = 30.             # heading change: route bearing this far before the point vs this far after
TURN_IN_M, TURN_OUT_M = 30., 40.   # maneuver_turn: in-bearing this far before the point, out-bearing this far after
BEND_DEG = 25.            # a turn under this is a road bend the model follows already
TURN_MAX_MS = 30. * MS_PER_MPH
KEEP_FROM_M, KEEP_FROM_S, KEEP_PAST_M = 150., 6.0, 30.
LEAD_IN_M = 250.          # lane lead-in: from here to the maneuver's own window

# slugs that are no maneuver of their own: look past them to the next one
PASS_SLUGS = {"straight", "depart", "continue", "name-change", "merge"}
_TURN_HEADS = ("turn", "slight", "sharp")
_KEEP_HEADS = ("keep", "fork", "ramp", "exit", "off")
M_PER_DEG_LAT = 111320.
FT_PER_M = 3.28084
LIVE_PATH = os.path.join(BANNER_DIR, "route_turn_live.json")
LIVE_HZ = 2.0
LIVE_STALE_S = 2.0
MATCH_PATH = "/dev/shm/canopy/route_turn_match.json"   # this frame's match, for curve_regen in plannerd
MATCH_HZ = 2.0
MATCH_BEAT_S = 1.0        # rewritten this often while the match holds still (stopped), so it never reads stale
AHEAD_M = 400.            # route points in the match file, from the car
ARROWS = ("turnLeft", "turnRight", "keepLeft", "keepRight")


def _angle_diff(a, b):
  return abs((a - b + 180.0) % 360.0 - 180.0)


def turn_lead_s(sharp):
  """Seconds of lead before a turn the route bends `sharp` degrees at; a 90 deg turn when unmeasured."""
  sharp = 90. if sharp is None else sharp
  return min(max(LEAD_BASE_S + LEAD_PER_90_S * sharp / 90., LEAD_MIN_S), LEAD_MAX_S)


def desire_for_slug(slug):
  """'turnLeft' / 'turnRight' / 'keepLeft' / 'keepRight' for a route slug, else None (uturn, roundabout...)."""
  parts = str(slug or "").strip().lower().split("-")
  if len(parts) < 2 or parts[-1] not in ("left", "right"):
    return None
  side = "Left" if parts[-1] == "left" else "Right"
  if parts[0] in _TURN_HEADS:
    return "turn" + side
  if parts[0] in _KEEP_HEADS:
    return "keep" + side
  return None


def lane_wish(text):
  """('left' | 'right', lanes from that edge) the step's lane text asks for, else (None, None).
  The first side named wins ("use the left 2 lanes to turn right" is left); "any lane" is none."""
  side, k = parse_lane(text)
  if side not in ("left", "right"):
    return None, None
  return side, k or 1


def _off(base_dir, feature=FEATURE):
  if settings_store is None:
    return False
  try:
    return not settings_store.flag(feature).get(base_dir)
  except Exception:
    return False


def live(path=None, wall=None):
  """(desire, feet) for the arrow on the comma screen, else None. A file older than LIVE_STALE_S is none."""
  try:
    with open(path or LIVE_PATH) as f:
      d = json.load(f)
    wall = time.time() if wall is None else wall
    desire, ft = d.get("desire"), d.get("ft")
    if desire not in ARROWS or ft is None or wall - float(d.get("t", 0.)) > LIVE_STALE_S:
      return None
    return desire, max(int(ft), 0)
  except Exception:
    return None


class RouteTurn:
  """Runs in DesireHelper.update (modeld) every model frame."""

  def __init__(self, path=NAV_PATH, base_dir=None, learned_path=None, passes_path=None, live_path=None,
               lanes=None, match_path=None, habits_path=None):
    self.path = path
    self.lanes = lanes         # side -> (lanes to that road edge, confidence): blinker_intent.lanes_now
    self._lead_override = None  # ((rid, step), why) a lead-in cancel, for that step's pass
    self.live_path = live_path or LIVE_PATH
    self._live_t = -1e9
    self._live_out = None
    self.match_path = match_path or MATCH_PATH
    self._match_t = -1e9
    self._match_key = None     # (rid, segment, along) last written
    self.base_dir = base_dir
    self.book = learn.SpotBook(learned_path or learn.LEARNED_PATH)
    self.passes_path = passes_path or learn.PASSES_PATH
    self._pass = None          # the pass through the maneuver being driven now
    self._window = None        # ((rid, step), along, dist, ctx) while inside a maneuver's window this frame
    self.curve = curve.Shadow()
    self.habits = habits.Habits(habits_path or habits.HABITS_PATH)
    self.habits_off = False
    self._habit = None         # {"key", "lat", "lon", "hdg", "pred"} the intersection ahead while no route is active
    self._wall = 0.
    self.mtime = None
    self.status = "missing"
    self.off = False
    self._next_stat = -1e9
    self._cancelled = None     # (rid, step index) the driver called off
    self._last = None          # output last logged
    self.why = None
    self._clear()

  def _clear(self):
    self.rid, self.asof, self.active = None, 0., False
    self.steps, self.pts, self.xy, self.cum, self.brg = [], [], [], [], []
    self._lat0, self._m_lon = 0., M_PER_DEG_LAT
    self._k = None
    self._along = None

  def refresh(self, now):
    if now < self._next_stat:
      return
    self._next_stat = now + REFRESH_S
    self.off = _off(self.base_dir)
    self.habits_off = _off(self.base_dir, HABITS_FEATURE)
    try:
      mtime = os.stat(self.path).st_mtime
    except OSError:
      self.mtime, self.status = None, "missing"
      self._clear()
      return
    if mtime == self.mtime:
      return
    self.mtime = mtime
    self._clear()
    try:
      with open(self.path) as f:
        self._load(json.load(f))
      self.status = "ok"
    except Exception:
      self._clear()
      self.status = "bad"

  def _load(self, d):
    pts = [(float(a), float(b)) for a, b in d["p"]]
    if len(pts) < 2:
      raise ValueError("short route")
    steps = []
    for s in d.get("steps", []):
      if isinstance(s, dict):
        steps.append(dict(s, i=min(max(int(s["i"]), 0), len(pts) - 1)))
    self.rid = str(d.get("rid", ""))
    self.asof = float(d.get("asof", 0.))
    self.active = bool(d.get("active", False))
    self._lat0 = sum(p[0] for p in pts) / len(pts)
    self._m_lon = M_PER_DEG_LAT * math.cos(math.radians(self._lat0))
    self.steps = steps
    self.pts = pts
    self.xy = [self._proj(a, b) for a, b in pts]
    self.cum, self.brg = [0.], []
    for (ax, ay), (bx, by) in zip(self.xy, self.xy[1:]):
      self.cum.append(self.cum[-1] + math.hypot(bx - ax, by - ay))
      self.brg.append(math.degrees(math.atan2(bx - ax, by - ay)) % 360.)

  def _at(self, m):
    """(x, y) on the route m metres along it, held to its ends."""
    m = min(max(m, 0.), self.cum[-1])
    k = min(max(bisect.bisect_right(self.cum, m) - 1, 0), len(self.cum) - 2)
    seg = self.cum[k + 1] - self.cum[k]
    t = (m - self.cum[k]) / seg if seg > 0. else 0.
    (ax, ay), (bx, by) = self.xy[k], self.xy[k + 1]
    return ax + t * (bx - ax), ay + t * (by - ay)

  def _heading_change(self, i):
    """Degrees the route turns at point i: its bearing over SHARP_M in vs SHARP_M out.
    None at a route end, where one side has no length to measure."""
    (ax, ay), (bx, by), (cx, cy) = self._at(self.cum[i] - SHARP_M), self.xy[i], self._at(self.cum[i] + SHARP_M)
    if math.hypot(bx - ax, by - ay) < 1. or math.hypot(cx - bx, cy - by) < 1.:
      return None
    return _angle_diff(math.degrees(math.atan2(bx - ax, by - ay)), math.degrees(math.atan2(cx - bx, cy - by)))

  def maneuver_turn(self):
    """Signed heading change (clockwise positive) across the route maneuver whose window the car is in this frame:
    route bearing over TURN_IN_M into its point vs TURN_OUT_M out of it. None with no such maneuver."""
    try:
      w = self._window
      if w is None or w[0][0] != self.rid:
        return None
      i = self.steps[w[0][1]]["i"]
      (ax, ay), (bx, by), (cx, cy) = self._at(self.cum[i] - TURN_IN_M), self.xy[i], self._at(self.cum[i] + TURN_OUT_M)
      if math.hypot(bx - ax, by - ay) < 1. or math.hypot(cx - bx, cy - by) < 1.:
        return None
      b_in, b_out = math.degrees(math.atan2(bx - ax, by - ay)), math.degrees(math.atan2(cx - bx, cy - by))
      return (b_out - b_in + 180.) % 360. - 180.
    except Exception:
      return None

  def habit_exit(self, side):
    """Mark's usual exit heading turning to side (+1 left, -1 right) at the intersection ahead, while no route is
    active; else None."""
    try:
      t = self._habit
      if t is None:
        return None
      return self.habits.exit_heading(t["key"], self._wall, "left" if side > 0 else "right")
    except Exception:
      return None

  def located(self):
    """(rid, along-route metres) of this frame's match on a usable route, else None. For closure_move."""
    a = self._along
    if not isinstance(a, float) or self._usable(self._wall) != "ok":
      return None
    return self.rid, a

  def _proj(self, lat, lon):
    return (lon * self._m_lon, (lat - self._lat0) * M_PER_DEG_LAT)

  def _usable(self, wall):
    if self.status != "ok":
      return self.status
    if not self.active:
      return "inactive"
    if wall - self.asof > STALE_S:
      return "stale"
    return "ok"

  def match(self, lat, lon, heading):
    """Along-route metres of the car on the nearest segment within MATCH_M and MATCH_DEG, else None.
    Searches a short stretch ahead of the last match first, the whole route only when that misses."""
    n = len(self.xy) - 1
    cx, cy = self._proj(lat, lon)
    hit = None
    if self._k is not None:
      hit = self._best(cx, cy, heading, range(max(0, self._k - 2), min(n, self._k + 50)))
    if hit is None:
      hit = self._best(cx, cy, heading, range(n))
    if hit is None:
      self._k = None
      return None
    self._k = hit[1]
    return hit[2]

  def _best(self, cx, cy, heading, ks):
    best = None
    for k in ks:
      seg = self.cum[k + 1] - self.cum[k]
      if seg <= 0. or _angle_diff(self.brg[k], heading) > MATCH_DEG:
        continue
      (ax, ay), (bx, by) = self.xy[k], self.xy[k + 1]
      t = min(max(((cx - ax) * (bx - ax) + (cy - ay) * (by - ay)) / (seg * seg), 0.), 1.)
      d = math.hypot(cx - (ax + t * (bx - ax)), cy - (ay + t * (by - ay)))
      if d <= MATCH_M and (best is None or d < best[0]):
        best = (d, k, self.cum[k] + t * seg)
    return best

  def ahead(self):
    """{"next_m", "slug", "lane"} of the next maneuver on a usable route from this frame's match, else None. For
    merge v2's zone (room before the next turn or exit; canopy-merge-plan b644c77f4 wrote it). Never raises."""
    try:
      loc = self.located()
      if loc is None:
        return None
      nxt = self.next_step(loc[1])
      if nxt is None:
        return None
      j, step, desire, dist = nxt
      return {"next_m": round(float(dist), 1), "slug": str(step.get("a", "")), "lane": step.get("lane")}
    except Exception:
      return None

  def next_step(self, along):
    """(index, step, desire, metres to its point) of the next maneuver not yet released, or None.
    Negative metres: the car is past the point but still inside its release distance."""
    for j, s in enumerate(self.steps):
      slug = str(s.get("a", "")).lower()
      if slug in PASS_SLUGS:
        continue
      desire = desire_for_slug(slug)
      past = KEEP_PAST_M if desire and desire.startswith("keep") else TURN_PAST_M if desire else 0.
      release = learn.learned_release(self._spot(j)) if desire else None
      past = release if release is not None else past
      dist = self.cum[s["i"]] - along
      if dist > -past:
        return j, s, desire, dist
    return None

  def _spot(self, j, rid=None):
    """Learned state of step j while its pass is open, else None (beyond OBSERVE_M nothing is learned)."""
    p = self._pass
    if p is None or p.id != (self.rid if rid is None else rid, j):
      return None
    return self.book.get(p.key(), self._wall)

  def update(self, carstate, gps, v_ego, lane_changing, now=None, wall=None, curvature=None, plan_xy=None):
    """'turnLeft' / 'turnRight' / 'keepLeft' / 'keepRight' for the model's desire now, else None.
    curvature: the plan's with openpilot in control, else the measured one; yawRate / v_ego if not given.
    plan_xy: (x, y) of the plan's path in the car frame (modelV2.position), for the curvature shadow only."""
    self._window = None
    try:
      now = time.monotonic() if now is None else now
      wall = time.time() if wall is None else wall
      self._wall = wall
      out, why, ctx = self._evaluate(carstate, gps, float(v_ego), lane_changing, now, wall, curvature)
    except Exception:
      out, why, ctx = None, "error", {}
    if out in ("keepLeft", "keepRight") and blindspot_busy(carstate):
      # a keep lean can carry the car over a line: same fail-safe as automatic lane changes, both rear radars clear
      out, why = None, "blindspot"
    self.why = why
    self._curve(plan_xy, ctx)
    self._log(out, why, ctx, v_ego, gps)
    self._live(out, ctx, now, wall)
    return out

  def _locate(self, gps, v_ego):
    """Along-route metres of the car, or None; "no_gps" when it can't be matched at all."""
    if v_ego < STOPPED_MS and self._along is not None:
      return self._along
    if not gps or None in tuple(gps)[:3]:
      return "no_gps"
    self._along = self.match(*tuple(gps)[:3])
    return self._along

  def _evaluate(self, cs, gps, v_ego, lane_changing, now, wall, curvature=None):
    self.refresh(now)
    status = self._usable(wall)
    # the match is published whatever this feature's setting: curve_regen reads it
    along = self._locate(gps, v_ego) if status == "ok" else None
    self._publish_match(along if isinstance(along, float) else None, now, wall)
    if self.off:
      return None, "off", {}
    if status != "ok":
      return self._habit_lean(cs, gps, v_ego, lane_changing, now, wall, curvature, status)
    self._habit = None
    ctx = {"rid": self.rid}
    if along == "no_gps":
      return None, "no_gps", ctx
    self._observe(cs, gps, v_ego, along, wall, curvature)
    if along is None:
      return None, "off_route", ctx
    nxt = self.next_step(along)
    if nxt is None:
      return None, "no_step", ctx
    j, step, desire, dist = nxt
    ctx.update(step=j, slug=step.get("a"), desire=desire, dist=round(dist, 1))
    if desire is None:
      return None, "slug", ctx
    spot = self._spot(j)
    side = learn.learned_side(spot, learn.side_of(desire))
    if side != learn.side_of(desire):
      ctx.update(route_desire=desire, desire=learn.with_side(desire, side))
      desire = ctx["desire"]
    turn = desire.startswith("turn")
    sharp = self._heading_change(step["i"]) if turn else None
    reach = max(TURN_FROM_M, turn_lead_s(sharp) * v_ego) if turn else max(KEEP_FROM_M, KEEP_FROM_S * v_ego)
    onset = learn.learned_onset(spot)
    reach = onset if onset is not None else reach
    ctx.update(direction="learned" if "route_desire" in ctx else "computed",
               timing="learned" if onset is not None or learn.learned_release(spot) is not None else "computed",
               passes=int(spot.get("n", 0)) if spot else 0)
    if sharp is not None:
      ctx.update(sharp=round(sharp))
    lead = False
    if dist > reach:
      desire = self._lead_in(step, dist, ctx) if "route_desire" not in ctx else None
      if desire is None:
        return None, "far", ctx
      lead, turn, sharp = True, False, None
    else:
      self._window = ((self.rid, j), along, dist, {"rid": self.rid, "step": j, "slug": step.get("a"), "desire": desire})
    if sharp is not None and sharp < BEND_DEG:
      return None, "bend", ctx
    return self._rules(cs, (self.rid, j), desire, turn, lead, v_ego, lane_changing, ctx)

  def _rules(self, cs, key, desire, turn, lead, v_ego, lane_changing, ctx):
    """Speed cap, lane change, cancel and blinker rules for a lean inside its window."""
    if turn and v_ego >= TURN_MAX_MS:
      return None, "too_fast", ctx
    if lane_changing:
      return None, "lane_change", ctx
    if self._cancelled == key:
      return None, "cancelled", ctx
    left = desire.endswith("Left")
    same = cs.leftBlinker if left else cs.rightBlinker
    opposite = cs.rightBlinker if left else cs.leftBlinker
    against = cs.steeringPressed and ((cs.steeringTorque < 0) if left else (cs.steeringTorque > 0))
    if opposite or against:
      self._cancelled = key
      why = "opposite_blinker" if opposite else "torque_against"
      if lead:
        self._lead_override = (key, why)
      return None, why, ctx
    if same:
      return None, "blinker", ctx
    return desire, None, ctx

  def _habit_lean(self, cs, gps, v_ego, lane_changing, now, wall, curvature, status):
    """No active route: the turn his habits give the intersection ahead, inside the routed turn window.
    why stays the route's status while there is no intersection ahead to speak of."""
    if self._pass is not None and self._pass.rid != HABIT_RID:
      self._pass = None
    if self.habits_off:
      self._habit = None
      return None, status, {}
    self.habits.refresh(now)
    if not self.habits.usable(wall) or not gps or None in tuple(gps)[:3]:
      self._habit = None
      return None, status, {}
    lat, lon, heading = (float(x) for x in tuple(gps)[:3])
    if v_ego >= STOPPED_MS:
      self.habits.observe(lat, lon, heading)
    t = self._habit_target(lat, lon, heading, v_ego, wall)
    self._observe(cs, gps, v_ego, None, wall, curvature, habit=t)
    if t is None:
      return None, status, {}
    dist = habits.offset(t["lat"], t["lon"], t["hdg"], lat, lon)[0]
    ctx = {"source": "habit", "key": t["key"], "dist": round(dist, 1)}
    if t["pred"] is None:
      return None, "habit_unsure", ctx
    side, p, hctx = t["pred"]
    desire = "turnLeft" if side == "left" else "turnRight"
    spot = self._spot(t["key"], HABIT_RID)
    learned = learn.learned_side(spot, side)
    ctx.update(p=p, ctx=hctx, desire=learn.with_side(desire, learned))
    if learned != side:
      ctx.update(habit_desire=desire)
    reach = learn.learned_onset(spot)
    ctx.update(direction="learned" if learned != side else "computed",
               timing="learned" if reach is not None or learn.learned_release(spot) is not None else "computed",
               passes=int(spot.get("n", 0)) if spot else 0)
    reach = reach if reach is not None else max(TURN_FROM_M, turn_lead_s(None) * v_ego)
    if dist > reach:
      return None, "far", ctx
    return self._rules(cs, (HABIT_RID, t["key"]), ctx["desire"], True, False, v_ego, lane_changing, ctx)

  def _habit_target(self, lat, lon, heading, v_ego, wall):
    """The intersection ahead, held until its release distance past it (or the car leaves its road);
    a fresh one is picked only while moving, with its prediction for the context at that moment."""
    t = self._habit
    if t is not None:
      along, side = habits.offset(t["lat"], t["lon"], t["hdg"], lat, lon)
      release = learn.learned_release(self._spot(t["key"], HABIT_RID))
      past = release if release is not None else TURN_PAST_M
      if along <= -past or (along > 0. and side > 2 * habits.LATERAL_M) or along > learn.ABANDON_M:
        t = None
    if t is None and v_ego >= STOPPED_MS:
      hit = self.habits.ahead(lat, lon, heading, learn.OBSERVE_M)
      if hit is not None:
        e = self.habits.keys[hit[0]]
        t = {"key": hit[0], "lat": e["lat"], "lon": e["lon"], "hdg": e["hdg"], "pred": self.habits.predict(hit[0], wall)}
        if self._cancelled is not None and self._cancelled[0] == HABIT_RID:
          self._cancelled = None
    self._habit = t
    return t

  def _lead_in(self, step, dist, ctx):
    """keepLeft / keepRight toward the lanes the step's text wants, inside LEAD_IN_M, while the car is
    surely in none of them; else None."""
    if dist > LEAD_IN_M or self.lanes is None:
      return None
    side, k = lane_wish(step.get("lane"))
    if side is None:
      return None
    n, conf = self.lanes(side)
    ctx.update(lane_side=side, lane_want=k, lane_n=n, lane_conf=round(conf or 0., 2))
    if n is None or conf is None or conf < LANE_CONF_MIN:
      ctx.update(lead_in="unsure")
      return None
    if n < k:
      ctx.update(lead_in="in_lane")
      return None
    desire = "keepLeft" if side == "left" else "keepRight"
    ctx.update(lead_in="lean", desire=desire)
    return desire

  def _observe(self, cs, gps, v_ego, along, wall, curvature, habit=None):
    """Feed the open pass, close it into the log, the bus and the book, and open the next. Never raises.
    habit: the intersection ahead while no route is active (passes open only for a confident one)."""
    try:
      if not gps or None in tuple(gps)[:3]:
        return
      lat, lon, heading = (float(x) for x in tuple(gps)[:3])
      engaged = bool(getattr(getattr(cs, "cruiseState", None), "enabled", False))
      if curvature is None:
        yaw = getattr(cs, "yawRate", None)
        curvature = float(yaw) / v_ego if yaw is not None and v_ego > STOPPED_MS else 0.
      pressed, torque = bool(cs.steeringPressed), float(cs.steeringTorque)
      turn_in = "left" if (pressed and torque > 0) or curvature > learn.TURN_IN_CURV else \
        "right" if (pressed and torque < 0) or curvature < -learn.TURN_IN_CURV else None
      p = self._pass
      if p is not None:
        if p.rid == HABIT_RID:
          d_point = habits.dist_m(lat, lon, p.plat, p.plon)
          ahead = habits.offset(p.plat, p.plon, p.hdg, lat, lon)[0]
        else:
          cx, cy = self._proj(p.plat, p.plon)
          px, py = self._proj(lat, lon)
          d_point = math.hypot(px - cx, py - cy)
          ahead = None
          if along is not None and 0 <= p.j < len(self.steps) and p.rid == self.rid:
            ahead = self.cum[self.steps[p.j]["i"]] - along
        left = learn.side_of(p.intent) == "left"
        opposite = cs.rightBlinker if left else cs.leftBlinker
        against = pressed and ((torque < 0) if left else (torque > 0))
        if self._lead_override is not None and self._lead_override[0] == p.id:
          p.overrides.add(self._lead_override[1])
        done = p.feed(d_point, ahead, heading, turn_in, against, opposite,
                      self._last is not None, engaged, v=v_ego)
        if done == "closed":
          self._close(p, wall)
        if done is not None:
          self._pass = p = None
      if p is not None:
        return
      if habit is not None:
        dist = habits.offset(habit["lat"], habit["lon"], habit["hdg"], lat, lon)[0]
        if habit["pred"] is None or not 0. < dist <= learn.OBSERVE_M:
          return
        desire = "turnLeft" if habit["pred"][0] == "left" else "turnRight"
        p = learn.Pass(HABIT_RID, habit["key"], "turn-" + habit["pred"][0], desire, habit["lat"], habit["lon"],
                       heading, engaged)
        p.hdg = habit["hdg"]
        p.intent = learn.with_side(desire, learn.learned_side(self.book.get(p.key(), wall), learn.side_of(desire)))
        self._pass = p
        return
      if along is None:
        return
      nxt = self.next_step(along)
      if nxt is None:
        return
      j, step, desire, dist = nxt
      if desire is None or not 0. < dist <= learn.OBSERVE_M or (p is not None and p.id == (self.rid, j)):
        return
      plat, plon = (step["lat"], step["lon"]) if "lat" in step and "lon" in step else self.pts[step["i"]]
      p = learn.Pass(self.rid, j, step.get("a"), desire, plat, plon, heading, engaged)
      p.intent = learn.with_side(desire, learn.learned_side(self.book.get(p.key(), wall), learn.side_of(desire)))
      self._pass = p
    except Exception:
      self._pass = None

  def _close(self, p, wall):
    rec = p.record(wall)
    learn.append_pass(rec, self.passes_path)
    learn._publish(rec)
    self.book.learn(p.key(), rec, learn.side_of(desire_for_slug(p.slug) or p.intent), wall)

  def _curve(self, plan_xy, ctx):
    """Shadow: the route's curvature through the maneuver against the plan's. Adds both to ctx; when a
    maneuver's window ends, its largest gap goes to the decision log and the bus. Never raises."""
    try:
      w, rec = self._window, None
      if w is None:
        rec = self.curve.close()
      elif plan_xy is not None:
        key, along, dist, info = w
        route = curve.profile(self.xy, self.cum, along)
        plan = curve.plan_profile(*plan_xy)
        ctx.update(curve_route=curve.fmt(route), curve_plan=curve.fmt(plan))
        rec = self.curve.frame(key, info, route, plan, dist)
      if rec is None:
        return
      curve._publish(rec)
      if _log_decision is not None:
        _log_decision(curve.BUS_TOPIC, "shadow", 0.0, rec)
    except Exception:
      pass

  def _spot_key(self, j):
    """Learned-state key of step j: its open pass's, else the step point and the route's bearing into it."""
    p = self._pass
    if p is not None and p.id == (self.rid, j):
      return p.key()
    s = self.steps[j]
    plat, plon = (s["lat"], s["lon"]) if "lat" in s and "lon" in s else self.pts[s["i"]]
    return learn.spot_key(plat, plon, self.brg[max(s["i"] - 1, 0)])

  def _publish_match(self, along, now, wall):
    """The match for other processes: written when it changes (or every MATCH_BEAT_S), at most MATCH_HZ.
    No match is written once, as an empty one. Never raises."""
    key = (self.rid, self._k, round(along, 1)) if along is not None else None
    if key is None and self._match_key is None:
      return
    if now - self._match_t < (1.0 / MATCH_HZ if key != self._match_key else MATCH_BEAT_S):
      return
    self._match_t, self._match_key = now, key
    try:
      d = {"rid": self.rid, "ts": round(wall, 2), "idx": None, "along_m": None, "steps_ahead": [], "p_ahead": []}
      if key is not None:
        d.update(idx=self._k, along_m=round(along, 1),
                 steps_ahead=[{"i": j, "slug": s.get("a"), "dist_m": round(self.cum[s["i"]] - along, 1),
                               "corner_v": learn.learned_corner_v(self.book.get(self._spot_key(j), wall))}
                              for j, s in enumerate(self.steps) if 0. <= self.cum[s["i"]] - along <= AHEAD_M],
                 p_ahead=self._points_ahead(along))
      os.makedirs(os.path.dirname(self.match_path), exist_ok=True)
      tmp = self.match_path + ".tmp"
      with open(tmp, "w") as f:
        json.dump(d, f, separators=(",", ":"))
      os.replace(tmp, self.match_path)
    except Exception:
      pass

  def _latlon_at(self, m):
    m = min(max(m, 0.), self.cum[-1])
    k = min(max(bisect.bisect_right(self.cum, m) - 1, 0), len(self.cum) - 2)
    seg = self.cum[k + 1] - self.cum[k]
    t = (m - self.cum[k]) / seg if seg > 0. else 0.
    (alat, alon), (blat, blon) = self.pts[k], self.pts[k + 1]
    return [round(alat + t * (blat - alat), 7), round(alon + t * (blon - alon), 7)]

  def _points_ahead(self, along):
    """[lat, lon] from the car's matched point to AHEAD_M on: the route's own points between, both ends cut."""
    end = min(along + AHEAD_M, self.cum[-1])
    out = [self._latlon_at(along)]
    for i in range(bisect.bisect_right(self.cum, along), len(self.cum)):
      if self.cum[i] >= end:
        break
      out.append([round(self.pts[i][0], 7), round(self.pts[i][1], 7)])
    out.append(self._latlon_at(end))
    return out

  def _live(self, out, ctx, now, wall):
    """The arrow's state for the comma screen: the desire and the feet to its point, or none."""
    if out is None and self._live_out is None:
      return
    if out is not None and out == self._live_out and now - self._live_t < 1.0 / LIVE_HZ:
      return
    self._live_t, self._live_out = now, out
    try:
      os.makedirs(os.path.dirname(self.live_path), exist_ok=True)
      tmp = self.live_path + ".tmp"
      with open(tmp, "w") as f:
        json.dump({"desire": out, "ft": round(max(float(ctx.get("dist", 0.)), 0.) * FT_PER_M) if out else None,
                   "t": round(wall, 2)}, f, separators=(",", ":"))
      os.replace(tmp, self.live_path)
    except Exception:
      pass

  def _log(self, out, why, ctx, v_ego, gps):
    if out == self._last:
      return
    self._last = out
    if _log_decision is None:
      return
    try:
      lat, lon = (tuple(gps)[:2] if gps else (None, None))
      learn.background(_log_decision, FEATURE, out or "none", 1.0 if out else 0.0,
                       dict(ctx, v=round(float(v_ego), 1), why=why), out is not None, lat, lon)
    except Exception:
      pass
