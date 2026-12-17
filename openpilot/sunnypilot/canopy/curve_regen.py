"""Canopy curve regen: slow for a curve ahead on the Leaf, where ProPILOT owns speed. SHADOW ONLY for now.

Each model frame (plannerd, next to the speed limit ramp): the tightest curvature ahead is the larger of the
model plan's over the next 6 s (merge_up.plan_curve_point) and the route's (route_turn_curve's profile of
the points ahead in route_turn's match file, written from modeld), when that is fresh. The comfortable speed there is
sqrt(A_LAT / k). An intersection turn on the route (turn, sharp, slight; not keep, fork or ramp) is no curve:
its corner (TURN_SKIP_M either side of the point) is left out of the route's curvature, and the target there is
a corner speed instead, his learned speed at that spot (route_turn_learn corner_v, 2+ passes, 8-30 mph) else
CORNER_V. Whichever of the curve and the corner needs the harder slowing wins. From the speed and the distance
to that point one lever is chosen:
  set_speed  lowering the set speed now (ProPILOT ~SET_DECEL after CRUISE_LAG_S) gets there in time; the
             would-be set speed walks down like the speed limit ramp, never jumps and never rises.
  regen      only cancelling cruise does: e-Pedal regen (EPEDAL_P50, minus REGEN_MARGIN) gets there. The cue
             is the latest frame a cancel still works, at most once per curve, and never unless cruise is on,
             no lead within LEAD_S, above REGEN_MIN_MPH, no lane change and no brake already ("blocked" else).
  warn       not even regen gets there: the chime that would play.
  none       the curve is slow enough already.

Regen check: after any cancel (ours when live, his own in shadow), at least CHECK_DECEL within CHECK_S or
e-Pedal is taken to be off: no regen for the rest of the drive, and a chime is queued.

Every decision goes to the decision log; each curve, when it closes, goes on the canopy bus as "curve_regen"
with the plan and what the driver did. Flag "curve_regen" (settings_store, default on); the gate starts
closed, and closed means log only: set_speed_out and cancel_out stay empty. Nothing reads those yet.
"""
import bisect
import json
import math
import os
import threading
import time

from openpilot.sunnypilot.canopy import cruise_cancel
from openpilot.sunnypilot.canopy import route_turn_curve as curve
from openpilot.sunnypilot.canopy.merge_up import plan_curve_point
from openpilot.sunnypilot.canopy.route_turn import M_PER_DEG_LAT, MATCH_PATH, desire_for_slug

try:
  from openpilot.sunnypilot.canopy.decision_log import log_decision as _log_decision
except Exception:
  _log_decision = None

FEATURE = "curve_regen"
BUS_TOPIC = "curve_regen"
MS_PER_MPH = 0.44704

A_LAT = 2.0              # m/s^2 comfortable lateral accel at the tightest point
SET_DECEL = 1.0          # m/s^2 ProPILOT slowing for a lower set speed (assumed)
CRUISE_LAG_S = 3.        # s button press to ProPILOT slowing (speed_limit_resolver's; that module needs opendbc)
REGEN_MARGIN = 0.2       # m/s^2 off the measured regen
REGEN_LAG_S = 0.5        # s cancel to regen
CUE_S = 0.3              # s: cancel cue once the latest working cancel point is this close
# e-Pedal regen with cruise cancelled, p50 by 5 mph bin (27 lifts, 7 drives; leaf-can epedal_curve.json)
EPEDAL_P50 = ((10., 1.847), (15., 1.903), (20., 1.821), (25., 1.81), (30., 1.768), (35., 1.873))

LEAD_S = 3.0             # no regen with a lead closer than this many seconds
REGEN_MIN_MPH = 15.
CHECK_DECEL = 0.8        # m/s^2 a cancel has to show within CHECK_S, else e-Pedal is off
CHECK_S = 0.5
CHECK_MIN_MPH = 10.      # below the regen table: a cancel tells nothing
CLOSE_S = 2.0            # a curve closes after this long with no lever wanted
ROUTE_STATIONS = tuple(float(s) for s in range(0, 301, 10))
ROUTE_STAT_S = 0.5       # the match file is looked at no more often than this
ROUTE_STALE_S = 2.0      # a match older than this is ignored
FLAG_REFRESH_S = 1.0
V_CRUISE_UNSET = 250. / 3.6   # m/s; ICBM's unset cluster speed is 255 km/h
CORNER_V = 15. * MS_PER_MPH   # m/s at an intersection turn's point until the spot has learned his
TURN_SKIP_M = curve.HALF_M + 5.  # route stations this close to a turn's point are the corner, not a curve
TURN_FLAG = "turn_slow"       # TurnSlow, live for learned intersection turns
TURN_NEW_M = 30.              # the corner ahead moving away by more than this is the next turn
TURN_GONE_S = 2.0             # a turn with no corner ahead for this long is over
SET_GAP = 5. * MS_PER_MPH     # the set speed never more than this under the car's speed
TURN_MIN_SET_MPH = 20.        # ICBM's lowest set speed (imperial; its helpers.get_minimum_set_speed)
CANCEL_FLAG = "turn_cancel"   # TurnSlow's cruise cancel, under the turn_slow flag
# ProPILOT cancelled with feet off, e-Pedal on (all drives to 0x77: 6 clean cancels, one from 33 mph down to 11;
# turn-fix-data/epedal): no step, regen builds in two stages. About CANCEL_A1 by CANCEL_T1, held to CANCEL_T2,
# then up to CANCEL_A2 by CANCEL_T3. Jerk p95 2.2 m/s^3, max 3.1. With no pedal after, it regens to a full stop.
CANCEL_T0 = 0.3               # s, cancel to the first regen (cruise drops 0.05-0.08 s after the press)
CANCEL_T1, CANCEL_A1 = 1.0, 0.45
CANCEL_T2 = 2.7
CANCEL_T3, CANCEL_A2 = 4.0, 1.7   # m/s^2: 1.67-1.73 measured at 10-20 mph
CANCEL_MAX_MPH = 25.          # only from here down, where that low-speed regen was measured
CANCEL_LATE_M = 3.            # past the cancel point by more than this: too late, no cancel
CANCEL_HOLD_S = 0.5           # CANCEL is pressed at most this long


def target_speed(k: float) -> float:
  """Comfortable speed (m/s) through curvature k (1/m); inf for a straight."""
  return math.sqrt(A_LAT / k) if k > 0. else float("inf")


def regen_decel(v: float) -> float:
  """Measured e-Pedal regen (m/s^2) at v m/s, held flat past the table's ends."""
  mph = v / MS_PER_MPH
  xs = [x for x, _ in EPEDAL_P50]
  if mph <= xs[0]:
    return EPEDAL_P50[0][1]
  if mph >= xs[-1]:
    return EPEDAL_P50[-1][1]
  i = bisect.bisect_right(xs, mph) - 1
  (x0, y0), (x1, y1) = EPEDAL_P50[i], EPEDAL_P50[i + 1]
  return y0 + (y1 - y0) * (mph - x0) / (x1 - x0)


def _decel_over(v, vt, d):
  return (v * v - vt * vt) / (2. * d) if d > 0. else float("inf")


def choose(v: float, vt: float, d: float) -> dict:
  """The lever for slowing from v to vt (m/s) within d m: lever, decel needed, and for regen the cancel point."""
  if vt >= v:
    return {"lever": "none", "need": 0.}
  need = _decel_over(v, vt, d)
  if _decel_over(v, vt, d - v * CRUISE_LAG_S) <= SET_DECEL:
    return {"lever": "set_speed", "need": need}
  a = regen_decel(v) - REGEN_MARGIN
  d_regen = d - v * REGEN_LAG_S
  if _decel_over(v, vt, d_regen) <= a:
    cancel_in = d_regen - (v * v - vt * vt) / (2. * a)   # the latest cancel that still gets there
    return {"lever": "regen", "need": need, "cancel_in_m": cancel_in, "cancel_in_s": cancel_in / max(v, 0.1)}
  return {"lever": "warn", "need": need}


def chime_text(vt: float, src: str = "") -> str:
  return f"{'Turn' if src == 'corner' else 'Curve'} ahead, slow to {round(vt / MS_PER_MPH)} mph"


def is_turn(slug) -> bool:
  """An intersection turn (turn, sharp, slight); keeps, forks and ramps stay curves."""
  return (desire_for_slug(slug) or "").startswith("turn")


class SetSpeedRamp:
  """The set speed ICBM would chase for a curve: from the current set speed down the slowing curve that reaches
  the target at the point, falling at most SET_DECEL, never rising and never above the current set speed."""

  def __init__(self):
    self.v = None

  def reset(self):
    self.v = None

  def step(self, v_cruise, vt, d, v_ego, dt):
    if self.v is None or self.v > v_cruise:
      self.v = v_cruise
    envelope = math.sqrt(vt * vt + 2. * SET_DECEL * max(0., d - v_ego * CRUISE_LAG_S))
    desired = min(max(vt, envelope), self.v)
    self.v = max(desired, self.v - SET_DECEL * min(max(dt, 0.), 0.2))
    return self.v


class RegenCheck:
  """After a cancel, at least CHECK_DECEL within CHECK_S, else e-Pedal is off for the rest of the drive."""

  def __init__(self):
    self.epedal_off = False
    self.chime = False     # queued "e-Pedal off" chime; whoever plays it clears it
    self._t0 = None
    self._origin = None
    self._v0 = 0.
    self._peak = 0.

  def on_cancel(self, now, v_ego, origin, brake=False, gas=False):
    """Start a check; None when this cancel can't tell (brake, gas, too slow), else nothing yet."""
    if brake or gas or v_ego < CHECK_MIN_MPH * MS_PER_MPH:
      return {"origin": origin, "result": "skipped", "why": "brake" if brake else "gas" if gas else "slow"}
    self._t0, self._origin, self._v0, self._peak = now, origin, v_ego, 0.
    return None

  def update(self, now, a_ego, gas=False, brake=False):
    """The result once the open check settles, else None."""
    if self._t0 is None:
      return None
    self._peak = max(self._peak, -a_ego)
    res = None
    if gas or brake:
      res = "skipped"
    elif self._peak >= CHECK_DECEL:
      res = "ok"
    elif now - self._t0 >= CHECK_S:
      res = "weak"
      self.chime = not self.epedal_off  # once per drive
      self.epedal_off = True
    if res is None:
      return None
    rec = {"origin": self._origin, "result": res, "peak": round(self._peak, 2), "after_s": round(now - self._t0, 2),
           "mph": round(self._v0 / MS_PER_MPH, 1)}
    if res == "skipped":
      rec["why"] = "gas" if gas else "brake"
    self._t0 = None
    return rec


class RouteCurve:
  """The route's tightest curvature ahead of the car and how far, and its next intersection turn, from
  route_turn's published match. A turn's corner is left out of the curvature: it gets a corner speed."""

  def __init__(self, path=None):
    self.path = path or MATCH_PATH
    self._next_stat = -1e9
    self.mtime = None
    self.ts = None
    self.xy, self.cum = [], []
    self.turns = []          # (metres along p_ahead, learned corner m/s or None) per intersection turn

  def _read(self, now):
    if now < self._next_stat:
      return
    self._next_stat = now + ROUTE_STAT_S
    try:
      mtime = os.stat(self.path).st_mtime
    except OSError:
      self.mtime, self.ts, self.xy, self.cum, self.turns = None, None, [], [], []
      return
    if mtime == self.mtime:
      return
    self.mtime = mtime
    try:
      with open(self.path) as f:
        d = json.load(f)
      pts = [(float(a), float(b)) for a, b in d.get("p_ahead") or []]
      m_lon = M_PER_DEG_LAT * math.cos(math.radians(pts[0][0])) if pts else 0.
      self.xy = [((b - pts[0][1]) * m_lon, (a - pts[0][0]) * M_PER_DEG_LAT) for a, b in pts]
      self.cum = curve.arc_lengths(self.xy) if self.xy else []
      self.turns = [(float(st["dist_m"]), float(st["corner_v"]) if st.get("corner_v") is not None else None)
                    for st in d.get("steps_ahead") or [] if is_turn(st.get("slug"))]
      self.ts = float(d["ts"])
    except Exception:
      self.ts, self.xy, self.cum, self.turns = None, [], [], []

  def _s0(self, v_ego, now, wall):
    """Metres the car has gone on at v_ego since the match was written, or None when there is no fresh one."""
    self._read(now)
    if self.ts is None or len(self.xy) < 2 or not 0. <= wall - self.ts <= ROUTE_STALE_S:
      return None
    return max(v_ego, 0.) * (wall - self.ts)

  def ahead(self, v_ego, now, wall):
    """(|curvature| 1/m, metres ahead) at the tightest station off any turn's corner, or None."""
    s0 = self._s0(v_ego, now, wall)
    if s0 is None:
      return None
    best = None
    for st, k in zip(ROUTE_STATIONS, curve.profile(self.xy, self.cum, s0, ROUTE_STATIONS)):
      if k is None or any(abs(s0 + st - ts) <= TURN_SKIP_M for ts, _ in self.turns):
        continue
      if best is None or abs(k) > best[0]:
        best = (abs(k), st)
    return best

  def corner(self, v_ego, now, wall):
    """(corner speed m/s, metres ahead) of the next intersection turn, or None. The speed is his learned one
    at that spot, else CORNER_V."""
    nxt = self.next_turn(v_ego, now, wall)
    return None if nxt is None else (nxt[0] if nxt[0] is not None else CORNER_V, nxt[1])

  def next_turn(self, v_ego, now, wall):
    """(his learned corner speed m/s or None, metres ahead) of the next intersection turn, or None."""
    s0 = self._s0(v_ego, now, wall)
    if s0 is None:
      return None
    for ts, cv in sorted(self.turns):
      if ts - s0 > 0.:
        return (cv, ts - s0)
    return None


def cancel_decel(t: float) -> float:
  """The measured regen (m/s^2) t s after a ProPILOT cancel with feet off."""
  if t < CANCEL_T0:
    return 0.
  if t < CANCEL_T1:
    return CANCEL_A1 * (t - CANCEL_T0) / (CANCEL_T1 - CANCEL_T0)
  if t < CANCEL_T2:
    return CANCEL_A1
  if t < CANCEL_T3:
    return CANCEL_A1 + (CANCEL_A2 - CANCEL_A1) * (t - CANCEL_T2) / (CANCEL_T3 - CANCEL_T2)
  return CANCEL_A2


def cancel_distance(v: float, vt: float, dt: float = 0.02) -> float:
  """Metres a cancel at v (m/s) takes to slow to vt on the measured regen."""
  t = d = 0.
  while v > vt:
    if t > 60.:
      return float("inf")
    v -= cancel_decel(t) * dt
    d += max(v, 0.) * dt
    t += dt
  return d


class TurnSlow:
  """Live, turns only (Mark, Dec 17): slow for the route's next intersection turn where he has taught it a corner
  speed (route_turn_learn corner_v, 2+ passes), through ProPILOT's own set speed; curves stay shadow.

  The set speed comes down to the car's own speed, then walks down like SetSpeedRamp toward the corner speed:
  never rising, falling at most SET_DECEL a second and never more than SET_GAP below the car's speed, so ProPILOT
  only ever has a small gap to close and slows at its own gentle rate. ICBM sets nothing under its minimum (TURN_MIN_SET_MPH), so that is the
  floor. Measured: after an ICBM set-speed drop ProPILOT starts slowing in 0.14 s and averages 0.75 m/s^2. Once
  the corner is behind, the target goes and ICBM brings the set speed back to the cruise speed.

  Cancel (Mark, Dec 17 06:49, flag turn_cancel): for a corner slower than the set speed can go, at CANCEL_MAX_MPH
  or less, press ProPILOT's CANCEL once, at the frame the measured regen (cancel_distance) just reaches the corner
  speed at the corner: never earlier, and not at all once more than CANCEL_LATE_M past that point. MADS keeps
  steering. Not with a lead inside the distance that regen needs to stop from here. A car behind is not observable
  on this Leaf (the blind spot bits cover the side zones only). With no pedal after the corner e-Pedal regens on to
  a stop; Canopy presses nothing to resume: ICBM sends no button while cruise is off, and ProPILOT refused SET/RES
  under 17 mph with no lead (0 of 16), so his pedal and his own SET/RES take it from there.

  Driver gas or brake at any point ends the plan for that turn, cancel included. Only with cruise on: with it off
  there is nothing to act through (routes 64-77: on at 1 of 237 slow turn approaches). set_speed_out is the
  target for the planner, None when there is none; cancel_out asks controlsd for CANCEL (canopy/cruise_cancel)."""

  def __init__(self):
    self.ramp = SetSpeedRamp()
    self.v = None              # the set speed asked for last in this turn
    self.turn = None           # the turn under way: {"id", "d", "vt", "driver", "t_gone"}
    self._n = 0
    self.set_speed_out = None
    self.cancel_out = False    # press ProPILOT's CANCEL this frame
    self.last = None           # this frame's record, when acting or blocked

  def _track(self, now, nxt):
    """Keep self.turn on the turn ahead; a new one when the corner ahead jumps away (the next turn)."""
    if nxt is None or nxt[0] is None:
      if self.turn is not None:
        self.turn["t_gone"] = now if self.turn["t_gone"] is None else self.turn["t_gone"]
        if now - self.turn["t_gone"] >= TURN_GONE_S:
          self.turn, self.v = None, None
      return None
    vt, d = nxt
    if self.turn is None or d > self.turn["d"] + TURN_NEW_M:
      self._n += 1
      self.turn = {"id": self._n, "d": d, "vt": vt, "driver": None, "t_gone": None, "cancel_t": None,
                   "cancel_done": None}
      self.ramp.reset()
      self.v = None
    self.turn.update(d=d, vt=vt, t_gone=None)
    return self.turn

  def update(self, now, dt, v_ego, v_cruise, cruise_on, brake, gas, nxt, min_set, lead_d=None, cancel_on=False):
    """nxt: (learned corner speed m/s or None, metres ahead) of the route's next intersection turn, or None.
    min_set: ICBM's lowest set speed, m/s. lead_d: the lead's distance (m) or None. cancel_on: the cancel may act.
    Returns this frame's record, or None when there is no turn to act on."""
    self.set_speed_out, self.cancel_out, self.last = None, False, None
    turn = self._track(now, nxt)
    if turn is None:
      return None
    if (brake or gas) and turn["driver"] is None:
      turn["driver"] = "brake" if brake else "gas"
    if turn["cancel_t"] is not None:     # pressing CANCEL: until cruise drops, CANCEL_HOLD_S at most
      self.cancel_out = cruise_on and now - turn["cancel_t"] < CANCEL_HOLD_S and turn["driver"] is None
      return None
    rec = {"turn": turn["id"], "dist": round(turn["d"], 1), "v_target": round(turn["vt"], 2),
           "mph": round(v_ego / MS_PER_MPH, 1)}
    if turn["vt"] >= v_ego:
      return None
    if turn["driver"] is not None:
      rec["blocked"] = "driver_" + turn["driver"]
    elif not cruise_on:
      rec["blocked"] = "cruise_off"
    if "blocked" in rec:
      self.ramp.reset()
      self.v = None
      self.last = rec
      return rec

    if not 0. < v_cruise < V_CRUISE_UNSET:
      rec["set_blocked"] = "no_set_speed"
    elif v_cruise <= min_set:
      rec["set_blocked"] = "at_min_set"
    else:
      # the ramp starts at the car's own speed (no slowing in that), walks down at most SET_DECEL a second; the
      # floor follows the car down; never rises in a turn
      if self.ramp.v is None:
        self.ramp.v = min(v_cruise, max(v_ego, min_set))
      sv = max(self.ramp.step(v_cruise, turn["vt"], turn["d"], v_ego, dt), min_set, v_ego - SET_GAP)
      sv = min(sv, v_cruise, self.v if self.v is not None else sv)
      self.v = sv
      rec["set_mph"] = round(sv / MS_PER_MPH, 1)
      self.set_speed_out = sv

    why = self._cancel_blocked(v_ego, turn, min_set, lead_d, cancel_on)
    if why is None:
      need = cancel_distance(v_ego, turn["vt"])
      rec["cancel_m"] = round(need, 1)
      if turn["d"] > need:
        why = "not_yet"
      elif turn["d"] < need - CANCEL_LATE_M:
        why = "late"
        turn["cancel_done"] = "late"
      else:
        turn["cancel_t"], turn["cancel_done"] = now, "sent"
        self.cancel_out = True
        rec["cancel"] = True
    if why is not None and why != "off":
      rec["cancel_blocked"] = why
    if "set_blocked" in rec and not self.cancel_out and why in ("off", "above_min_set"):
      rec["blocked"] = rec["set_blocked"]
    self.last = rec
    return rec

  @staticmethod
  def _cancel_blocked(v_ego, turn, min_set, lead_d, cancel_on):
    if not cancel_on:
      return "off"
    if turn["vt"] >= min_set:
      return "above_min_set"     # the set speed alone gets there
    if turn["cancel_done"] is not None:
      return turn["cancel_done"]
    if v_ego > CANCEL_MAX_MPH * MS_PER_MPH:
      return "fast"
    # after a cancel only e-Pedal slows the car, and ProPILOT no longer follows the lead: if it stopped, regen
    # alone must stop us short of it
    if lead_d is not None and not lead_d > cancel_distance(v_ego, 0.):
      return "lead"
    return None


def _flag_on(base_dir, key=FEATURE):
  try:
    from openpilot.sunnypilot.canopy.settings_store import flag
    return flag(key).get(base_dir)
  except Exception:
    return key == FEATURE   # an unreadable switch: curves keep logging, turns do nothing


class CurveRegen:
  def __init__(self, gates=None, base_dir=None, route=None, match_path=None, cancel_path=None):
    self.base_dir = base_dir
    self.route = route if route is not None else RouteCurve(match_path)
    self.gates = gates
    if gates is None:
      try:
        from openpilot.sunnypilot.canopy.gates import Gates
        g = Gates()
        threading.Thread(target=g.snapshot, daemon=True).start()
        self.gates = g
      except Exception:
        self.gates = None
    self.ramp = SetSpeedRamp()
    self.check = RegenCheck()
    self.turn_slow = TurnSlow()
    self.on = True
    self.turn_on = False
    self.cancel_on = False
    self.cancel_path = cancel_path or cruise_cancel.PATH
    self._turn_t = None
    self._next_flag = -1e9
    self._last_t = None
    self._cruise_was = False
    self._cue_t = -1e9
    self.curve = None          # the open curve's record
    self._curve_n = 0
    self._quiet_since = None
    self.last = None           # this frame's decision
    self.last_check = None     # a regen check that settled this frame
    self.closed = None         # a curve that closed this frame
    self.set_speed_out = None  # m/s for ICBM; only ever set when live
    self.cancel_out = False    # press CANCEL now; only ever set when live
    self.warn_chime = False    # queued "can't make it" chime, once per curve; whoever plays it clears it

  def _live(self, mph):
    if self.gates is None:
      return False
    try:
      cond = self.gates.conditions(None, None, None, mph, None)
      if isinstance(cond, dict):
        cond["speed_band"] = cond.get("speed")
      return bool(self.gates.is_live(FEATURE, cond, 1.0))
    except Exception:
      return False

  def update_sm(self, sm, v_cruise, now=None, wall=None):
    """Plannerd hook: pull this frame's inputs off the SubMaster. v_cruise is the cluster set speed (m/s)."""
    self.turn_slow.set_speed_out, self.turn_slow.cancel_out = None, False   # nothing carries over from a frame that raised
    cs, model, lead = sm['carState'], sm['modelV2'], sm['radarState'].leadOne
    now = time.monotonic() if now is None else now
    plan = plan_curve_point(model)
    wall = time.time() if wall is None else wall
    route = self.route.ahead(cs.vEgo, now, wall) if self.on else None
    corner = self.route.corner(cs.vEgo, now, wall) if self.on else None
    rec = self.update(now, v_ego=cs.vEgo, a_ego=cs.aEgo, v_cruise=v_cruise, cruise_on=cs.cruiseState.enabled,
                      brake=cs.brakePressed, gas=cs.gasPressed,
                      lane_changing=str(model.meta.laneChangeState) != "off",
                      lead_d=lead.dRel if lead.present else None, plan=plan, route=route, corner=corner)
    nxt = self.route.next_turn(cs.vEgo, now, wall) if self.turn_on else None
    self.update_turn(now, v_ego=cs.vEgo, v_cruise=v_cruise, cruise_on=cs.cruiseState.enabled,
                     brake=cs.brakePressed, gas=cs.gasPressed, nxt=nxt, lead_d=lead.dRel if lead.present else None)
    return rec

  def update_turn(self, now, v_ego, v_cruise, cruise_on, brake, gas, nxt, lead_d=None):
    """TurnSlow for this frame (flag turn_slow, its cancel also turn_cancel); its set speed is
    turn_slow.set_speed_out, and a cancel is requested through canopy/cruise_cancel. Never raises."""
    try:
      dt = 0. if self._turn_t is None else now - self._turn_t
      self._turn_t = now
      if not (self.on and self.turn_on):
        self.turn_slow = TurnSlow()
        return None
      rec = self.turn_slow.update(now, dt, v_ego, v_cruise, cruise_on, brake, gas, nxt,
                                  TURN_MIN_SET_MPH * MS_PER_MPH, lead_d=lead_d, cancel_on=self.cancel_on)
      if self.turn_slow.cancel_out:
        cruise_cancel.request(self.turn_slow.turn["id"], self.cancel_path)
      if rec is not None and _log_decision is not None:
        action = "cancel" if rec.get("cancel") else "blocked" if "blocked" in rec else \
                 "set_speed" if "set_mph" in rec else "wait"
        try:
          _log_decision(TURN_FLAG, action, 1.0, ctx=dict(rec), live=True)
        except Exception:
          pass
      return rec
    except Exception:
      self.turn_slow.set_speed_out, self.turn_slow.cancel_out = None, False
      return None

  def update(self, now, v_ego, a_ego, v_cruise, cruise_on, brake, gas, lane_changing, lead_d, plan, route,
             corner=None):
    """plan, route: (curvature 1/m, metres ahead) or None; corner: (corner speed m/s, metres ahead) of the next
    intersection turn or None. Returns this frame's decision, None when off."""
    self.set_speed_out, self.cancel_out = None, False
    self.last = self.last_check = self.closed = None
    if now >= self._next_flag:
      self._next_flag = now + FLAG_REFRESH_S
      self.on = _flag_on(self.base_dir)
      self.turn_on = _flag_on(self.base_dir, TURN_FLAG)
      self.cancel_on = _flag_on(self.base_dir, CANCEL_FLAG)
    dt = 0. if self._last_t is None else now - self._last_t
    self._last_t = now
    if not self.on:
      self._cruise_was = False
      self.warn_chime = self.check.chime = False
      self.closed = self._close()
      return None

    self._regen_check(now, v_ego, a_ego, cruise_on, brake, gas)

    src, k, d = None, 0., 0.
    if plan is not None and math.isfinite(plan[0]) and plan[0] > k:
      src, k, d = "plan", plan[0], plan[1]
    if route is not None and route[0] > k:
      src, k, d = "route", route[0], route[1]
    vt = target_speed(k)
    plan_ = choose(v_ego, vt, d) if src is not None else {"lever": "none", "need": 0.}
    if corner is not None:
      c_plan = choose(v_ego, corner[0], corner[1])
      if c_plan["need"] > plan_["need"]:
        src, k, vt, d, plan_ = "corner", 0., corner[0], corner[1], c_plan
    lever = plan_["lever"]

    if lever == "none":
      if self.curve is not None:
        self._quiet_since = now if self._quiet_since is None else self._quiet_since
        if now - self._quiet_since >= CLOSE_S:
          self.closed = self._close()
        else:
          self._driver(now, v_ego, a_ego, brake, d)
      return None
    self._quiet_since = None
    if self.curve is None:
      self._open(now, v_ego, src, k, d)
    self._driver(now, v_ego, a_ego, brake, d)

    mph = v_ego / MS_PER_MPH
    rec = {"src": src, "k": round(k, 5), "v_target": round(vt, 2), "dist": round(d, 1), "lever": lever,
           "need": round(plan_["need"], 2), "mph": round(mph, 1), "curve": self.curve["id"], "live": self.curve["live"]}
    if lever == "set_speed" and 0. < v_cruise < V_CRUISE_UNSET:
      sv = self.ramp.step(v_cruise, vt, d, v_ego, dt)
      rec["set_mph"] = round(sv / MS_PER_MPH, 1)
      self.curve["set_mph_min"] = min(self.curve.get("set_mph_min", 999.), rec["set_mph"])
      if self.curve["live"]:
        self.set_speed_out = sv
    elif lever == "regen":
      rec["cancel_in_m"] = round(plan_["cancel_in_m"], 1)
      blocked = self._blocked(v_ego, cruise_on, brake, lane_changing, lead_d)
      if blocked:
        rec["blocked"] = blocked
        self.curve["blocked"].add(blocked)
      elif plan_["cancel_in_s"] <= CUE_S:
        rec["cue"] = True
        self.curve["cued"] = True
        self.curve["cue"] = {"dist": round(d, 1), "mph": round(mph, 1), "t": round(now - self.curve["t0"], 2)}
        self._cue_t = now
        if self.curve["live"]:
          self.cancel_out = True
    elif lever == "warn":
      rec["chime"] = chime_text(vt, src)
      # a warning, not a control action: chimes whether or not the gate is live
      if not self.curve["warned"]:
        self.curve["warned"] = True
        self.warn_chime = True
    self._note(rec)
    self.last = rec
    return rec

  def _blocked(self, v_ego, cruise_on, brake, lane_changing, lead_d):
    if self.check.epedal_off:
      return "epedal_off"
    if not cruise_on:
      return "cruise_off"
    if lead_d is not None and lead_d < LEAD_S * v_ego:
      return "lead"
    if v_ego <= REGEN_MIN_MPH * MS_PER_MPH:
      return "slow"
    if lane_changing:
      return "lane_change"
    if brake:
      return "braking"
    if self.curve["cued"]:
      return "cued"
    return None

  def _regen_check(self, now, v_ego, a_ego, cruise_on, brake, gas):
    res = None
    if self._cruise_was and not cruise_on:
      origin = "ours" if now - self._cue_t <= 1. and self.curve is not None and self.curve["live"] else "driver"
      res = self.check.on_cancel(now, v_ego, origin, brake, gas)
      if self.curve is not None and self.curve["driver"].get("cancel") is None:
        self.curve["driver"]["cancel"] = {"t": round(now - self.curve["t0"], 2), "mph": round(v_ego / MS_PER_MPH, 1)}
    self._cruise_was = cruise_on
    res = res or self.check.update(now, a_ego, gas, brake)
    if res is not None:
      self.last_check = res
      if self.curve is not None:
        self.curve["checks"].append(res)
      self._log("check_" + res["result"], res)

  def _open(self, now, v_ego, src, k, d):
    self._curve_n += 1
    mph = v_ego / MS_PER_MPH
    self.curve = {"id": self._curve_n, "t0": now, "src": src, "k_max": k, "dist0": round(d, 1),
                  "mph0": round(mph, 1), "levers": [], "blocked": set(), "cued": False, "cue": None, "warned": False,
                  "checks": [], "live": self._live(mph),
                  "driver": {"brake": None, "cancel": None, "peak_decel": 0., "mph_min": round(mph, 1)}}
    self.ramp.reset()

  def _driver(self, now, v_ego, a_ego, brake, d):
    drv = self.curve["driver"]
    drv["peak_decel"] = max(drv["peak_decel"], round(-a_ego, 2))
    drv["mph_min"] = min(drv["mph_min"], round(v_ego / MS_PER_MPH, 1))
    if brake and drv["brake"] is None:
      drv["brake"] = {"t": round(now - self.curve["t0"], 2), "dist": round(d, 1), "mph": round(v_ego / MS_PER_MPH, 1)}

  def _note(self, rec):
    c = self.curve
    c["k_max"] = max(c["k_max"], rec["k"])
    if not c["levers"] or c["levers"][-1] != rec["lever"]:
      c["levers"].append(rec["lever"])
    self._log(rec["lever"], rec)

  def _close(self):
    c, self.curve, self._quiet_since = self.curve, None, None
    self.ramp.reset()
    if c is None:
      return None
    rec = dict(c, k_max=round(c["k_max"], 5), blocked=sorted(c["blocked"]), epedal_off=self.check.epedal_off)
    rec.pop("t0")
    _publish(rec)
    return rec

  def _log(self, action, rec):
    if _log_decision is None:
      return
    try:
      _log_decision(FEATURE, action, 1.0, ctx=dict(rec), live=bool(self.curve and self.curve["live"]))
    except Exception:
      pass


def _publish(rec):
  try:
    from openpilot.sunnypilot.canopy import bus as canopy_bus
    canopy_bus.bus().publish(BUS_TOPIC, rec)
  except Exception:
    pass  # telemetry only
