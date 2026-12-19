"""Canopy closure move (Mark, Dec 19: "when a lane is closed ahead, Canopy should make the move").

Zia matches AZ511 / WZDx lane closures to the active route on Forge (lane_hazards.closure_moves) and nav.py sends
them to the comma as /data/canopy/lookahead/closures.json, tied to nav.json's route (rid) by metres along its line.
Every model frame DesireHelper hands this the car's place on that route, and the nearest closure ahead becomes one of:

  prompt "left" / "right"  one chime and a prompt to tap that blinker. Canopy can't light the Leaf's blinker: the
                           panda's Nissan TX list holds no body frame, and finding and sending one is a CAN transmit
                           test that waits for Mark. So his tap is the signal and the go. At 50 mph and up a tap
                           starts the change by itself (AutoLaneChangeTimer nudgeless), and DesireHelper carries it,
                           blind spot block and cancel included.
  prompt "takeover"        his move: the data is stale or unclear, the move needs more than one lane, a route
                           maneuver on the closed side is near, or no gap came before the cutoff.
  no prompt                not in a closed lane, not engaged, or waiting (blind spot, junction, his hands, speed).

Timing comes from Mark's own lane changes (60 signalled at 50+ mph, Dec 19): blinker-on to the line takes 3.5 s
(p10 2.9, p90 3.8). The prompt window opens PROMPT_S before the closure point, about a mile at 65 mph, where the
first "lane closed" sign stands. It shuts at the cutoff, GIVE_UP_S before the point. That allows ~2 s to react,
3.5 s to the line and ~3 s to settle, plus the taper (MUTCD L = W*S, 780 ft at 65 mph) and slack for where AZ511
puts the point. In between, a busy blind spot (episodes p90 ~11 s) is waited out.

The blind spot read must show BOTH sides clear before a prompt (route_turn.blindspot_busy). The 0x3F0/0x3F3 side
assignment is still disputed (sensor-audit.md section 6), so a swapped read can't send him into an occupied lane.

One move per closure. After it, veto_side keeps Canopy's own leans off the closed side until the car is PASS_M
past the closure point. His hands or his own blinker always win:
  - steering holds the prompt;
  - his blinker the other way ends it for that closure;
  - his blinker toward the move is the move.
"""
import json
import math
import os
import statistics
import time
from collections import deque

try:
  from openpilot.sunnypilot.canopy.decision_log import log_decision as _log_decision
except Exception:
  _log_decision = None
try:
  from openpilot.common.swaglog import cloudlog
except Exception:
  cloudlog = None
from openpilot.sunnypilot.canopy.route_turn import PASS_SLUGS, blindspot_busy, desire_for_slug

FEATURE = "closure_move"
CLOSURES_PATH = "/data/canopy/lookahead/closures.json"
LIVE_PATH = "/dev/shm/canopy/closure_move.json"
OFF_FLAG = "/data/canopy/closure_move_off"
REFRESH_S = 1.0
AGE_MAX_S = 420.     # Zia stops trusting the AZ511 feed at 300 s; + two 30 s push cycles + 60 s for the link
SKEW_S = 120.        # a feed time this far in the future is a clock fault: treated as stale
MPH_MAX = 85.
MS_PER_MPH = 0.44704
FT_PER_M = 3.28084
PROMPT_S, PROMPT_MIN_M, PROMPT_MAX_M = 55., 1200., 2000.
GIVE_UP_S, GIVE_UP_MIN_M = 20., 600.
PASS_M = 800.        # 0.5 mi: AZ511 marks where a closure starts, not where it ends
JUNCTION_M = 150.    # a route maneuver this close ahead: in a junction, wait
TURN_GUARD_M = 800.  # a route maneuver on the closed side before the closure + this: moving away is the wrong lane
STEER_MAX_DEG = 10.
HANDS_HOLD_S = 2.
REPROMPT_S = 12.
MAX_PROMPTS = 2      # the prompt and one reminder
LANE_CONF_MIN = 0.5
FAR_LANE_P, FAR_EDGE_P, EDGE_NEAR_M = 0.7, 0.2, 6.0   # move_over.lane_position's freeway read of the far line
POS_FRAMES, POS_MIN_FRAMES = 20, 10                  # one second of model frames
GEO_HOLD_S = 10.     # a clear read of the lane holds this long through unclear frames, unless a change or his hands
LIVE_HZ = 2.
SILENT_AT_CUTOFF = {"clear": "not_needed", "not_engaged": "not_engaged"}
CONF = {"high": 0.9, "medium": 0.7, "low": 0.4}


def lanes_from(intent):
  """side -> (lanes between the car and that road edge, confidence) from blinker_intent's last second, with the
  far-left limit lifted: there a left edge past 12 m still means lanes that way."""
  params = None
  try:
    from openpilot.sunnypilot.canopy.blinker_intent import PARAMS
    params = dict(PARAMS, left_edge_max_m=math.inf)
  except Exception:
    pass

  def lanes(side):
    try:
      return intent.lanes_now(side, params) if params is not None else intent.lanes_now(side)
    except Exception:
      return None, 0.
  return lanes


class LanePosition:
  """Where the car sits on one side of the road: "edge" (the outermost lane on that side), "lane" (at least one lane
  beyond the near line), or None (can't tell). Two reads over the last second:
    - blinker_intent's road-edge count (lanes_from), confident on about a third of Mark's freeway frames;
    - the far lane line, as move_over.lane_position reads it: far line clear = a lane beyond; far line absent with
      the road edge within 6 m = the outermost lane. Decides on 40-70 % of freeway frames.
  Where both answer on his freeway stretches (1,992 frames, Dec 19) they agree on 99.4 %. A disagreement is None."""

  def __init__(self, intent=None):
    self.count = lanes_from(intent) if intent is not None else (lambda side: (None, 0.))
    self.hist = deque(maxlen=POS_FRAMES)

  def observe(self, edges, far):
    """edges: modeld's (|left edge y|, |right edge y|, left std, right std); far: (far left prob, far right prob)."""
    try:
      self.hist.append((float(edges[0]), float(edges[1]), float(far[0]), float(far[1])))
    except (TypeError, ValueError, IndexError):
      pass

  def read(self, side):
    """(state, lanes to that edge from the count or None)."""
    n, conf = self.count(side)
    cam = None if n is None or conf < LANE_CONF_MIN else ("edge" if n == 0 else "lane")
    far = None
    if len(self.hist) >= POS_MIN_FRAMES:
      i = 0 if side == "left" else 1
      edge = statistics.median(h[i] for h in self.hist)
      p = statistics.median(h[2 + i] for h in self.hist)
      far = "lane" if p > FAR_LANE_P else "edge" if p < FAR_EDGE_P and edge < EDGE_NEAR_M else None
    if cam is not None and far is not None and cam != far:
      return None, None
    state = cam or far
    return state, n if cam is not None else (0 if state == "edge" else None)


def _side(cs):
  left, right = bool(getattr(cs, "leftBlinker", False)), bool(getattr(cs, "rightBlinker", False))
  return "left" if left and not right else "right" if right and not left else None


class ClosureMove:
  """Runs in DesireHelper.update (modeld) every model frame, after route_turn."""

  def __init__(self, path=CLOSURES_PATH, live_path=LIVE_PATH, off_flag=OFF_FLAG):
    self.path, self.live_path, self.off_flag = path, live_path, off_flag
    self.mtime, self.doc, self.off = None, None, False
    self._next_stat = -1e9
    self.done = {}          # closure id -> its final phase
    self.moved = {}         # closure id -> (at, closed side): the no-return veto
    self.cur = None         # the closure being worked
    self.phase, self.why = "idle", None
    self.dist = None
    self.veto_side = None
    self.prompt, self.prompt_seq, self.prompt_wall = None, 0, 0.
    self._prompts, self._prompt_t = 0, -1e9
    self._hands_until = -1e9
    self._live_t, self._live_key = -1e9, None
    self._logged = None
    self._ctx = {}
    self._wall = 0.
    self._geo = {}          # side -> (state, n, monotonic time) of the last clear read

  # ---- input ----
  def refresh(self, now):
    if now < self._next_stat:
      return
    self._next_stat = now + REFRESH_S
    self.off = os.path.exists(self.off_flag)
    try:
      mtime = os.stat(self.path).st_mtime
    except OSError:
      self.mtime, self.doc = None, None
      return
    if mtime == self.mtime:
      return
    self.mtime = mtime
    try:
      with open(self.path) as f:
        d = json.load(f)
      self.doc = d if isinstance(d, dict) and isinstance(d.get("cl"), list) else None
    except Exception:
      self.doc = None

  def _rows(self):
    for c in (self.doc or {}).get("cl", []):
      try:
        yield dict(c, at=float(c["at"]), n=int(c.get("n") or 0), id=str(c["id"]))
      except (KeyError, TypeError, ValueError):
        continue

  # ---- per frame ----
  def update(self, cs, lateral_active, v_ego, route, lanes, changing=None, auto_min=50. * MS_PER_MPH,
             now=None, wall=None):
    """cs: carState; route: RouteTurn (located(), steps, cum); lanes: LanePosition (read(side)); changing: the side
    of a lane change under way (starting or finishing), else None."""
    now = time.monotonic() if now is None else now
    wall = time.time() if wall is None else wall
    self._wall = wall
    if changing is not None or getattr(cs, "steeringPressed", False):
      self._geo = {}        # the lane may change under us: no held read
    try:
      self.refresh(now)
      loc = route.located() if route is not None else None
      along = None
      if loc is not None and self.doc is not None and loc[0] == self.doc.get("rid"):
        along = loc[1]
      self._veto(along)
      if self.off or along is None:
        self._idle("off" if self.off else "no_route")
      else:
        self._step(cs, bool(lateral_active), float(v_ego), route, lanes, changing, auto_min, along, now, wall)
    except Exception:
      self._idle("error")
    self._live(now, wall)

  def _veto(self, along):
    self.veto_side = None
    if along is None:
      return
    for at, closed in self.moved.values():
      if along < at + PASS_M:
        self.veto_side = closed

  def _idle(self, why):
    self.cur, self.dist = None, None
    self._set("idle", why)

  def _step(self, cs, lateral_active, v_ego, route, lanes, changing, auto_min, along, now, wall):
    rows = [(c["at"] - along, c) for c in self._rows()]
    for d, c in rows:
      if d < 0. and c["id"] != self.cur and c["id"] not in self.done:
        self.done[c["id"]] = "passed"    # passed before it got to the window (joined the route past it)
    # the closure being worked stays current until passed, decided or not, so the phone shows the outcome
    ahead = sorted(((d, c) for d, c in rows if (c["id"] not in self.done and d >= 0.) or
                    (c["id"] == self.cur and (d >= 0. or c["id"] not in self.done))), key=lambda x: x[0])
    if not ahead:
      self._idle(None)
      return
    dist, c = ahead[0]
    if c["id"] != self.cur:
      self.cur = c["id"]
      self._prompts, self._prompt_t, self._hands_until = 0, -1e9, -1e9
      self._ctx = {"id": c["id"], "closed": c.get("closed"), "move": c.get("move"), "src": c.get("src"),
                   "kind": c.get("kind"), "conf": c.get("conf")}
      self._set("ahead", None)
    self.dist = dist
    self._ctx.update(dist_ft=round(dist * FT_PER_M), mph=round(v_ego / MS_PER_MPH))
    if c["id"] in self.done:
      return
    if dist < 0.:
      self._final("passed", self.why)
      return
    open_m = min(max(PROMPT_S * v_ego, PROMPT_MIN_M), PROMPT_MAX_M)
    give_m = max(GIVE_UP_MIN_M, GIVE_UP_S * v_ego)
    if dist > open_m:
      self._set("ahead", None)
      return
    self._decide(c, dist, give_m, cs, lateral_active, v_ego, route, lanes, changing, auto_min, along, now, wall)

  def _decide(self, c, dist, give_m, cs, lateral_active, v_ego, route, lanes, changing, auto_min, along, now, wall):
    move, closed = c.get("move"), c.get("closed")
    cutoff = dist < give_m
    if self.phase == "moving":
      if changing != move:       # ended with no report (engagement lost, time cap): not a move
        self._final("declined", "dropped")
      return                     # else DesireHelper reports how it ends (on_done / on_cancel)
    if move is not None and changing == move:
      self._set("moving", None)  # his tap started it
      return
    blinker = _side(cs)
    if move is not None and blinker is not None:
      if blinker != move:
        self._final("declined", "his_blinker")
      elif cutoff:
        self._final("takeover", "no_gap", prompt=True)   # signalled, still held (blind spot) at the cutoff
      else:
        self._set("tapped", None)   # DesireHelper starts it, or holds it on the blind spot
      return

    age = None if not isinstance((self.doc or {}).get("seen"), (int, float)) else wall - float(self.doc["seen"])
    self._ctx["age_s"] = None if age is None else round(age)
    st_closed, n_closed = self._read(lanes, closed, now) if closed in ("left", "right") else (None, None)
    self._ctx.update(pos_closed=st_closed, n_closed=n_closed, pos_target=None)

    # in a closed lane at all? one lane closed: only the outermost on that side. More: the count must say.
    k = max(c["n"], 1)
    if st_closed == "lane" and (k == 1 or (n_closed is not None and n_closed >= k)):
      return self._wait("clear", cutoff)
    if move is None:
      return self._final("takeover", c.get("why") or "unclear", prompt=True)
    if age is None or age > AGE_MAX_S or age < -SKEW_S:
      return self._wait("stale", cutoff)
    if st_closed is None or (k > 1 and n_closed is None):
      return self._wait("geometry", cutoff)
    if k - (n_closed or 0) > 1:
      return self._final("takeover", "multi_lane", prompt=True)
    lane_count = c.get("lanes")
    if isinstance(lane_count, int) and lane_count > 0 and lane_count <= k:
      return self._final("takeover", "lane_count", prompt=True)
    st_target, _ = self._read(lanes, move, now)
    self._ctx["pos_target"] = st_target
    if st_target != "lane":
      return self._wait("no_target_lane", cutoff)
    turn = self._maneuver(route, along, dist, closed)
    if turn == "turn":
      return self._final("takeover", "turn", prompt=True)
    if not lateral_active:
      return self._wait("not_engaged", cutoff)
    if v_ego < auto_min or v_ego > MPH_MAX * MS_PER_MPH:
      return self._wait("speed", cutoff)
    if getattr(cs, "steeringPressed", False):
      self._hands_until = now + HANDS_HOLD_S
    if now < self._hands_until:
      return self._wait("hands", cutoff)
    if turn == "junction" or abs(getattr(cs, "steeringAngleDeg", 0.)) > STEER_MAX_DEG:
      return self._wait("junction", cutoff)
    if blindspot_busy(cs):
      return self._wait("blindspot", cutoff)
    if cutoff:
      return self._final("takeover", "no_tap" if self._prompts else "late", prompt=True)
    if self._prompts < MAX_PROMPTS and now - self._prompt_t >= REPROMPT_S:
      self._prompts += 1
      self._prompt_t = now
      self._emit(move)
    self._set("prompted", None)

  def _read(self, lanes, side, now):
    """LanePosition's read, or the last clear one while it is under GEO_HOLD_S old (cleared on a change or his hands)."""
    state, n = lanes.read(side)
    if state is not None:
      self._geo[side] = (state, n, now)
      return state, n
    held = self._geo.get(side)
    if held is not None and now - held[2] < GEO_HOLD_S:
      return held[0], held[1]
    return None, None

  def _maneuver(self, route, along, dist, closed):
    """'turn' when a route maneuver on the closed side comes before the closure + TURN_GUARD_M (moving away from it
    is the wrong lane), 'junction' when any maneuver is within JUNCTION_M ahead, else None."""
    out = None
    for s in getattr(route, "steps", []):
      slug = str(s.get("a", "")).lower()
      desire = desire_for_slug(slug)
      if slug in PASS_SLUGS or desire is None:
        continue
      d = route.cum[s["i"]] - along
      if d < -JUNCTION_M or d > dist + TURN_GUARD_M:
        continue
      if desire.endswith(closed.capitalize()) and d >= 0.:
        return "turn"
      if abs(d) <= JUNCTION_M:
        out = "junction"
    return out

  # ---- DesireHelper reports the change it carried ----
  def on_done(self, side):
    if self.cur is not None and self._ctx.get("move") == side and self.phase in ("moving", "tapped", "prompted"):
      c = next((c for c in self._rows() if c["id"] == self.cur), None)
      if c is not None:
        # the same side again within PASS_M (a zone in pieces) is covered by this move: no second one
        for o in self._rows():
          if o["id"] == c["id"] or (o.get("closed") == c.get("closed") and 0. <= o["at"] - c["at"] <= PASS_M):
            self.moved[o["id"]] = (o["at"], o.get("closed"))
            self.done.setdefault(o["id"], "moved")
      self._final("moved", None)

  def on_cancel(self, side, reason):
    if self.cur is None or self._ctx.get("move") != side or self.phase != "moving":
      return
    if reason == "blindspot":
      self._set("tapped", "blindspot_cancel")   # back in the lane, waiting under his blinker (bsm_abort)
    else:
      self._final("declined", reason)           # his hands or his blinker: his call for this closure

  # ---- output ----
  def _wait(self, why, cutoff):
    if cutoff:
      if why in SILENT_AT_CUTOFF:
        return self._final(SILENT_AT_CUTOFF[why], why)
      return self._final("takeover", why, prompt=True)
    self._set("wait" if why != "clear" else "clear", why)

  def _final(self, phase, why, prompt=False):
    if prompt:
      self._emit("takeover")
    if self.cur is not None:
      self.done[self.cur] = phase
    self._set(phase, why)

  def _emit(self, kind):
    self.prompt, self.prompt_wall = kind, self._wall
    self.prompt_seq += 1
    self._ctx["prompt"] = kind
    self._log("prompt_" + kind, force=True)
    self._live_t = -1e9   # write it now: plannerd plays it

  def _set(self, phase, why):
    self.phase, self.why = phase, why
    self._log(phase)

  def _log(self, action, force=False):
    key = (self.cur, action, self.why)
    if key == self._logged and not force:
      return
    self._logged = key
    ctx = dict(self._ctx, why=self.why, phase=self.phase)
    if _log_decision is not None:
      try:
        _log_decision(FEATURE, action, CONF.get(ctx.get("conf"), 0.), ctx=ctx, live=True)
      except Exception:
        pass
    if cloudlog is not None:
      try:
        cloudlog.event("canopy_closure", action=action, **{k: v for k, v in ctx.items() if v is not None})
      except Exception:
        pass

  def _live(self, now, wall):
    """/dev/shm/canopy/closure_move.json for plannerd (the prompt) and hudd (the phone view), LIVE_HZ and on change."""
    key = (self.cur, self.phase, self.why, self.prompt_seq, self.veto_side)
    if key == self._live_key and now - self._live_t < 1. / LIVE_HZ:
      return
    self._live_key, self._live_t = key, now
    out = {"t": round(wall, 2), "id": self.cur, "phase": self.phase, "why": self.why,
           "dist_ft": None if self.dist is None else round(self.dist * FT_PER_M),
           "closed": self._ctx.get("closed") if self.cur else None, "move": self._ctx.get("move") if self.cur else None,
           "age_s": self._ctx.get("age_s") if self.cur else None, "veto": self.veto_side,
           "prompt": self.prompt, "seq": self.prompt_seq, "pt": round(self.prompt_wall, 2)}
    try:
      os.makedirs(os.path.dirname(self.live_path), exist_ok=True)
      tmp = self.live_path + ".tmp"
      with open(tmp, "w") as f:
        json.dump(out, f, separators=(",", ":"))
      os.replace(tmp, self.live_path)
    except OSError:
      pass


PROMPT_FRESH_S = 2.


class PromptReader:
  """plannerd: each new prompt in the live file, once, while it is fresh. Nothing is replayed at start."""

  def __init__(self, path=LIVE_PATH):
    self.path, self.seq, self.mtime = path, None, None

  def poll(self, wall=None):
    try:
      st = os.stat(self.path)
      key = (st.st_ino, st.st_mtime_ns, st.st_size)   # each write is a new file (os.replace): the inode moves
      if key == self.mtime:
        return None
      self.mtime = key
      with open(self.path) as f:
        d = json.load(f)
      seq, kind = int(d.get("seq", 0)), d.get("prompt")
    except (OSError, ValueError, TypeError, AttributeError):
      return None
    wall = time.time() if wall is None else wall
    prev, self.seq = self.seq, seq
    if prev is None or seq == prev or seq == 0:
      return None
    if wall - float(d.get("pt", 0.)) > PROMPT_FRESH_S:
      return None
    return kind
