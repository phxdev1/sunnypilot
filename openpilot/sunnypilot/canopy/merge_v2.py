"""Canopy merge v2, step A (Mark, Dec 29 2026, /opt/leaf-sp/merge-design-1229.md): freeway, 50 mph and up.

The signal asks, the car waits for a good moment, says so, goes.
  ASK    A signal at 50 mph or more (tap or held) is a request to change one lane that way, held until it ends.
  WAIT   Every frame, both at once: ZONE (today's lane check at this speed: no road edge that side, relc.py's flag,
         the far lane line on that side seen in the last second, relc.py's NEARSIDE_PROB, and room to finish before
         the route's next maneuver, route_turn.ahead) and CLEAR (the blind spot on the change's own side, the rear radar
         in that lane behind and beside us: merge_plan.clear). Neither gates the other; the record says which one holds.
  TONE   On the first frame both hold: the go tone, then BEAT_S with both still holding, then the move. No countdown.
         His nudge toward the signal starts it at once when both hold. Clear or zone lost during the beat: the cancel
         tone, back to waiting, the request stands.
  MOVE   DesireHelper keeps checking clear through the move while the car is still clear of the line (bsm_abort's
         window): lost there, the cancel tone and back to the lane, the request over until a fresh signal. Past the line it finishes.
  END    EXPIRE_S after the first signal frame, the expired tone; he signals again to ask again. A tap carries the
         request (dark at a tap's length is his tap ending). Signal off after a hold, the other signal, steering
         against it, the brake and the Nav swipe cancel it (cancel tone). He crosses himself before the car's move:
         done quietly, never a second lane. Under 25 mph or with Canopy not steering: quiet end.
  Under 50 mph nothing here runs: the signal came on in the nudge band, DesireHelper's rule there is unchanged.

Lane ahead (design rule 2): measured on the 23 recorded freeway signals with an rlog, the model's leads (modelV2
leadsV3) reported a car one lane over in 0 of the 9 merges where a lead sat ahead in the new lane after the crossing.
They see only the car in our own path, so they are not used. What is reliable is the rear radar's own-side band,
which tracks cars beside and up to about 12 m ahead of the bumper (merge_plan: ahead_close, ahead_closing). A car
farther ahead in the target lane is a stated limit of step A.

Settings: BEAT_S and EXPIRE_S are constants here; /data/canopy/merge_v2.json {"beat_s": 0.7, "expire_s": 12} overrides
them (read when a request is asked). Off switch: /data/canopy/merge_v2_off present = today's behaviour exactly.
Everything here is stdlib and bsm_abort only, runs in modeld's frame loop, and fails to "no change": a fault ends the
request quietly (why "error") and DesireHelper carries on as today.
"""
import json
import os
import time

from openpilot.sunnypilot.canopy import merge_plan
from openpilot.sunnypilot.canopy.bsm_abort import BsmAbortWindow, LINE_PROB_MIN, side_occupied

try:
  from openpilot.sunnypilot.canopy.decision_log import log_decision as _log_decision
except Exception:
  _log_decision = None
try:
  from openpilot.common.swaglog import cloudlog
except Exception:
  cloudlog = None

FEATURE = "merge_v2"
OFF_PATH = "/data/canopy/merge_v2_off"
SETTINGS_PATH = "/data/canopy/merge_v2.json"
OFF_CHECK_S = 2.0
REAR_READ_S = 0.1          # the rear record is read at most this often (hudd writes it at 10 Hz)
PUBLISH_FRAMES = 5         # the Nav record every 5 model frames (4 Hz)
HOLD_FRAMES = 40           # a settled request (cancel, expired, done) stays on the Nav record this long (2 s)

BEAT_S = 0.7               # the beat between the go tone and the move (Mark, Dec 28: "wait a beat, then begin")
EXPIRE_S = 12.0            # a held request lives this long from the first signal frame (first value; learned later)
BEAT_RANGE = (0.2, 3.0)
EXPIRE_RANGE = (3.0, 60.0)

# Zone: the far lane line on the change's side (modelV2 laneLineProbs[0] left, [3] right) at relc.py's NEARSIDE_PROB or
# more, seen inside the last second. On the 23 recorded freeway signals every merge v2 starts had it at 0.23 or more over
# the first 0.7 s; the one exit he took himself (a turn) had 0.02 to 0.08, and so did the one "none" the old rule started
# and cancelled. The hold keeps a one-frame flicker (three merges dipped to 0.14 to 0.18) from pulling the beat back.
FAR_LINE_MIN = 0.2
FAR_LINE_HOLD_FRAMES = 20
# Zone: room to finish before the route's next maneuver (route_turn.ahead, Zia's step): the change needs
# v x (beat + CHANGE_S_FWY) metres (merge_plan). Both recorded freeway "turns" were exits Zia named 68 and 69 m ahead.
CHANGE_S_FWY = merge_plan.CHANGE_S_FWY

# The Leaf's tap: 3 flashes, carState lit 1.8 s, plus DesireHelper's 0.5 s hold (lc_announce.TAP_S, TAP_WINDOW_S).
TAP_S = 2.3
TAP_WINDOW_S = 0.5

# He crossed the line himself (canopy-signal-merge, Dec 26): the target line lost near the car and found farther out.
LOST_NEAR_M = 1.3
FOUND_FARTHER_M = 0.3

WAIT_ZONE, WAIT_CLEAR, GO, MOVING, CANCEL, EXPIRED, DONE = "wait_zone", "wait_clear", "go", "moving", "cancel", "expired", "done"
LIVE = (WAIT_ZONE, WAIT_CLEAR, GO)
QUIET_WHYS = ("speed", "not_active", "by_hand", "error")

WHY_TEXT = {
  "zone": "Waiting for a lane that way",
  "edge": "No lane that way, road edge",
  "far_line": "No lane line seen that way",
  "turn_ahead": "Turn coming up too soon",
  "ok": "Clear to merge",
  "blind_spot": "Car in the blind spot",
  "rear_close": "Car right behind in that lane",
  "rear_closing": "Car coming up fast behind",
  "ahead_close": "Car right beside, ahead in that lane",
  "ahead_closing": "Car ahead in that lane falling back",
  "expired": "Signal expired, signal again to merge",
  "blinker_off": "Signal turned off",
  "opposite_blinker": "Other signal on",
  "torque_against": "Steered against it",
  "brake": "Brake is on",
  "nav_swipe": "Cancelled on Nav",
  "by_hand": "You changed lanes yourself",
  "slowed_to_turn": "Slowed or turned, not a merge",
  "speed": "Too slow to merge",
  "not_active": "Canopy is not steering",
  "error": "Merge check failed",
}


def _clamp(v, lo, hi, default):
  try:
    v = float(v)
  except (TypeError, ValueError):
    return default
  return default if not (lo <= v <= hi) else v


def read_settings(path=SETTINGS_PATH):
  """(beat_s, expire_s): the constants, each overridden by the file when it holds a sane number. Never raises."""
  beat, expire = BEAT_S, EXPIRE_S
  try:
    with open(path, encoding="utf-8") as f:
      d = json.loads(f.read(4096))
    if isinstance(d, dict):
      beat = _clamp(d.get("beat_s", beat), *BEAT_RANGE, default=beat)
      expire = _clamp(d.get("expire_s", expire), *EXPIRE_RANGE, default=expire)
  except Exception:
    pass
  return beat, expire


class HandCross:
  """His own move over the line toward the signalled side, before the car's: bsm_abort's at_line test (the line at the
  tyre, or the model's relabel), plus the target line lost near the car and found again farther out (worn paint)."""

  def __init__(self):
    self.reset()

  def reset(self):
    self.window = BsmAbortWindow()
    self.unseen = 0
    self.lost_near = False
    self.at_line = False

  def update(self, going_left, lane_info):
    try:
      prev = self.window.last_gap
      self.window.update(going_left, lane_info, 0.)
      if self.window.closed:
        self.at_line = True
      gap = None
      if lane_info is not None:
        ly, ry, lp, rp = (float(x) for x in lane_info)
        if (lp if going_left else rp) >= LINE_PROB_MIN:
          gap = -ly if going_left else ry
      if gap is None:
        self.unseen += 1
        self.lost_near = self.lost_near or (prev is not None and prev < LOST_NEAR_M)
        return self.at_line
      if self.lost_near and self.unseen and prev is not None and gap > prev + FOUND_FARTHER_M:
        self.at_line = True
      self.unseen, self.lost_near = 0, False
    except Exception:
      pass
    return self.at_line


class MergeRequest:
  """One held request: the phases above, timed from the first signal frame. Pure; DesireHelper feeds it."""

  def __init__(self, side, rid, beat_s=BEAT_S, expire_s=EXPIRE_S, reason="auto", mph=None):
    self.side, self.id, self.beat_s, self.expire_s, self.reason, self.mph = side, rid, beat_s, expire_s, reason, mph
    self.phase, self.why = WAIT_ZONE, "zone"
    self.t = 0.0             # since the first signal frame
    self.beat_t = 0.0
    self.lit_s = 0.0         # his blinker, seconds lit
    self.carried = False     # dark at a tap's length: the request stands
    self.tones = 0           # go tones sounded (the record and the replay count them)
    self.aborts = 0          # moves pulled back before the line
    self.moved_at = None     # t of the (last) start

  @property
  def live(self):
    return self.phase in LIVE

  @property
  def settled(self):
    return self.phase in (CANCEL, EXPIRED, DONE)

  def blinker(self, lit, dt):
    """Every frame before the move: his blinker on the request's side. Returns "off" when dark after a hold."""
    if lit:
      self.lit_s += dt
      return None
    if self.carried:
      return None
    if self.lit_s <= TAP_S + TAP_WINDOW_S:
      self.carried = True
      return None
    return "off"

  def frame(self, dt, *, zone_why=None, clear_why=None, cancel_why=None, nudge=False):
    """One frame while live. Returns None, "tone" (the beat starts), "start" (the beat is over, move now), "start_now"
    (his nudge with both holding: tone and move at once), "beat_abort" (clear or zone lost during the beat), "cancel"
    or "expire"."""
    if not self.live:
      return None
    self.t += dt
    if cancel_why is not None:
      self.phase, self.why = CANCEL, cancel_why
      return "cancel"
    if self.t >= self.expire_s:
      self.phase, self.why = EXPIRED, "expired"
      return "expire"
    ok = zone_why is None and clear_why is None
    waiting = (WAIT_ZONE, zone_why) if zone_why is not None else (WAIT_CLEAR, clear_why)
    if self.phase == GO:
      if not ok:
        self.phase, self.why = waiting
        return "beat_abort"
      self.beat_t += dt
      if self.beat_t + 1e-6 >= self.beat_s:
        return self._start()
      return None
    if not ok:
      self.phase, self.why = waiting
      return None
    if nudge:
      self.tones += 1
      self._start()
      return "start_now"   # his nudge with both holding: the tone and the move at once
    self.phase, self.why, self.beat_t = GO, "ok", 0.0
    self.tones += 1
    return "tone"

  def _start(self):
    self.phase, self.why, self.moved_at = MOVING, None, self.t
    return "start"

  def aborted(self, why):
    """The move was pulled back before the line (counted; DesireHelper then ends the request)."""
    self.phase, self.why, self.aborts = WAIT_CLEAR, why, self.aborts + 1

  def end(self, phase, why):
    self.phase, self.why = phase, why

  def left_s(self):
    return max(0.0, self.beat_s - self.beat_t) if self.phase == GO else 0.0

  def record(self):
    return {"id": self.id, "side": self.side, "phase": self.phase, "lanes_left": 1, "left_s": round(self.left_s(), 2),
            "why": self.why, "t": round(self.t, 2), "tones": self.tones, "aborts": self.aborts}


class MergeV2:
  """The step A controller DesireHelper holds: the switch, the settings, the rear record, the live request, tones
  (through lc_announce's cue file) and the Nav record (merge_plan.MergeLive). Never raises into the frame loop."""

  def __init__(self, rear_path=merge_plan.REAR_PATH, live_path=merge_plan.MERGE_PATH, off_path=OFF_PATH,
               settings_path=SETTINGS_PATH, clock=time.monotonic, lc=None):
    self.rear_path, self.off_path, self.settings_path, self.clock, self.lc = rear_path, off_path, settings_path, clock, lc
    self.live = merge_plan.MergeLive(path=live_path)
    self.req = None
    self.hand = HandCross()
    self._rear, self._rear_state, self._rear_read = None, "missing", -1e9
    self._off, self._off_t = False, -1e9
    self._frames = 0
    self._hold = 0
    self._last_key = None
    self._ids = 0
    self._settled = None   # the last settled request's record, held on the Nav record after the blinker is off
    self._far_since = [FAR_LINE_HOLD_FRAMES + 1, FAR_LINE_HOLD_FRAMES + 1]   # frames since the far line was seen, left, right
    self._far_known = False
    self.last_clear = (None, None, "unknown")   # why, closing summary, rear state, from the last clear_why()

  # --- switch and settings ---------------------------------------------------------------------------------------

  def enabled(self):
    """True unless /data/canopy/merge_v2_off exists (checked every 2 s). A failed check reads as off."""
    now = self.clock()
    if now - self._off_t >= OFF_CHECK_S:
      self._off_t = now
      try:
        self._off = os.path.exists(self.off_path)
      except Exception:
        self._off = True
    return not self._off

  # --- the request ---------------------------------------------------------------------------------------------

  def ask(self, side, reason="auto", mph=None):
    """A fresh signal at 50 mph or more: the held request. Returns it (or None when the controller is faulted)."""
    try:
      beat, expire = read_settings(self.settings_path)
      self._ids += 1
      rid = self._ids
      if self.lc is not None:
        try:
          rid = self.lc.claim()    # one id with the announcer, so Nav's swipe (POST /lanechange/cancel) names it
        except Exception:
          pass
      self.req = MergeRequest(side, rid, beat, expire, reason, mph)
      self.hand.reset()
      self._hold = 0
      self._last_key = None
      self._event("ask", self.req)
      return self.req
    except Exception:
      self.req = None
      return None

  def drop(self):
    """The blinker episode is over (state off)."""
    if self.req is not None and self.req.settled:
      self._hold, self._settled = HOLD_FRAMES, self.req.record()
    self.req = None

  def nav_cancel(self):
    try:
      return bool(self.lc is not None and self.lc._nav_cancel())
    except Exception:
      return False

  # --- zone -----------------------------------------------------------------------------------------------------

  def observe_far(self, far):
    """Every frame: modeld's far lane line probabilities (left, right). None (not given) leaves the zone to the edge."""
    try:
      if far is None:
        self._far_known = False
        return
      for i in range(2):
        self._far_since[i] = 0 if float(far[i]) >= FAR_LINE_MIN else min(self._far_since[i] + 1, FAR_LINE_HOLD_FRAMES + 1)
      self._far_known = True
    except Exception:
      self._far_known = False

  def zone_why(self, side, edge, next_m=None, v_ego=None, beat_s=BEAT_S):
    """None when there is a lane that way by today's check and room to finish, else "edge", "far_line" or
    "turn_ahead" (the route's next maneuver, next_m metres on, is nearer than v x (beat + CHANGE_S_FWY))."""
    if edge:
      return "edge"
    if self._far_known and self._far_since[0 if side == "left" else 1] > FAR_LINE_HOLD_FRAMES:
      return "far_line"
    try:
      if next_m is not None and v_ego is not None and float(next_m) < float(v_ego) * (float(beat_s) + CHANGE_S_FWY):
        return "turn_ahead"
    except (TypeError, ValueError):
      pass
    return None

  # --- clear ----------------------------------------------------------------------------------------------------

  def rear(self):
    now = self.clock()
    if now - self._rear_read >= REAR_READ_S:
      self._rear_read = now
      self._rear, self._rear_state = merge_plan.read_rear(self.rear_path, now=now)
    return self._rear

  def clear_why(self, side, carstate):
    """None when clear for a change toward side now, else why. The blind spot on that side, then the rear radar band
    there (merge_plan.clear); no rear record is the blind spot rule alone. A fault reads as "error" (not clear)."""
    try:
      bs = (bool(carstate.leftBlindspot), bool(carstate.rightBlindspot))
      why, closing, state = merge_plan.clear(side, bs, self.rear())
      if why is None and side_occupied(side == "left", *bs):
        why = "blind_spot"
      self.last_clear = (why, closing, state)
      return why
    except Exception:
      self.last_clear = ("error", None, "unknown")
      return "error"

  # --- tones and the log --------------------------------------------------------------------------------------

  def tone(self, kind):
    """go | cancel | expired, through lc_announce's cue file (plannerd plays the slot, Nav sees the cue)."""
    try:
      if self.lc is not None:
        self.lc.sound(f"merge_{kind}")
    except Exception:
      pass

  def _event(self, action, req, **kw):
    ctx = {"id": req.id, "side": req.side, "phase": req.phase, "why": req.why, "t": round(req.t, 2), "reason": req.reason,
           "mph": req.mph, "beat_s": req.beat_s, "expire_s": req.expire_s, "rear": self.last_clear[2],
           "closing": self.last_clear[1], **kw}
    if cloudlog is not None:
      try:
        cloudlog.event("canopy_merge_v2", action=action, **{k: v for k, v in ctx.items() if v is not None})
      except Exception:
        pass
    if _log_decision is not None:
      try:
        _log_decision(FEATURE, action, 1.0, ctx=ctx, live=True)
      except Exception:
        pass

  def log_phase(self, req):
    """Once per phase or why change."""
    key = (req.id, req.phase, req.why)
    if key != self._last_key:
      self._last_key = key
      self._event("phase", req)

  # --- the record for Nav ---------------------------------------------------------------------------------------

  def publish(self, carstate, changing_side=None, force=False):
    """ready (both sides, the clear check), auto (none in step A) and the request, for hudd /hud "merge". Every
    PUBLISH_FRAMES frames; a settled request stays HOLD_FRAMES after the blinker is off. Never raises."""
    self._frames += 1
    if self._hold:
      self._hold -= 1
    if not force and self._frames % PUBLISH_FRAMES:
      return
    try:
      ready = {}
      for side in ("left", "right"):
        if changing_side is not None:
          ready[side] = {"ok": False, "why": "changing"}
          continue
        why = self.clear_why(side, carstate)
        ready[side] = {"ok": why is None, "why": why or "ok"}
      auto = {"ok": False, "side": None, "lanes": 0, "why": "no_route"}
      plan = None
      if self.req is not None:
        plan = self.req.record()
      elif self._hold:
        plan = self._settled
      self.live.publish(ready, auto, plan, force=force)
    except Exception:
      pass
