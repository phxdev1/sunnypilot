from openpilot.cereal import log, custom
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot.selfdrive.controls.lib.auto_lane_change import AutoLaneChangeController, AutoLaneChangeMode
from openpilot.sunnypilot.selfdrive.controls.lib.lane_turn_desire import LaneTurnController
from openpilot.sunnypilot.canopy.blinker_intent import BlinkerIntent
from openpilot.sunnypilot.canopy import params_file
from openpilot.sunnypilot.canopy.bsm_abort import BsmAbortWindow, side_occupied
from openpilot.sunnypilot.canopy.closure_move import ClosureMove, LanePosition
from openpilot.sunnypilot.canopy.lc_announce import LaneChangeAnnounce, GO, CANCEL
from openpilot.sunnypilot.canopy import merge_v2 as mv2
from openpilot.sunnypilot.canopy.route_turn import RouteTurn
from openpilot.sunnypilot.canopy.turn_finish import TurnFinish
from openpilot.sunnypilot.canopy.turn_geometry import TurnGeometry
from openpilot.sunnypilot.canopy.turn_phase import TurnPhaseWriter

LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection
TurnDirection = custom.ModelDataV2SP.TurnDirection

# Canopy lane change speeds (Mark, Nov 26: "Let's limit it to 50"):
#  - 50 mph and up: the blinker alone starts a lane change, as on the freeway.
#  - 25 to 50 mph (surface streets): the blinker alone is a turn. A light nudge on the wheel toward the
#    blinker starts the change, only with the wheel near straight, no brake in the last 2 s and not
#    slowing hard. (Nov 25 lap, 27.4 min: a right turn signalled at 31 mph was taken as a lane change
#    and steered toward the curb, so the blinker alone never starts one here.)
#  - under 25 mph: always a turn.
LANE_CHANGE_SPEED_MIN = 25 * CV.MPH_TO_MS
LANE_CHANGE_AUTO_MIN = 50 * CV.MPH_TO_MS
NUDGE_MAX_ANGLE_DEG = 10.0
NUDGE_NO_BRAKE_FRAMES = int(2.0 / DT_MDL)
NUDGE_MIN_ACCEL = -1.0
# A change under way is dropped if the car slows below this or the wheel goes past TURN_ANGLE_DEG
# under LANE_CHANGE_AUTO_MIN: that is a turn, not a merge.
LANE_CHANGE_ABORT_SPEED = 20 * CV.MPH_TO_MS
TURN_ANGLE_DEG = 30.0
LANE_CHANGE_TIME_MAX = 10.
LANE_CHANGE_START_TIME = 0.5
# Canopy: a live intent change (no nudge) waits 1.5 s after blinker-on, giving him a beat to cancel a
# flick of the stalk before the car commits to the change. With lc_announce on, its pause does this instead.
INTENT_DELAY_FRAMES = int(1.5 / DT_MDL)

TURN_DESIRES = {
  TurnDirection.none: log.Desire.none,
  TurnDirection.turnLeft: log.Desire.turnLeft,
  TurnDirection.turnRight: log.Desire.turnRight,
}
ROUTE_DESIRES = {  # Canopy: route_turn's lean, used only when the lane turn is none and no change is under way
  "turnLeft": TURN_DESIRES[TurnDirection.turnLeft],
  "turnRight": TURN_DESIRES[TurnDirection.turnRight],
  "keepLeft": log.Desire.keepLeft,
  "keepRight": log.Desire.keepRight,
}

BLINKER_HOLD_FRAMES = int(0.5 / DT_MDL)  # Canopy: hold each side 0.5 s past its last lit frame

# Canopy hold-to-merge: plannerd (canopy/lane_hold.py) writes "right" here while the car is before
# one of the route's exits and not yet in the rightmost lane. Only then does a held right blinker get
# another lane change after the first; everywhere else a hold is one change. Each extra change still
# waits HOLD_SETTLE_TIME, the blind spot gate and the road edge check, and a hold stops at
# MAX_HOLD_CHANGES.
HOLD_FILE = "/dev/shm/canopy_hold"
HOLD_READ_FRAMES = 5
HOLD_SETTLE_TIME = 1.5
# Canopy blind spot (Mark, Dec 19, replacing the Nov 25 right-side advisory): a car in the blind spot on
# the change side blocks the change on either side, and cancels it while the car is still clear of the line
# (bsm_abort.py). A cancelled change waits in preLaneChange, still showing laneChangeBlocked, and does not
# start again until the blinker is signalled afresh, so it never swings back and forth. While his hands
# steer toward the change the blind spot never cancels it: the car is his.
MAX_HOLD_CHANGES = 4


class _HeldBlinkers:
  """carState with the turn signals held through the dark phase of each flash, so a quick
  3-blink stalk tap reads as one continuous signal. Every other field passes through."""
  __slots__ = ("_cs", "leftBlinker", "rightBlinker")

  def __init__(self, cs, left, right):
    self._cs, self.leftBlinker, self.rightBlinker = cs, left, right

  def __getattr__(self, name):
    return getattr(self._cs, name)


class DesireHelper:
  def __init__(self):
    p = params_file.load()
    self.lane_change_speed_min = p["lane_change_speed_min_mph"] * CV.MPH_TO_MS
    self.lane_change_auto_min = p["lane_change_auto_min_mph"] * CV.MPH_TO_MS
    self.lane_change_state = LaneChangeState.off
    self.lane_change_direction = LaneChangeDirection.none
    self.lane_change_timer = 0.0
    self.prev_one_blinker = False
    self._blinker_hold = [0, 0]  # frames left on the hold, left and right
    self.desire = log.Desire.none
    self.alc = AutoLaneChangeController(self)
    self.lane_turn_controller = LaneTurnController(self)
    self.lane_turn_direction = TurnDirection.none
    try:
      self.route_turn = RouteTurn()
    except Exception:
      self.route_turn = None
    self.turn_finish = TurnFinish(DT_MDL)   # Canopy, Dec 9: end a turn desire once the car has come around
    try:
      self.turn_geo = TurnGeometry()        # Canopy: how far round the turn goes (route, map, habit), for turn_finish
    except Exception:
      self.turn_geo = None
    try:
      self.turn_phase = TurnPhaseWriter()   # Canopy: the turn's phase for Boost in card
    except Exception:
      self.turn_phase = None
    self.enable_bsm = False  # set from has_bsm(CP) by modeld
    self.hold_side = ""      # Canopy: "right" while a held right blinker may keep going
    self._hold_read = 0
    self.hold_changes = 0    # lane changes made on this hold
    self._right_bs_seen = False  # Canopy: right blind spot read occupied at any point in this right change
    self.bsm_window = BsmAbortWindow()
    self._bsm_cancelled = False    # Canopy: the blind spot cancelled a change under this blinker; no restart on it
    self._bsm_blocked = False      # Canopy: blocked this frame, for the log on the first blocked frame
    self._since_brake = NUDGE_NO_BRAKE_FRAMES  # Canopy: model frames since the brake was last pressed
    try:
      self.blinker_intent = BlinkerIntent()
    except Exception:
      self.blinker_intent = None
    if self.route_turn is not None and self.blinker_intent is not None:
      # Canopy: route_turn's lane lead-in. A Canopy hook must never stop modeld starting (Dec 9: a missing
      # lanes_now crashed DesireHelper() at startup), so a missing helper just turns the lead-in off.
      self.route_turn.lanes = getattr(self.blinker_intent, "lanes_now", None)
    try:
      self.closure = ClosureMove()   # Canopy, Dec 19: a lane closed ahead on the route -> the move away from it
      self.lane_pos = LanePosition(self.blinker_intent)
    except Exception:
      self.closure = None
    self._intent_go = False        # Canopy: blinker_intent said lane change, gate live: no nudge needed
    self._intent_frames = 0        # Canopy: model frames in preLaneChange under this blinker, for the intent delay
    try:
      self.lc_announce = LaneChangeAnnounce()   # Canopy, Dec 19: announce, pause, then move (Mark: never silently)
    except Exception:
      self.lc_announce = None
    self._lc_cancelled = False     # Canopy: he cancelled the announced change; nothing restarts under this blinker
    self._lc_wait_dark = False     # Canopy: cancelled with the other blinker; no new change until both are dark
    # Canopy merge v2, step A (Mark, Dec 29): at 50 mph and up the signal is a held request; zone and clear are checked
    # every frame, then the go tone, a beat, the move (merge_v2.py). Off with /data/canopy/merge_v2_off. None here, or
    # any fault inside, is today's rule. Under 50 mph nothing changes.
    try:
      self.merge_v2 = mv2.MergeV2(lc=self.lc_announce)
    except Exception:
      self.merge_v2 = None

  def _v2_req(self):
    """The merge v2 request held under this blinker, or None (today's rule runs)."""
    try:
      return self.merge_v2.req if self.merge_v2 is not None else None
    except Exception:
      return None

  def _v2_end(self, req, phase, why, tone=None):
    """A merge v2 request settles (cancel, expired, done); the tone unless the why is a quiet one."""
    try:
      req.end(phase, why)
      self.merge_v2.log_phase(req)
      if tone is not None and why not in mv2.QUIET_WHYS:
        self.merge_v2.tone(tone)
    except Exception:
      pass

  def _v2_off(self):
    """The blinker episode is over under merge v2: state off and the request dropped."""
    self.lane_change_state = LaneChangeState.off
    self.lane_change_direction = LaneChangeDirection.none
    self.lane_change_timer = 0.0
    self._intent_go = False
    try:
      self.merge_v2.drop()
    except Exception:
      pass

  def _v2_pre_frame(self, req, carstate, v_ego, below_speed, left_edge, right_edge, lane_info):
    """Canopy merge v2 (step A): one preLaneChange frame of a held request at 50 mph and up. Returns None, or whether
    his nudge chose it when the change starts this frame. Any fault ends the request quietly: nothing starts."""
    mv = self.merge_v2
    try:
      going_left = req.side == "left"
      self.lane_change_direction = LaneChangeDirection.left if going_left else LaneChangeDirection.right
      lit = carstate.leftBlinker if going_left else carstate.rightBlinker
      other = carstate.rightBlinker if going_left else carstate.leftBlinker
      if below_speed:
        self._v2_end(req, mv2.CANCEL, "speed")
        self._v2_off()
        return None
      dark = req.blinker(lit, DT_MDL) == "off"
      if req.settled:
        if not lit:
          self._v2_off()   # cancelled, expired or done: the episode ends when his signal is off
        return None
      if dark:   # his signal off after a hold (a tap's dark carries the request)
        self._lc_cancelled = True
        self._v2_end(req, mv2.CANCEL, "blinker_off", tone="cancel")
        self._v2_off()
        return None
      torque_applied = carstate.steeringPressed and \
                       ((carstate.steeringTorque > 0) if going_left else (carstate.steeringTorque < 0))
      torque_against = carstate.steeringPressed and \
                       ((carstate.steeringTorque < 0) if going_left else (carstate.steeringTorque > 0))
      blindspot_detected = side_occupied(going_left, carstate.leftBlindspot, carstate.rightBlindspot)
      if blindspot_detected and not self._bsm_blocked:
        cloudlog.event("canopy_bsm", phase="blocked", side=req.side, mph=round(v_ego * CV.MS_TO_MPH), nudge=bool(torque_applied))
      self._bsm_blocked = bool(blindspot_detected)
      edge_detected = bool(left_edge if going_left else right_edge)
      self.alc.update_lane_change(blindspot_detected, edge_detected, carstate.brakePressed, torque_applied)  # the stock alerts
      if mv.hand.update(going_left, lane_info):
        # he crossed the line himself before the car's move: done, quietly, never a second lane
        self._v2_end(req, mv2.DONE, "by_hand")
        cloudlog.event("canopy_lane_change", phase="cancel", side=req.side, why="by_hand", t=0.0, mph=round(v_ego * CV.MS_TO_MPH))
        return None
      cancel_why = "opposite_blinker" if other else "torque_against" if torque_against else \
                   "brake" if carstate.brakePressed else "nav_swipe" if mv.nav_cancel() else None
      if other:
        self._lc_wait_dark = True   # the other side's signal is his "no", not a new change
      act = req.frame(DT_MDL, zone_why=mv.zone_why(req.side, edge_detected, self._route_ahead_m(), v_ego, req.beat_s),
                      clear_why=mv.clear_why(req.side, carstate), cancel_why=cancel_why, nudge=bool(torque_applied))
      mv.log_phase(req)
      if act == "tone":
        mv.tone("go")
      elif act in ("start", "start_now"):
        if act == "start_now":
          mv.tone("go")
        mv._event("go", req, nudge=bool(torque_applied), lit_s=round(req.lit_s, 2))
        return bool(torque_applied)
      elif act == "beat_abort":
        mv.tone("cancel")
      elif act == "cancel":
        self._lc_cancelled = True
        if req.why not in mv2.QUIET_WHYS:
          mv.tone("cancel")
      elif act == "expire":
        mv.tone("expired")
      return None
    except Exception:
      try:
        req.end(mv2.CANCEL, "error")
      except Exception:
        pass
      return None

  def _route_ahead_m(self):
    """Metres to the route's next maneuver (route_turn.ahead), or None without a usable route. Never raises."""
    try:
      a = self.route_turn.ahead() if self.route_turn is not None else None
      return None if not a else a.get("next_m")
    except Exception:
      return None

  def _start_change(self, carstate, v_ego, torque_applied, nudge_band):
    self.lane_change_state = LaneChangeState.laneChangeStarting
    self.lane_change_timer = 0.0
    self.bsm_window.reset()
    if self.lane_change_direction == LaneChangeDirection.right:
      self._right_bs_seen = bool(carstate.rightBlindspot)
      cloudlog.event("canopy_right_change", phase="start", bs_right=bool(carstate.rightBlindspot),
                     bs_left=bool(carstate.leftBlindspot), mph=round(v_ego * CV.MS_TO_MPH), nudge=bool(torque_applied),
                     hold=self.hold_changes, surface=bool(nudge_band))

  def _announce(self):
    """lc_announce when it is on (no /data/canopy/lc_announce_off), else None: the old start, no pause."""
    try:
      return self.lc_announce if self.lc_announce is not None and self.lc_announce.enabled() else None
    except Exception:
      return None

  def _change_reason(self, side):
    """What the spoken line names: the lane-closure move, a held hold-to-merge, or a plain change."""
    try:
      cl = getattr(self, "closure", None)
      if cl is not None and cl.cur is not None and cl._ctx.get("move") == side and cl.phase in ("prompted", "tapped", "wait"):
        return "closure"
    except Exception:
      pass
    return "hold" if self.hold_changes else ("intent" if self._intent_go else "auto")

  @staticmethod
  def get_lane_change_direction(CS):
    return LaneChangeDirection.left if CS.leftBlinker else LaneChangeDirection.right

  def _read_hold_side(self):
    self._hold_read += 1
    if self._hold_read % HOLD_READ_FRAMES:
      return
    try:
      with open(HOLD_FILE) as f:
        self.hold_side = f.read(8).strip()
    except OSError:
      self.hold_side = ""

  def _hold_allows(self, direction) -> bool:
    return self.hold_side == "right" and direction == LaneChangeDirection.right and self.hold_changes < MAX_HOLD_CHANGES

  def _turn_target(self, side, gps):
    """(degrees the turn starting now goes round, source) for turn_finish: turn_geometry with the route's maneuver
    and Mark's habit exit heading from route_turn. Only reads what is already loaded; never raises."""
    try:
      if self.turn_geo is None or not gps or None in tuple(gps)[:3]:
        return None
      lat, lon, heading = (float(x) for x in tuple(gps)[:3])
      rt = self.route_turn
      route = rt.maneuver_turn() if rt is not None else None
      habit = rt.habit_exit(side) if rt is not None else None
      return self.turn_geo.target(lat, lon, heading, side, route=route, habit=habit)
    except Exception:
      return None

  def _hold_blinkers(self, left, right):
    for i, lit in enumerate((left, right)):
      self._blinker_hold[i] = BLINKER_HOLD_FRAMES if lit else max(0, self._blinker_hold[i] - 1)
    return self._blinker_hold[0] > 0, self._blinker_hold[1] > 0

  def update(self, carstate, lateral_active, lane_change_prob, left_edge_detected=False, right_edge_detected=False,
            lane_info=None, edges=None, gps=None, plan_xy=None, yaw_rate=None, far=None):
    carstate = _HeldBlinkers(carstate, *self._hold_blinkers(carstate.leftBlinker, carstate.rightBlinker))
    if self.blinker_intent and edges and lane_info:
      try:
        self.blinker_intent.observe(edges[0], edges[1], edges[2], edges[3],
                                    lane_info[0], lane_info[1], lane_info[2], lane_info[3])
      except Exception:
        pass
    self._read_hold_side()
    if self.merge_v2 is not None:
      self.merge_v2.observe_far(far)   # merge v2 zone: the far lane lines (never raises)
    self.alc.update_params()
    self.alc.bsm_ok = self.enable_bsm and carstate.canValid
    self.lane_turn_controller.update_params()
    v_ego = carstate.vEgo
    one_blinker = carstate.leftBlinker != carstate.rightBlinker
    below_lane_change_speed = v_ego < self.lane_change_speed_min
    nudge_band = v_ego < self.lane_change_auto_min
    self._since_brake = 0 if carstate.brakePressed else min(self._since_brake + 1, NUDGE_NO_BRAKE_FRAMES)

    # Lane turn controller update
    self.lane_turn_controller.update_lane_turn(blindspot_left=carstate.leftBlindspot, blindspot_right=carstate.rightBlindspot,
                                               left_blinker=carstate.leftBlinker, right_blinker=carstate.rightBlinker, v_ego=v_ego)
    self.lane_turn_direction = self.lane_turn_controller.get_turn_direction()

    if not lateral_active or self.lane_change_timer > LANE_CHANGE_TIME_MAX or self.alc.lane_change_set_timer == AutoLaneChangeMode.OFF:
      if self.lc_announce is not None:
        self.lc_announce.cancel("not_active", quiet=True)
      req = self._v2_req()
      if req is not None:
        if not req.settled:
          self._v2_end(req, mv2.CANCEL, "not_active")
        self.merge_v2.drop()
      self.lane_change_state = LaneChangeState.off
      self.lane_change_direction = LaneChangeDirection.none
      self.lane_change_timer = 0.0
      self._intent_go = False
    else:
      if self.lane_change_state == LaneChangeState.off:
        self.hold_changes = 0
        if self._v2_req() is not None:
          self.merge_v2.drop()
      if not (carstate.leftBlinker or carstate.rightBlinker):
        self._lc_wait_dark = False
      if self.lane_change_state == LaneChangeState.off and one_blinker and not self.prev_one_blinker and not below_lane_change_speed \
         and not self._lc_wait_dark:
        self.lane_change_state = LaneChangeState.preLaneChange
        self.lane_change_timer = 0.0
        # Initialize lane change direction to prevent UI alert flicker
        self.lane_change_direction = self.get_lane_change_direction(carstate)
        self._intent_go = False
        self._intent_frames = 0
        self._bsm_cancelled = False
        self._bsm_blocked = False
        self._lc_cancelled = False
        if self.lc_announce is not None:
          self.lc_announce.on_blinker()
        if self.merge_v2 is not None and not nudge_band:
          # Canopy merge v2 (step A): at 50 mph and up the signal is a held request (merge_v2.py); off = today's rule
          try:
            if self.merge_v2.enabled():
              side = "left" if carstate.leftBlinker else "right"
              self.merge_v2.ask(side, self._change_reason(side), round(v_ego * CV.MS_TO_MPH))
          except Exception:
            self.merge_v2.req = None
        if self.blinker_intent is not None and nudge_band:
          try:
            side = "left" if carstate.leftBlinker else "right"
            record = self.blinker_intent.on_blinker(side, v_ego * CV.MS_TO_MPH, *(gps if gps else ()))
            self._intent_go = bool(record["act"])
          except Exception:
            self._intent_go = False

      elif self.lane_change_state == LaneChangeState.preLaneChange and self._v2_req() is not None:
        # Canopy merge v2 (step A, 50 mph and up): the held request's frame; today's rule below does not run
        nudge = self._v2_pre_frame(self._v2_req(), carstate, v_ego, below_lane_change_speed, left_edge_detected,
                                   right_edge_detected, lane_info)
        if nudge is not None:
          self._start_change(carstate, v_ego, nudge, nudge_band)

      elif self.lane_change_state == LaneChangeState.preLaneChange:
        lc = self._announce()
        pausing = lc is not None and lc.phase in ("pause", "blocked")
        lc_side = lc.side if pausing else None
        if pausing:
          # Canopy: his blinker on the announced side. Dark at a tap's length is his tap ending: the change stands.
          # Dark otherwise, both lit, or the other side, is him turning it off.
          lit = carstate.leftBlinker if lc_side == "left" else carstate.rightBlinker
          other = carstate.rightBlinker if lc_side == "left" else carstate.leftBlinker
          if other:
            lc.cancel("opposite_blinker")
            self._lc_wait_dark = True   # the other side's signal is his "no", not a new change
          elif lc.blinker_frame(lit, self._intent_frames * DT_MDL) == "off":
            lc.cancel("blinker_off")
        carried = lc is not None and lc.tap_carried
        # Update lane change direction (held through a carried tap: the stalk is back, the change is not)
        if not carried:
          self.lane_change_direction = self.get_lane_change_direction(carstate)

        # Canopy: a hold that was allowed another change loses it the moment the route target is met
        if self.hold_changes and not self._hold_allows(self.lane_change_direction):
          self.alc.prev_lane_change = True

        torque_applied = carstate.steeringPressed and \
                         ((carstate.steeringTorque > 0 and self.lane_change_direction == LaneChangeDirection.left) or
                          (carstate.steeringTorque < 0 and self.lane_change_direction == LaneChangeDirection.right))

        blindspot_detected = self.lane_change_direction != LaneChangeDirection.none and \
                             side_occupied(self.lane_change_direction == LaneChangeDirection.left,
                                           carstate.leftBlindspot, carstate.rightBlindspot)
        if blindspot_detected and not self._bsm_blocked:
          cloudlog.event("canopy_bsm", phase="blocked", side="left" if self.lane_change_direction == LaneChangeDirection.left else "right",
                         mph=round(v_ego * CV.MS_TO_MPH), nudge=bool(torque_applied))
        self._bsm_blocked = bool(blindspot_detected)

        edge_detected = ((left_edge_detected and self.lane_change_direction == LaneChangeDirection.left) or
                         (right_edge_detected and self.lane_change_direction == LaneChangeDirection.right))

        self.alc.update_lane_change(blindspot_detected, edge_detected, carstate.brakePressed, torque_applied)


        nudge_ok = torque_applied and abs(carstate.steeringAngleDeg) < NUDGE_MAX_ANGLE_DEG and \
                   self._since_brake >= NUDGE_NO_BRAKE_FRAMES and carstate.aEgo > NUDGE_MIN_ACCEL
        self._intent_frames += 1
        intent_ok = self._intent_go and not blindspot_detected and \
                    (self._intent_frames >= INTENT_DELAY_FRAMES or lc is not None) and \
                    self._since_brake >= NUDGE_NO_BRAKE_FRAMES and carstate.aEgo > NUDGE_MIN_ACCEL
        his_nudge = (nudge_ok if nudge_band else torque_applied) and not self.alc.lane_change_blocked
        start_ok = (torque_applied or intent_ok or self.alc.auto_lane_change_allowed) and not self.alc.lane_change_blocked
        start = False
        if (not one_blinker and not carried) or below_lane_change_speed:
          if lc is not None and below_lane_change_speed:
            lc.cancel("speed", quiet=True)
          elif lc is not None:
            lc.reset()
          self.lane_change_state = LaneChangeState.off
          self.lane_change_direction = LaneChangeDirection.none
          self.lane_change_timer = 0.0
          self._intent_go = False
        elif self._lc_cancelled or (pausing and lc.phase == "cancel"):
          self._lc_cancelled = True  # he said stay: a fresh signal asks again
          self._intent_go = False
        elif pausing:
          # Canopy announce: the pause runs out (or he nudges it over) before any lateral move
          going_left = lc_side == "left"
          torque_against = carstate.steeringPressed and \
                           ((carstate.steeringTorque < 0) if going_left else (carstate.steeringTorque > 0))
          verdict = lc.step(DT_MDL, opposite=bool(carstate.rightBlinker if going_left else carstate.leftBlinker),
                            torque_against=torque_against, brake=carstate.brakePressed, nudge=his_nudge,
                            can_go=(intent_ok or (self.alc.auto_lane_change_allowed and not nudge_band)) and
                                   not self.alc.lane_change_blocked,
                            blindspot=blindspot_detected, mph=round(v_ego * CV.MS_TO_MPH))
          if verdict == GO:
            start = True
          elif verdict == CANCEL:
            self._lc_cancelled = True
            if self.blinker_intent is not None and self._intent_go:
              try:
                self.blinker_intent.on_cancel(lc.why, v_ego * CV.MS_TO_MPH)
              except Exception:
                pass
            self._intent_go = False
        elif nudge_band and not (nudge_ok or intent_ok):
          pass  # surface street: waits for his nudge; the blinker alone stays a turn
        elif self._bsm_cancelled:
          pass  # the blind spot cancelled one under this blinker: a fresh signal asks again
        elif start_ok:
          side = "left" if self.lane_change_direction == LaneChangeDirection.left else "right"
          if lc is None:
            start = True
          elif torque_applied:
            start = True   # he chose it with his nudge: no pause, the chime only
            lc.chime(side)
          else:
            lc.begin(side, self._change_reason(side), round(v_ego * CV.MS_TO_MPH))
        if start:
          self._start_change(carstate, v_ego, torque_applied, nudge_band)

      elif self.lane_change_state == LaneChangeState.laneChangeStarting:
        self.lane_change_timer += DT_MDL

        # Latched: once started, the signal going off does not cancel it, so a tap carries a full merge.
        # Cancel on driver torque against the change or the opposite signal (or hazards) at any point.
        # A blind spot on that side cancels only while the car is still clear of the line (bsm_abort.py) and
        # his hands are not steering it over. lateral_active loss and LANE_CHANGE_TIME_MAX still cancel at the top.
        going_left = self.lane_change_direction == LaneChangeDirection.left
        opposite_blinker = carstate.rightBlinker if going_left else carstate.leftBlinker
        torque_against = carstate.steeringPressed and \
                         ((carstate.steeringTorque < 0) if going_left else (carstate.steeringTorque > 0))
        hand_steer = carstate.steeringPressed and \
                     ((carstate.steeringTorque > 0) if going_left else (carstate.steeringTorque < 0))
        abortable = self.bsm_window.update(going_left, lane_info, self.lane_change_timer)
        blindspot_ahead = side_occupied(going_left, carstate.leftBlindspot, carstate.rightBlindspot) and \
                          abortable and not hand_steer
        if not going_left and carstate.rightBlindspot:
          self._right_bs_seen = True
        # Canopy merge v2 (step A): clear stays live through the move. Not clear before the line (the window above):
        # back to the lane with the cancel tone, the request over until he signals again. His brake there cancels it. Past the line
        # the change finishes. The blind spot latch below (_bsm_cancelled) is today's rule and does not run here.
        req = self._v2_req()
        v2 = req if (req is not None and req.phase == mv2.MOVING) else None
        v2_abort = v2_brake = False
        v2_why = None
        if v2 is not None:
          blindspot_ahead = False
          if abortable and not hand_steer:
            v2_why = self.merge_v2.clear_why(v2.side, carstate)
            v2_abort = v2_why is not None
            v2_brake = bool(carstate.brakePressed)

        slowed_to_turn = v_ego < LANE_CHANGE_ABORT_SPEED or (nudge_band and abs(carstate.steeringAngleDeg) > TURN_ANGLE_DEG)
        if opposite_blinker or torque_against or blindspot_ahead or slowed_to_turn or v2_abort or v2_brake:
          reason = "opposite_blinker" if opposite_blinker else \
                   "torque_against" if torque_against else "blindspot" if blindspot_ahead else \
                   "slowed_to_turn" if slowed_to_turn else "brake" if v2_brake else v2_why
          if self.closure is not None:
            try:
              self.closure.on_cancel("left" if going_left else "right", reason)
            except Exception:
              pass
          if self._intent_go and self.blinker_intent is not None:
            try:
              self.blinker_intent.on_cancel(reason, v_ego * CV.MS_TO_MPH)
            except Exception:
              pass
            self._intent_go = False
          if not going_left:
            cloudlog.event("canopy_right_change", phase="cancel", bs_seen=self._right_bs_seen, opposite_blinker=bool(opposite_blinker),
                           torque_against=bool(torque_against), slowed=bool(slowed_to_turn), t=round(self.lane_change_timer, 2))
          if blindspot_ahead and not (opposite_blinker or torque_against or slowed_to_turn):
            # Back to the lane, then wait under the blinker with the blocked warning; never restart on it
            cloudlog.event("canopy_bsm", phase="cancel", side="left" if going_left else "right", t=round(self.lane_change_timer, 2),
                           gap=self.bsm_window.last_gap)
            self._bsm_cancelled = True
            self._bsm_blocked = True
            self.lane_change_state = LaneChangeState.preLaneChange
          elif v2 is not None and v2_abort and not (opposite_blinker or torque_against or slowed_to_turn or v2_brake):
            # merge v2: back to the lane with the cancel tone, and that ends the request: a fresh signal asks again, so it never
            # swings back and forth (Mark, Dec 19)
            try:
              v2.aborted(v2_why)
              self._v2_end(v2, mv2.CANCEL, v2_why)
              self.merge_v2.tone("cancel")
              cloudlog.event("canopy_merge_v2", action="abort", side=v2.side, why=v2_why, t=round(self.lane_change_timer, 2),
                             gap=self.bsm_window.last_gap, mph=round(v_ego * CV.MS_TO_MPH))
            except Exception:
              pass
            self.lane_change_state = LaneChangeState.preLaneChange
          else:
            if v2 is not None:
              self._v2_end(v2, mv2.CANCEL, reason, tone="cancel")
            self.lane_change_state = LaneChangeState.off
            self.lane_change_direction = LaneChangeDirection.none
          self.lane_change_timer = 0.0

        elif lane_change_prob < 0.02 and self.lane_change_timer >= LANE_CHANGE_START_TIME:
          self._intent_go = False
          if v2 is not None:
            self._v2_end(v2, mv2.DONE, None)
          if self.closure is not None:
            try:
              self.closure.on_done("left" if going_left else "right")
            except Exception:
              pass
          if not going_left:
            cloudlog.event("canopy_right_change", phase="done", bs_seen=self._right_bs_seen, t=round(self.lane_change_timer, 2))
          self.lane_change_timer = 0.0
          self.hold_changes += 1
          if one_blinker:
            self.lane_change_state = LaneChangeState.preLaneChange
            self.lane_change_direction = self.get_lane_change_direction(carstate)
            if self._hold_allows(self.lane_change_direction):
              # Canopy: still short of the route's exit lane, blinker held: allow one more, after a settle
              self.alc.prev_lane_change = False
              self.alc.lane_change_wait_timer = -HOLD_SETTLE_TIME
              if v2 is not None:
                try:   # merge v2: the hold's next change is a fresh request (zone and clear, tone, beat)
                  self.merge_v2.ask("right", "hold", round(v_ego * CV.MS_TO_MPH))
                except Exception:
                  self.merge_v2.req = None
          else:
            self.lane_change_state = LaneChangeState.off
            self.lane_change_direction = LaneChangeDirection.none

    self.prev_one_blinker = one_blinker and lateral_active

    route = None
    if self.route_turn is not None:
      changing = self.lane_change_state in (LaneChangeState.laneChangeStarting, LaneChangeState.laneChangeFinishing)
      try:
        route = self.route_turn.update(carstate, gps, v_ego, changing, plan_xy=plan_xy)
      except Exception:
        route = None  # Canopy: a route_turn fault never takes the frame down; the model drives on without the lean
    if self.closure is not None:
      # Canopy closure move: after route_turn, so it reads this frame's place on the route. Once it has moved the
      # car off a closed lane, no Canopy lean goes back toward that side until the closure is passed.
      try:
        changing = None
        if self.lane_change_state in (LaneChangeState.laneChangeStarting, LaneChangeState.laneChangeFinishing):
          changing = "left" if self.lane_change_direction == LaneChangeDirection.left else "right"
        self.lane_pos.observe(edges, far)
        self.closure.update(carstate, lateral_active, v_ego, self.route_turn, self.lane_pos, changing,
                            auto_min=self.lane_change_auto_min)
        if self.closure.veto_side is not None and route == ("keepLeft" if self.closure.veto_side == "left" else "keepRight"):
          route = None
      except Exception:
        pass
    if self.lane_turn_direction != TurnDirection.none:
      self.desire = TURN_DESIRES[self.lane_turn_direction]
    else:
      self.desire = log.Desire.none
      if self.lane_change_state == LaneChangeState.laneChangeStarting:
        if self.lane_change_direction == LaneChangeDirection.left:
          self.desire = log.Desire.laneChangeLeft
        elif self.lane_change_direction == LaneChangeDirection.right:
          self.desire = log.Desire.laneChangeRight
      elif route is not None:
        self.desire = ROUTE_DESIRES[route]

    # Canopy turn finish: a turn desire (blinker lane turn, route or habit lean) ends when the car has come around,
    # not when the Leaf's slow-cancelling blinker finally goes off (Dec 9: held too long, into the opposite lane).
    # How far round is the turn's own (turn_geometry), asked once as the turn starts; tiles load off this thread.
    try:
      if self.turn_geo is not None and gps and None not in tuple(gps)[:2]:
        self.turn_geo.request(float(gps[0]), float(gps[1]))
    except Exception:
      pass
    try:
      side = 1 if self.desire == log.Desire.turnLeft else (-1 if self.desire == log.Desire.turnRight else 0)
      any_source = bool(carstate.leftBlinker or carstate.rightBlinker) or \
        self.lane_turn_direction != TurnDirection.none or route in ("turnLeft", "turnRight")
      if self.turn_finish.update(side, yaw_rate, any_source, target=lambda s: self._turn_target(s, gps),
                                 v_ego=v_ego) and side != 0:
        self.desire = log.Desire.none
        self.lane_turn_direction = TurnDirection.none
    except Exception:
      pass
    # Canopy Boost: tell card where this turn is (entry, exit, unwinding, return, done); nothing written on a straight
    try:
      if self.turn_phase is not None:
        ep, side, phase, target, source, heading, why = self.turn_finish.report()
        self.turn_phase.publish(ep, side, phase, target, source, heading,
                                self.desire in (log.Desire.turnLeft, log.Desire.turnRight), why)
    except Exception:
      pass

    if self.lc_announce is not None:
      try:
        self.lc_announce.tick()
      except Exception:
        pass
    if self.merge_v2 is not None:
      try:   # merge v2: the record for Nav (/hud "merge"), 4 Hz
        changing = None
        if self.lane_change_state in (LaneChangeState.laneChangeStarting, LaneChangeState.laneChangeFinishing):
          changing = "left" if self.lane_change_direction == LaneChangeDirection.left else "right"
        self.merge_v2.publish(carstate, changing)
      except Exception:
        pass
    self.alc.update_state()
