"""Canopy turn finish: end a turn desire once the car has actually come around.

Dec 9 (Mark): "We start the turn perfectly, but then we hold the turn too long and we end up in the opposite
lane." sunnypilot's lane turn keeps turnLeft/turnRight on while the blinker is on, and the Leaf's blinker only
self-cancels when the wheel unwinds, which sunnypilot does slowly while it is the one steering. So the model is
still told "turn" after the corner and keeps bending into the other lane. The route and habit leans hand the
model the same desire, so the same problem applies to them.

This watches the car's own rotation while any turn desire is on (the model's yaw-rate estimate, integrated) and
ends the desire when the turn is done. Dec 9 (Mark): "Not every turn is 90 degrees", so when an episode starts it
asks for the turn's own size (turn_geometry: the route, the map's exit road, his habit exit heading) and ends:
  - when the car has rotated target - FINISH_MARGIN_DEG toward the turn, or
  - when it has rotated at least UNWIND_TARGET_FRAC of the target and the yaw rate has fallen below UNWIND_FRAC
    of its peak (the corner is over and the car is straightening), or
  - after max_s, MAX_S at 90 deg scaled with the target (MIN_MAX_S..MAX_MAX_S).
With no known turn (source "default") it keeps the fixed numbers: DONE_DEG, UNWIND_MIN_DEG, MAX_S.
Each finish is logged (target, source, rotation) off the frame through route_turn_learn.background.
Once finished it holds the desire off until every turn source has let go (both blinkers off and no route or habit
lean), so a still-flashing blinker cannot put it back on. It never adds a desire; it only removes one.

Dec 10, route 59 (drives/diag/turn-aim-0059): every finish ever logged was a timeout, because modeld fed it the
model's yaw rate right-positive and every turn counted as rotating away. modeld now flips it. The cap clock also
counted a red light: 11.6 s waiting with the blinker on timed the turn out, and the turn itself then ran with no
desire. The clock now runs only while moving and only once the car has rotated START_DEG into the turn (intersection
turns took 2.3-4.3 s, the slowest creep 7.5 s, so MAX_S is 8 s at 90 deg); before that APPROACH_MAX_S of moving
is the backstop. A turn that reaches the cap ends its desire, so the model goes back to the lane, straight.

phase tells Boost (canopy/boost.py) where the turn is: "entry" from the start until ENTRY_FRAC of the target, the
first sign of unwinding, or the desire ending; then "exit", "unwinding" and "done". It never goes back to "entry"
in the same episode.

Dec 10 evening, route 5a (Mark: "we're oversteering ... the wheel doesn't return fast enough"): on the way out the
wheel was still further round than commanded by >5 deg in half the frames, so Boost helps the return too. From the
first sign of unwinding, or the moment the turn desire ends (finished, or its source let go), report() says "return"
for RETURN_S, even after the episode itself has been reset; Boost in card decides from the wheel whether it helps.
A new episode ends the return at once.
"""
import math

try:
  from openpilot.sunnypilot.canopy import route_turn_learn as _learn
  from openpilot.sunnypilot.canopy.decision_log import log_decision as _log_decision
except Exception:
  _learn = _log_decision = None

FEATURE = "turn_finish"
DONE_DEG = 75.0
UNWIND_MIN_DEG = 40.0
UNWIND_FRAC = 0.35
MAX_S = 8.0              # moving seconds after START_DEG, at 90 deg
START_DEG = 10.0         # the turn's clock starts once the car has rotated this far toward it
MOVING_MS = 1.0          # under this the car is waiting (a red light), not turning: no clock
APPROACH_MAX_S = 20.0    # moving with the desire on and still no rotation: let it go
ENTRY_FRAC = 0.6         # Boost's entry phase ends at this share of the target
MIN_PEAK_DEG_S = 6.0     # under this peak yaw rate the car is not really turning yet: no unwind call
DEFAULT_TARGET_DEG = 90.0
FINISH_MARGIN_DEG = 8.0
UNWIND_TARGET_FRAC = 0.7
MIN_MAX_S, MAX_MAX_S = 6.0, 14.0
RETURN_S = 4.0           # the return phase lasts at most this long per turn


def model_yaw_left(z):
  """modelV2.orientationRate.z (the model's z axis points down, so right turns are positive) as left-positive rad/s,
  or None when it is not a number."""
  try:
    z = float(z)
  except (TypeError, ValueError):
    return None
  return -z if math.isfinite(z) else None


def limits(target, source):
  """(done deg, unwind-from deg, max s) for a turn of target deg"""
  if source == "default" or target is None or not math.isfinite(target) or target <= 0.:
    return DONE_DEG, UNWIND_MIN_DEG, MAX_S
  return (target - FINISH_MARGIN_DEG, UNWIND_TARGET_FRAC * target,
          min(max(MAX_S * target / DEFAULT_TARGET_DEG, MIN_MAX_S), MAX_MAX_S))


class TurnFinish:
  def __init__(self, dt: float):
    self.dt = dt
    self.side = 0          # +1 left, -1 right, 0 idle
    self.heading = 0.0     # degrees rotated toward the turn this episode
    self.peak = 0.0        # peak yaw rate toward the turn, deg/s
    self.t = 0.0           # moving seconds since the car rotated START_DEG into the turn
    self.approach_t = 0.0  # moving seconds before that
    self.finished = False
    self.why = None
    self.target, self.source = DEFAULT_TARGET_DEG, "default"
    self.done_deg, self.unwind_deg, self.max_s = DONE_DEG, UNWIND_MIN_DEG, MAX_S
    self.episode = 0       # counts turn episodes, so a reader can tell one turn from the next
    self.phase = "none"
    self.ret = None        # the turn being returned from: (episode, side, target, source, heading, why)
    self.ret_t = 0.0
    self.ret_ep = 0        # the last episode a return began for: one per turn

  def _reset(self):
    self.side, self.heading, self.peak, self.t, self.approach_t = 0, 0.0, 0.0, 0.0, 0.0
    self.finished, self.why = False, None
    self.phase = "none"
    self.target, self.source = DEFAULT_TARGET_DEG, "default"
    self.done_deg, self.unwind_deg, self.max_s = DONE_DEG, UNWIND_MIN_DEG, MAX_S

  def _begin_return(self, why):
    if self.ret_ep == self.episode or self.side == 0:
      return
    self.ret = (self.episode, self.side, self.target, self.source, self.heading, why)
    self.ret_t, self.ret_ep = 0.0, self.episode

  def report(self):
    """(episode, side, phase, target, source, heading, why) for turn_phase: the return while it lasts, else the turn."""
    if self.ret is not None:
      ep, side, target, source, heading, why = self.ret
      return ep, side, "return", target, source, heading, why
    return self.episode, self.side, self.phase, self.target, self.source, self.heading, self.why

  def _start(self, side, target):
    self._reset()
    self.ret = None
    self.side = side
    self.episode += 1
    self.phase = "entry"
    if target is not None:
      try:
        deg, source = target(side)
        deg = float(deg)
        if source != "default" and math.isfinite(deg) and deg > 0.:
          self.target, self.source = deg, str(source)
      except Exception:
        pass
    self.done_deg, self.unwind_deg, self.max_s = limits(self.target, self.source)

  def _log(self):
    if _learn is None or _log_decision is None:
      return
    try:
      _learn.background(_log_decision, FEATURE, self.why, 1.0,
                        {"target": round(self.target, 1), "source": self.source, "rot": round(self.heading, 1),
                         "side": "left" if self.side > 0 else "right", "t": round(self.t, 2),
                         "approach_t": round(self.approach_t, 2)}, True)
    except Exception:
      pass

  def update(self, side: int, yaw_rate: float | None, any_source: bool, target=None, v_ego: float | None = None) -> bool:
    """side: +1 when the desire this frame would be a left turn, -1 right, 0 none.
    yaw_rate: rad/s, left positive (None when unknown: nothing is judged that frame).
    any_source: some turn source (a blinker, the route or habit lean) still asks for a turn.
    target: called once as target(side) when an episode starts, -> (degrees of the turn, source); None, a fault
    or source "default" keeps the fixed numbers.
    v_ego: m/s; the clocks only run while moving (None: always moving).
    Returns True when the turn desire must be suppressed this frame."""
    if self.ret is not None:
      self.ret_t += self.dt
      if self.ret_t >= RETURN_S:
        self.ret = None
    if self.finished:
      if not any_source:
        self._reset()
        return False
      return True
    if side == 0:
      self._begin_return("desire_off")
      self._reset()
      return False
    if side != self.side:
      self._start(side, target)
    moving = v_ego is None or not math.isfinite(v_ego) or v_ego >= MOVING_MS
    unwinding = False
    if yaw_rate is not None and math.isfinite(yaw_rate):
      toward = math.degrees(yaw_rate) * self.side
      self.heading += toward * self.dt
      self.peak = max(self.peak, toward)
      unwinding = self.peak >= MIN_PEAK_DEG_S and toward < UNWIND_FRAC * self.peak
      if self.heading >= self.done_deg:
        self.why = "done"
      elif self.heading >= self.unwind_deg and unwinding:
        self.why = "unwinding"
    if moving:
      if self.heading >= START_DEG:
        self.t += self.dt
      else:
        self.approach_t += self.dt
    if self.why is None and (self.t >= self.max_s or self.approach_t >= APPROACH_MAX_S):
      self.why = "timeout"
    if self.why is not None:
      self.finished = True
      self.phase = "done"
      self._begin_return(self.why)
      self._log()
      return True
    if self.phase == "entry" and (unwinding or self.heading >= ENTRY_FRAC * self.target):
      self.phase = "unwinding" if unwinding else "exit"
    elif self.phase == "exit" and unwinding:
      self.phase = "unwinding"
    if self.phase == "unwinding":
      self._begin_return("unwinding")
    return False
