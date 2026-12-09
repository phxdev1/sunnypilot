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
MAX_S = 12.0
MIN_PEAK_DEG_S = 6.0     # under this peak yaw rate the car is not really turning yet: no unwind call
DEFAULT_TARGET_DEG = 90.0
FINISH_MARGIN_DEG = 8.0
UNWIND_TARGET_FRAC = 0.7
MIN_MAX_S, MAX_MAX_S = 8.0, 20.0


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
    self.t = 0.0
    self.finished = False
    self.why = None
    self.target, self.source = DEFAULT_TARGET_DEG, "default"
    self.done_deg, self.unwind_deg, self.max_s = DONE_DEG, UNWIND_MIN_DEG, MAX_S

  def _reset(self):
    self.side, self.heading, self.peak, self.t = 0, 0.0, 0.0, 0.0
    self.finished, self.why = False, None
    self.target, self.source = DEFAULT_TARGET_DEG, "default"
    self.done_deg, self.unwind_deg, self.max_s = DONE_DEG, UNWIND_MIN_DEG, MAX_S

  def _start(self, side, target):
    self._reset()
    self.side = side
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
                         "side": "left" if self.side > 0 else "right", "t": round(self.t, 2)}, True)
    except Exception:
      pass

  def update(self, side: int, yaw_rate: float | None, any_source: bool, target=None) -> bool:
    """side: +1 when the desire this frame would be a left turn, -1 right, 0 none.
    yaw_rate: rad/s, left positive (None when unknown: nothing is judged that frame).
    any_source: some turn source (a blinker, the route or habit lean) still asks for a turn.
    target: called once as target(side) when an episode starts, -> (degrees of the turn, source); None, a fault
    or source "default" keeps the fixed numbers.
    Returns True when the turn desire must be suppressed this frame."""
    if self.finished:
      if not any_source:
        self._reset()
        return False
      return True
    if side == 0:
      self._reset()
      return False
    if side != self.side:
      self._start(side, target)
    self.t += self.dt
    if yaw_rate is not None and math.isfinite(yaw_rate):
      toward = math.degrees(yaw_rate) * self.side
      self.heading += toward * self.dt
      self.peak = max(self.peak, toward)
      if self.heading >= self.done_deg:
        self.why = "done"
      elif self.heading >= self.unwind_deg and self.peak >= MIN_PEAK_DEG_S and toward < UNWIND_FRAC * self.peak:
        self.why = "unwinding"
    if self.why is None and self.t >= self.max_s:
      self.why = "timeout"
    if self.why is not None:
      self.finished = True
      self._log()
      return True
    return False
