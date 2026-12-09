"""Canopy turn finish: end a turn desire once the car has actually come around.

Dec 9 (Mark): "We start the turn perfectly, but then we hold the turn too long and we end up in the opposite
lane." sunnypilot's lane turn keeps turnLeft/turnRight on while the blinker is on, and the Leaf's blinker only
self-cancels when the wheel unwinds, which sunnypilot does slowly while it is the one steering. So the model is
still told "turn" after the corner and keeps bending into the other lane. The route and habit leans hand the
model the same desire, so the same problem applies to them.

This watches the car's own rotation while any turn desire is on (the model's yaw-rate estimate, integrated) and
ends the desire when the turn is done:
  - the car has rotated DONE_DEG toward the turn, or
  - it has rotated at least UNWIND_MIN_DEG and the yaw rate has fallen below UNWIND_FRAC of its peak (the corner
    is over and the car is straightening), or
  - the episode has run MAX_S.
Once finished it holds the desire off until every turn source has let go (both blinkers off and no route or habit
lean), so a still-flashing blinker cannot put it back on. It never adds a desire; it only removes one.
"""
import math

DONE_DEG = 75.0
UNWIND_MIN_DEG = 40.0
UNWIND_FRAC = 0.35
MAX_S = 12.0
MIN_PEAK_DEG_S = 6.0     # under this peak yaw rate the car is not really turning yet: no unwind call


class TurnFinish:
  def __init__(self, dt: float):
    self.dt = dt
    self.side = 0          # +1 left, -1 right, 0 idle
    self.heading = 0.0     # degrees rotated toward the turn this episode
    self.peak = 0.0        # peak yaw rate toward the turn, deg/s
    self.t = 0.0
    self.finished = False
    self.why = None

  def _reset(self):
    self.side, self.heading, self.peak, self.t = 0, 0.0, 0.0, 0.0
    self.finished, self.why = False, None

  def update(self, side: int, yaw_rate: float | None, any_source: bool) -> bool:
    """side: +1 when the desire this frame would be a left turn, -1 right, 0 none.
    yaw_rate: rad/s, left positive (None when unknown: nothing is judged that frame).
    any_source: some turn source (a blinker, the route or habit lean) still asks for a turn.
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
      self._reset()
      self.side = side
    self.t += self.dt
    if yaw_rate is not None and math.isfinite(yaw_rate):
      toward = math.degrees(yaw_rate) * self.side
      self.heading += toward * self.dt
      self.peak = max(self.peak, toward)
      if self.heading >= DONE_DEG:
        self.why = "done"
      elif self.heading >= UNWIND_MIN_DEG and self.peak >= MIN_PEAK_DEG_S and toward < UNWIND_FRAC * self.peak:
        self.why = "unwinding"
    if self.why is None and self.t >= MAX_S:
      self.why = "timeout"
    if self.why is not None:
      self.finished = True
      return True
    return False
