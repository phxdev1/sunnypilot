"""Canopy: how long a started lane change can still be cancelled by the blind spot (Mark, Dec 19: a car in the
blind spot blocks the change, not just warns).

The window is the first part of the change, while the model still puts the car clear of the line it is heading
for. It closes, and stays closed for that change, once:
  - the target line is nearer the car's centre than LINE_GAP_M (the Leaf is 1.77 m wide, so its tyre is at the paint), or
  - the target line jumps outward by more than RELABEL_JUMP_M in one frame (the model has relabelled its lines:
    the car is over), or
  - the change has run CAP_S, or NO_LINE_S without the model seeing the target line at LINE_PROB_MIN.

Past the line the side radar is watching the lane beyond the target, so a car there must not pull the car back.

Recorded drives (504 changes, Dec 19): the target line starts ~1.7 m away and the model relabels it at a gap of
0.7 to 1.1 m, about 3 s in."""

# Dec 29: the sides are settled, 0x3F0 = left and 0x3F3 = right (as leaf_bsm.py reads them), so only
# the blind spot on the change's own side counts. Proof on recorded drives (/opt/scratch/leaf-sim/radar-side): when the
# car moves sideways, tracked cars move the other way in the radar frame (slope -0.99, 95% -1.18 to -0.81, 39 routes),
# so radar y + is left, and 0x3F0's cars are at y + (93%), 0x3F3's at y - (84%). True puts back the Dec 19 rule: a car
# on EITHER side blocks.
BSM_EITHER_SIDE = False

LINE_GAP_M = 0.9
RELABEL_JUMP_M = 1.0
LINE_PROB_MIN = 0.3
NO_LINE_S = 1.5
CAP_S = 3.0


def side_occupied(going_left: bool, left_bs: bool, right_bs: bool) -> bool:
  """The blind spot that counts for a change toward going_left's side (both sides while BSM_EITHER_SIDE)."""
  if BSM_EITHER_SIDE:
    return bool(left_bs or right_bs)
  return bool(left_bs if going_left else right_bs)


class BsmAbortWindow:
  def __init__(self):
    self.reset()

  def reset(self):
    self.closed = False
    self.last_gap = None
    self.line_seen = False

  def update(self, going_left: bool, lane_info, timer: float) -> bool:
    """Call every frame of laneChangeStarting. lane_info = (left y, right y, left prob, right prob) of the model's
    two nearest lines, y positive to the right. True while a blind spot may still cancel the change."""
    if self.closed:
      return False
    gap = None
    try:
      if lane_info is not None:
        ly, ry, lp, rp = (float(x) for x in lane_info)
        y, p = (ly, lp) if going_left else (ry, rp)
        if p >= LINE_PROB_MIN:
          gap = -y if going_left else y
    except (TypeError, ValueError):
      gap = None
    if gap is not None:
      self.line_seen = True
      if gap < LINE_GAP_M or (self.last_gap is not None and gap > self.last_gap + RELABEL_JUMP_M):
        self.closed = True
      self.last_gap = gap
    if timer >= CAP_S or (not self.line_seen and timer >= NO_LINE_S):
      self.closed = True
    return not self.closed
