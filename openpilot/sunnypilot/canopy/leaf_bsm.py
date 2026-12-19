"""Canopy: Leaf blind spot, read off the car bus (bus 0).

Two rear corner radars, each with its own 20 Hz status frame (decoded from 54 of Mark's
drives, Dec 7):
    0x3F0 = LEFT radar,  0x3F3 = RIGHT radar (Dec 19, road edges; the Dec 7 blinker read below had them swapped).
Same byte0 layout on each frame:
    bit0      = warning (object in the blind zone, actively alerting)
    bits 2,3  = object present (set together; also set just before / without the warn bit)
    bit7      = inDrive heartbeat, not an object (ignored)
So "object on this side" = byte0 & 0x0D (warn or present).

Validated against the turn signals over all frames with a single blinker on:
    0x3F0 present: 3.5% under RIGHT blinker, 0.0% under left  -> right radar
    0x3F3 present: 2.5% under LEFT  blinker, 0.1% under right -> left radar
The previous read used only 0x3F0, so it could not tell the sides apart and was blind to
the ~2.9% of frames that had a left object with no 0x3F0 warn. Each side now reads its own
radar, so the two are independent and both can be occupied at once.

A side is held occupied for HOLD_NS after its own bus bit clears: on Nov 25 (route 12,
t=1644) the bit cleared 0.25 s before a right change began while the car was still there,
and Mark had to pull back. The mirror lamp outlasts the bus bit, so the read does too.
Unknown (stale, or no frame seen yet) counts as occupied, fail-safe.
"""
LEFT_ADDR, RIGHT_ADDR = 0x3F0, 0x3F3  # Dec 19: road edges settle it, a curb on the left silences 0x3F0 (sensor-audit 7)
OBJ_MASK = 0x0D  # bit0 warn | bits 2,3 present
STALE_NS = 300_000_000  # six missed 20 Hz frames
HOLD_NS = 1_500_000_000  # keep a side occupied this long after its bit clears
# Dec 7: sides settled by lane-change geometry (bsm_geometry). Using openpilot's own lane-change markers
# (desireState, which excludes intersection turns), the LEFT radar leads on left changes (0x3F3 present 89%
# vs 0x3F0 67%) and the RIGHT radar leads on right changes (0x3F0 78% vs 0x3F3 59%), both agreeing with the
# blinker read: 0x3F0 = right, 0x3F3 = left. Per-side is on. Airtight proof is still a controlled capture.
PER_SIDE = True


class LeafBlindspot:
  def __init__(self):
    self.t_now = 0
    self._on = {LEFT_ADDR: False, RIGHT_ADDR: False}      # raw bus bit, right now
    self._t_seen = {LEFT_ADDR: None, RIGHT_ADDR: None}     # last frame seen for this radar
    self._t_last_on = {LEFT_ADDR: None, RIGHT_ADDR: None}  # last time its bit was set

  def update(self, can_list) -> None:
    for nanos, frames in can_list:
      self.t_now = max(self.t_now, nanos)
      for addr, dat, src in frames:
        if src != 0 or addr not in self._on or len(dat) < 1:
          continue
        on = bool(dat[0] & OBJ_MASK)
        self._on[addr] = on
        self._t_seen[addr] = nanos
        if on:
          self._t_last_on[addr] = nanos

  def _occupied(self, addr) -> bool:
    seen = self._t_seen[addr]
    if seen is None or self.t_now - seen > STALE_NS:
      return True  # unknown -> occupied (fail-safe)
    if self._on[addr]:
      return True
    last = self._t_last_on[addr]
    return last is not None and self.t_now - last < HOLD_NS

  def sides(self) -> tuple[bool, bool]:
    """(left_occupied, right_occupied). While PER_SIDE is off, either radar occupies both sides."""
    left, right = self._occupied(LEFT_ADDR), self._occupied(RIGHT_ADDR)
    if not PER_SIDE:
      return (left or right), (left or right)
    return left, right
