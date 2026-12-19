"""Blind spot sides (Dec 7). Settled from lane-change geometry and the blinker read: 0x3F0 is the RIGHT rear radar,
0x3F3 the LEFT. PER_SIDE reads each side from its own radar; with it off, either radar occupies both sides."""
from openpilot.sunnypilot.canopy import leaf_bsm as b

MS = 1_000_000


def feed(bs, t_ms, f0, f3):
  bs.update([(t_ms * MS, [(b.RIGHT_ADDR, bytes([f0]), 0), (b.LEFT_ADDR, bytes([f3]), 0)])])


def test_sides_are_settled_and_read_per_side():
  assert b.PER_SIDE is True
  assert (b.LEFT_ADDR, b.RIGHT_ADDR) == (0x3F0, 0x3F3)  # sensor-audit 7: road edges


def test_each_radar_occupies_only_its_own_side():
  bs = b.LeafBlindspot()
  feed(bs, 1000, 0x01, 0x00)
  assert bs.sides() == (False, True)    # a car on the right
  bs = b.LeafBlindspot()
  feed(bs, 1000, 0x00, 0x0C)
  assert bs.sides() == (True, False)    # an object present on the left, before the warning


def test_both_clear_is_clear_and_the_heartbeat_bit_is_not_an_object():
  bs = b.LeafBlindspot()
  feed(bs, 1000, 0x80, 0x80)
  assert bs.sides() == (False, False)


def test_a_cleared_radar_holds_its_side_for_the_hold_time():
  bs = b.LeafBlindspot()
  feed(bs, 1000, 0x01, 0x00)
  feed(bs, 1200, 0x00, 0x00)
  assert bs.sides() == (False, True)
  feed(bs, 1200 + b.HOLD_NS // MS + 50, 0x00, 0x00)
  assert bs.sides() == (False, False)


def test_unknown_is_occupied():
  assert b.LeafBlindspot().sides() == (True, True)


def test_fail_safe_mode_blocks_both_sides(monkeypatch):
  monkeypatch.setattr(b, "PER_SIDE", False)
  bs = b.LeafBlindspot()
  feed(bs, 1000, 0x01, 0x00)
  assert bs.sides() == (True, True)
