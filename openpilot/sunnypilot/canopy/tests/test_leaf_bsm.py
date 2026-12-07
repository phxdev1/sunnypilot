"""Dec 7: which rear radar is which side is disputed (0x3F0 right by blinker evidence, left by lane position evidence).
Until that is settled a lane change is clear only when BOTH radars are clear."""
from openpilot.sunnypilot.canopy import leaf_bsm as b

MS = 1_000_000


def feed(bs, t_ms, f0, f3):
  bs.update([(t_ms * MS, [(b.RIGHT_ADDR, bytes([f0]), 0), (b.LEFT_ADDR, bytes([f3]), 0)])])


def test_per_side_is_off_while_the_sides_are_disputed():
  assert b.PER_SIDE is False


def test_either_radar_blocks_both_sides():
  for f0, f3 in ((0x01, 0x00), (0x00, 0x01), (0x0C, 0x00), (0x00, 0x0C)):
    bs = b.LeafBlindspot()
    feed(bs, 1000, f0, f3)
    assert bs.sides() == (True, True)


def test_both_clear_is_clear_and_the_heartbeat_bit_is_not_an_object():
  bs = b.LeafBlindspot()
  feed(bs, 1000, 0x80, 0x80)
  assert bs.sides() == (False, False)


def test_a_cleared_radar_holds_both_sides_for_the_hold_time():
  bs = b.LeafBlindspot()
  feed(bs, 1000, 0x01, 0x00)
  feed(bs, 1200, 0x00, 0x00)
  assert bs.sides() == (True, True)
  feed(bs, 1200 + b.HOLD_NS // MS + 50, 0x00, 0x00)
  assert bs.sides() == (False, False)


def test_unknown_is_occupied():
  assert b.LeafBlindspot().sides() == (True, True)


def test_per_side_reads_each_radar_when_turned_on(monkeypatch):
  monkeypatch.setattr(b, "PER_SIDE", True)
  bs = b.LeafBlindspot()
  feed(bs, 1000, 0x01, 0x00)
  assert bs.sides() == (False, True)   # as the file assigns them today: 0x3F0 is the right radar
