import math

from openpilot.sunnypilot.canopy import turn_finish as tf
from openpilot.sunnypilot.canopy.turn_finish import TurnFinish

DT = 0.05


def drive(f, side, yaw_deg_s, seconds, any_source=True):
  """Run the finisher for `seconds` at a steady yaw rate; returns the first time it suppressed, or None."""
  t = 0.0
  while t < seconds:
    t += DT
    if f.update(side, math.radians(yaw_deg_s), any_source):
      return t
  return None


def test_a_right_turn_ends_when_the_car_has_come_around():
  """Mark, Dec 9: started perfectly, held too long, ended up in the opposite lane."""
  f = TurnFinish(DT)
  t = drive(f, -1, -25.0, 10.0)           # 25 deg/s to the right: 75 deg in 3 s
  assert t is not None and abs(t - tf.DONE_DEG / 25.0) < 0.2 and f.why == "done"


def test_a_left_turn_is_tracked_the_same_way():
  f = TurnFinish(DT)
  assert drive(f, 1, 30.0, 10.0) is not None and f.why == "done"


def test_turning_the_other_way_never_counts_toward_done():
  f = TurnFinish(DT)
  assert drive(f, 1, -30.0, 5.0) is None    # rotating right while the desire says left: no false finish


def test_it_lets_go_as_the_turn_unwinds():
  f = TurnFinish(DT)
  assert drive(f, -1, -30.0, 1.6) is None   # 48 deg in, still turning hard
  t = drive(f, -1, -6.0, 2.0)               # straightening: under 35% of the 30 deg/s peak
  assert t is not None and f.why == "unwinding"


def test_a_slow_start_is_not_an_unwind():
  f = TurnFinish(DT)
  assert drive(f, 1, 3.0, 5.0) is None      # creeping into a turn, peak too low to call an unwind


def test_it_times_out():
  f = TurnFinish(DT)
  assert drive(f, 1, 0.0, tf.MAX_S + 1.0) is not None and f.why == "timeout"


def test_it_stays_off_until_every_source_lets_go_then_rearms():
  f = TurnFinish(DT)
  drive(f, -1, -30.0, 5.0)
  assert f.finished
  assert f.update(-1, math.radians(-2.0), True) is True     # blinker still flashing: stays off
  assert f.update(0, 0.0, False) is False and not f.finished  # blinker off: re-armed
  assert drive(f, -1, -30.0, 5.0) is not None                 # the next turn is judged fresh


def test_no_yaw_reading_judges_nothing_but_still_times_out():
  f = TurnFinish(DT)
  for _ in range(int(2.0 / DT)):
    assert f.update(1, None, True) is False
  assert drive(f, 1, float("nan"), tf.MAX_S) is not None and f.why == "timeout"
