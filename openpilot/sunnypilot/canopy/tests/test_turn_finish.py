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


# ---- the turn's own size (Mark, Dec 9: "Not every turn is 90 degrees") ----

def test_a_120_deg_map_turn_holds_past_75_and_ends_near_112():
  f = TurnFinish(DT)
  t = None
  for i in range(int(10.0 / DT)):
    if f.update(1, math.radians(25.0), True, target=lambda s: (120.0, "map")):
      t = (i + 1) * DT
      break
  assert t is not None and f.why == "done" and f.source == "map"
  assert t > tf.DONE_DEG / 25.0 + 0.5, "still on past the old 75 deg"
  assert abs(f.heading - 112.0) < 2.0


def test_a_45_deg_slip_ends_near_37():
  f = TurnFinish(DT)
  assert drive_target(f, -1, -20.0, 5.0, (45.0, "map")) is not None
  assert f.why == "done" and abs(f.heading - 37.0) < 1.5


def drive_target(f, side, yaw_deg_s, seconds, target):
  t = 0.0
  while t < seconds:
    t += DT
    if f.update(side, math.radians(yaw_deg_s), True, target=lambda s: target):
      return t
  return None


def test_unwind_ignored_before_70_percent_of_the_turn():
  f = TurnFinish(DT)
  assert drive_target(f, 1, 30.0, 2.0, (120.0, "map")) is None   # 60 deg in: under 84
  assert drive_target(f, 1, 6.0, 1.0, (120.0, "map")) is None     # easing off at 66 deg: not an unwind yet
  assert drive_target(f, 1, 30.0, 0.7, (120.0, "map")) is None    # back on it: 87 deg
  assert drive_target(f, 1, 6.0, 1.0, (120.0, "map")) is not None and f.why == "unwinding"


def test_max_s_scales_with_the_turn():
  assert tf.limits(90.0, "map")[2] == tf.MAX_S
  assert tf.limits(45.0, "map")[2] == tf.MIN_MAX_S
  assert tf.limits(150.0, "route")[2] == 20.0
  assert tf.limits(170.0, "route")[2] == tf.MAX_MAX_S
  f = TurnFinish(DT)
  assert drive_target(f, 1, 0.0, 30.0, (150.0, "map")) is not None and f.why == "timeout" and abs(f.t - 20.0) < 0.1


def test_default_source_keeps_todays_numbers():
  assert tf.limits(90.0, "default") == (tf.DONE_DEG, tf.UNWIND_MIN_DEG, tf.MAX_S)
  for target in ((90.0, "default"), None, (float("nan"), "map")):
    f = TurnFinish(DT)
    t = drive_target(f, -1, -25.0, 10.0, target)
    assert abs(t - tf.DONE_DEG / 25.0) < 0.2 and f.source == "default"


def test_a_failing_target_falls_back_to_the_default():
  def boom(side):
    raise RuntimeError("tiles")
  f = TurnFinish(DT)
  assert f.update(1, math.radians(25.0), True, target=boom) is False
  assert (f.target, f.source, f.done_deg) == (90.0, "default", tf.DONE_DEG)


def test_target_asked_once_per_episode():
  calls = []
  f = TurnFinish(DT)
  for _ in range(20):
    f.update(1, math.radians(5.0), True, target=lambda s: calls.append(s) or (100.0, "map"))
  assert calls == [1]
  f.update(-1, math.radians(-5.0), True, target=lambda s: calls.append(s) or (100.0, "map"))
  assert calls == [1, -1]


def test_finish_logged_off_the_frame(monkeypatch):
  queued = []
  monkeypatch.setattr(tf._learn, "background", lambda fn, *a: queued.append((fn, a)))
  f = TurnFinish(DT)
  drive_target(f, 1, 25.0, 10.0, (120.0, "map"))
  ((fn, (feature, why, conf, ctx, live)),) = queued
  assert fn is tf._log_decision and feature == "turn_finish" and why == "done" and live
  assert ctx["target"] == 120.0 and ctx["source"] == "map" and abs(ctx["rot"] - 112.0) < 2.0
