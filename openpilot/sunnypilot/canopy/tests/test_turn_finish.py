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


def test_it_times_out_max_s_after_the_turn_starts():
  f = TurnFinish(DT)
  t = drive(f, 1, 2.0, 30.0)                # 2 deg/s: START_DEG at 5 s, then MAX_S of turning without coming round
  assert t is not None and f.why == "timeout"
  assert abs(t - (tf.START_DEG / 2.0 + tf.MAX_S)) < 0.2 and abs(f.t - tf.MAX_S) < 0.1


def test_waiting_at_a_red_light_never_times_out():
  """Route 59, 316-328 s: 11.6 s stopped with the blinker on timed the turn out, then the turn ran with no desire."""
  f = TurnFinish(DT)
  for _ in range(int(60.0 / DT)):
    assert f.update(-1, 0.0, True, v_ego=0.0) is False
  assert f.phase == "entry" and f.t == 0.0 and f.approach_t == 0.0


def test_moving_without_turning_lets_go_after_the_approach_backstop():
  f = TurnFinish(DT)
  t = None
  for i in range(int(30.0 / DT)):
    if f.update(1, 0.0, True, v_ego=5.0):
      t = (i + 1) * DT
      break
  assert t is not None and f.why == "timeout" and abs(t - tf.APPROACH_MAX_S) < 0.1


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
  assert drive(f, 1, float("nan"), tf.APPROACH_MAX_S) is not None and f.why == "timeout"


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
  assert abs(tf.limits(150.0, "route")[2] - tf.MAX_S * 150.0 / 90.0) < 1e-9
  assert tf.limits(170.0, "route")[2] == tf.MAX_MAX_S
  f = TurnFinish(DT)
  assert drive_target(f, 1, 2.0, 30.0, (150.0, "map")) is not None and f.why == "timeout"
  assert abs(f.t - tf.MAX_S * 150.0 / 90.0) < 0.1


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


# ---- Boost's view: the turn's phase ----

def test_phase_entry_until_60_percent_of_the_target_then_exit_then_done():
  f = TurnFinish(DT)
  phases = []
  for _ in range(int(6.0 / DT)):
    f.update(1, math.radians(20.0), True, target=lambda s: (90.0, "map"))
    phases.append((round(f.heading, 1), f.phase))
  first_exit = next(h for h, p in phases if p == "exit")
  assert all(p == "entry" for h, p in phases if h < tf.ENTRY_FRAC * 90.0 - 0.01)
  assert abs(first_exit - tf.ENTRY_FRAC * 90.0) < 1.5
  assert phases[-1][1] == "done"


def test_phase_unwinding_before_60_percent_ends_entry_for_good():
  f = TurnFinish(DT)
  drive_target(f, 1, 30.0, 1.0, (120.0, "map"))       # 30 deg in, peak 30 deg/s
  assert f.phase == "entry"
  drive_target(f, 1, 5.0, 0.2, (120.0, "map"))        # easing off under 35% of the peak
  assert f.phase == "unwinding"
  drive_target(f, 1, 30.0, 0.5, (120.0, "map"))       # back on it: still not entry
  assert f.phase == "unwinding"


def test_phase_none_without_a_desire_and_episode_counts_turns():
  f = TurnFinish(DT)
  assert f.phase == "none" and f.episode == 0
  f.update(1, 0.0, True)
  assert f.phase == "entry" and f.episode == 1
  f.update(0, 0.0, False)
  assert f.phase == "none"
  f.update(-1, 0.0, True)
  assert f.episode == 2


def test_model_yaw_is_flipped_to_left_positive():
  assert tf.model_yaw_left(0.4) == -0.4      # the model's right turn
  assert tf.model_yaw_left(-0.2) == 0.2
  assert tf.model_yaw_left(float("nan")) is None and tf.model_yaw_left(None) is None


# ---- the return: Boost may help the wheel back for RETURN_S ----

def test_return_from_unwinding_lasts_return_s_after_the_desire_ends():
  f = TurnFinish(DT)
  drive_target(f, 1, 30.0, 1.0, (120.0, "map"))
  assert f.report()[2] == "entry"
  drive_target(f, 1, 5.0, 0.1, (120.0, "map"))        # unwinding: the return begins
  ep, side, ph, target, source, _, why = f.report()
  assert (ep, side, ph, target, source, why) == (1, 1, "return", 120.0, "map", "unwinding")
  t = 0.1
  f.update(0, 0.0, False)                              # the desire ends: the turn resets, the return goes on
  assert f.phase == "none" and f.report()[2] == "return"
  while f.report()[2] == "return":
    f.update(0, 0.0, False)
    t += DT
  assert abs(t - tf.RETURN_S) <= DT + 1e-9 and f.report()[:3] == (1, 0, "none")


def test_return_begins_when_the_desire_ends_or_the_turn_finishes():
  f = TurnFinish(DT)
  drive_target(f, -1, -20.0, 1.0, (90.0, "route"))
  f.update(0, 0.0, False)                              # blinker off before any unwinding
  assert f.report()[2] == "return" and f.report()[1] == -1 and f.report()[6] == "desire_off"
  f = TurnFinish(DT)
  drive_target(f, 1, 25.0, 4.0, (90.0, "map"))         # comes around: done
  assert f.finished and f.report()[2] == "return" and f.report()[6] == "done"


def test_a_new_turn_ends_the_return():
  f = TurnFinish(DT)
  drive_target(f, 1, 30.0, 1.0, (90.0, "map"))
  f.update(0, 0.0, False)
  assert f.report()[2] == "return"
  f.update(-1, 0.0, True)
  assert f.report()[:3] == (2, -1, "entry")


def test_no_return_without_a_turn():
  f = TurnFinish(DT)
  for _ in range(10):
    f.update(0, 0.0, False)
  assert f.report()[2] == "none"
