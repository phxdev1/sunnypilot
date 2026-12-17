"""Tests for canopy/boost.py: Boost is earned every frame, and anything in doubt is stock."""
import json

import pytest

from openpilot.sunnypilot.canopy import boost as bm
from openpilot.sunnypilot.canopy.boost import (Boost, CFG_PATH, LEGACY_CFG_PATH, LEVEL_MAX, LEVEL_MIN, MAX_MPH,
                                               MPH_TO_MS, expire_grant, level_to_nm, read_level, write_level)


class DummyTarget:
  LKAS_MAX_TORQUE = 1.0


class Clock:
  def __init__(self, t=1000.0):
    self.t = t

  def __call__(self):
    return self.t


class CS:
  def __init__(self, mph=8.0, a=0.0, pressed=False, torque=0.0, fault=False, angle=0.0):
    self.vEgo = self.vEgoRaw = mph * MPH_TO_MS
    self.aEgo = a
    self.steeringPressed = pressed
    self.steeringTorque = torque
    self.steerFaultTemporary = fault
    self.steeringAngleDeg = angle


def make(tmp_path, level="3", legacy=None):
  if level is not None:
    (tmp_path / "boost_level").write_text(level)
  if legacy is not None:
    (tmp_path / "assist_level").write_text(legacy)
  clock = Clock()
  target = DummyTarget()
  b = Boost(cfg_path=str(tmp_path / "boost_level"), legacy_cfg_path=str(tmp_path / "assist_level"),
            log_path=str(tmp_path / "boost.jsonl"), target=target, latch_path=str(tmp_path / "assist_latch"),
            phase_path=str(tmp_path / "turn_phase"), clock=clock)
  return b, clock, target


def phase(tmp_path, clock, phase="entry", source="map", target=90.0, side=1, desire=True, ep=1, age=0.0, heading=10.0,
          why=None):
  rec = {"t": clock.t - age, "ep": ep, "side": side, "phase": phase, "target": target, "source": source,
         "heading": heading, "desire": desire, "why": why}
  (tmp_path / "turn_phase").write_text(json.dumps(rec))


def frames(b, clock, cs, n=20, lat=True, refresh=None, cmd=None):
  out = None
  for _ in range(n):
    clock.t += 0.01
    if refresh:
      refresh()
    out = b.update(cs, lat, cmd)
    expire_grant(b, clock.t)
  return out


def boosted(tmp_path, **kw):
  """A Boost already granted at level 3 in a map turn's entry."""
  b, clock, target = make(tmp_path)
  def refresh():
    phase(tmp_path, clock, **kw)
  assert frames(b, clock, CS(), refresh=refresh) == 1.5 and target.LKAS_MAX_TORQUE == 1.5
  return b, clock, target, refresh


def events(tmp_path):
  return [json.loads(x) for x in (tmp_path / "boost.jsonl").read_text().splitlines()]


# ---- the happy path ----

def test_boost_only_in_a_known_turns_entry(tmp_path):
  b, clock, target, refresh = boosted(tmp_path)
  phase(tmp_path, clock, phase="exit")
  assert frames(b, clock, CS(), n=1) == 1.0 and target.LKAS_MAX_TORQUE == 1.0
  on, off = [e for e in events(tmp_path) if e["event"] in ("boost_on", "boost_off")]
  assert on["event"] == "boost_on" and on["nm"] == 1.5 and on["source"] == "map"
  assert off["event"] == "boost_off" and off["why"] == "phase"


def test_phase_changes_are_logged(tmp_path):
  b, clock, _, _ = boosted(tmp_path)
  phase(tmp_path, clock, phase="exit")
  frames(b, clock, CS(), n=3)
  assert [e["phase"] for e in events(tmp_path) if e["event"] == "phase"] == ["entry", "exit"]


def test_straight_below_the_cap_is_stock(tmp_path):
  b, clock, target = make(tmp_path)
  assert frames(b, clock, CS(mph=8.0)) == 1.0 and target.LKAS_MAX_TORQUE == 1.0


# ---- one failure mode each: stock ----

def test_exception_in_update_is_stock(tmp_path):
  b, clock, target, refresh = boosted(tmp_path)

  class Broken(CS):
    def __getattribute__(self, name):
      if name == "steeringTorque":
        raise RuntimeError("bad CS")
      return object.__getattribute__(self, name)

  assert frames(b, clock, Broken(), n=1, refresh=refresh) == 1.0
  assert target.LKAS_MAX_TORQUE == 1.0 and b.grant_until == 0.0
  last = events(tmp_path)[-1]
  assert last["event"] == "boost_off" and last["why"] == "exception"


def test_card_failure_path_writes_stock_now(tmp_path):
  """card.py: update() itself raising -> expire_grant(boost, inf), before the grant would run out."""
  b, clock, target, _ = boosted(tmp_path)
  expire_grant(b, float("inf"))
  assert target.LKAS_MAX_TORQUE == 1.0 and b.grant_until == 0.0


def test_update_never_called_again_expires_the_grant(tmp_path):
  b, clock, target, _ = boosted(tmp_path)
  expire_grant(b, clock.t + 0.05)
  assert target.LKAS_MAX_TORQUE == 1.5       # still inside the grant
  expire_grant(b, clock.t + bm.GRANT_S + 0.001)
  assert target.LKAS_MAX_TORQUE == 1.0


def test_expire_grant_never_raises_and_fixes_an_out_of_range_value(tmp_path):
  b, clock, target, _ = boosted(tmp_path)
  target.LKAS_MAX_TORQUE = 2.5               # something wrote a value Boost never grants
  expire_grant(b, clock.t)
  assert target.LKAS_MAX_TORQUE == 1.0
  expire_grant(object())                     # nothing to work with: no raise


def test_stale_turn_phase_is_stock(tmp_path):
  b, clock, target, _ = boosted(tmp_path)
  phase(tmp_path, clock, age=0.25)
  assert frames(b, clock, CS(), n=1) == 1.0 and b.why == "stale"


def test_missing_turn_phase_is_stock(tmp_path):
  b, clock, target = make(tmp_path)
  assert frames(b, clock, CS()) == 1.0 and b.why == "phase"


def test_unparsable_turn_phase_is_stock(tmp_path):
  b, clock, target, _ = boosted(tmp_path)
  (tmp_path / "turn_phase").write_text('{"t": ')
  assert frames(b, clock, CS(), n=1) == 1.0


@pytest.mark.parametrize("source", ["default", "", "gps"])
def test_default_or_unknown_target_is_stock(tmp_path, source):
  b, clock, _ = make(tmp_path)
  assert frames(b, clock, CS(), refresh=lambda: phase(tmp_path, clock, source=source)) == 1.0 and b.why == "target"


@pytest.mark.parametrize("target", [0.0, -90.0, float("nan")])
def test_missing_turn_target_is_stock(tmp_path, target):
  b, clock, _ = make(tmp_path)
  assert frames(b, clock, CS(), refresh=lambda: phase(tmp_path, clock, target=target)) == 1.0


@pytest.mark.parametrize("ph", ["unwinding", "exit", "done", "none", "Return"])
def test_any_phase_but_entry_is_stock(tmp_path, ph):
  b, clock, _ = make(tmp_path)
  assert frames(b, clock, CS(), refresh=lambda: phase(tmp_path, clock, phase=ph)) == 1.0 and b.why == "phase"


def test_desire_ended_is_stock(tmp_path):
  b, clock, _ = make(tmp_path)
  assert frames(b, clock, CS(), refresh=lambda: phase(tmp_path, clock, desire=False)) == 1.0


def test_driver_push_ends_boost_for_the_rest_of_the_turn(tmp_path):
  b, clock, target, refresh = boosted(tmp_path)
  assert frames(b, clock, CS(torque=-1.5), n=1, refresh=refresh) == 1.0          # at once
  frames(b, clock, CS(torque=-1.5), n=17, refresh=refresh)                       # held past PUSH_S
  assert frames(b, clock, CS(), n=50, refresh=refresh) == 1.0 and b.why == "push"  # let go: still stock this turn
  assert [e["why"] for e in events(tmp_path) if e["event"] == "boost_off"] == ["push"]
  assert frames(b, clock, CS(), refresh=lambda: phase(tmp_path, clock, ep=2)) == 1.5  # the next turn earns it again


def test_torque_against_the_turn_is_a_push(tmp_path):
  b, clock, _, refresh = boosted(tmp_path, side=1)
  assert frames(b, clock, CS(torque=-1.5), n=1, refresh=refresh) == 1.0 and b.why == "push"


@pytest.mark.parametrize("pressed,torque", [(True, 0.0), (True, 3.5), (False, 3.5), (True, -1.2), (False, -1.2)])
def test_helping_or_resting_hand_never_cancels(tmp_path, pressed, torque):
  """Mark, Dec 17: only a real push cancels. steeringPressed alone, torque with the turn however hard, or against it
  under PUSH_NM (a resting hand), held for a second: Boost pauses while pressed and is back once the hand eases."""
  b, clock, _, refresh = boosted(tmp_path, side=1)
  assert frames(b, clock, CS(pressed=pressed, torque=torque), n=100, refresh=refresh) == (1.0 if pressed else 1.5)
  assert b.why == ("pressed" if pressed else None) and b.done_ep is None
  assert frames(b, clock, CS(), n=20, refresh=refresh) == 1.5


@pytest.mark.parametrize("pressed,torque", [(True, 0.0), (True, 3.5), (False, 3.5), (False, -1.2)])
def test_helping_or_resting_hand_never_cancels_the_slow_turn(tmp_path, pressed, torque):
  b, clock, _ = make(tmp_path)
  assert frames(b, clock, slow_cs(angle=10.0, pressed=pressed, torque=torque), cmd=30.0, n=100) == \
    (1.0 if pressed else 1.5)
  assert b.slow_done is None
  assert frames(b, clock, slow_cs(angle=10.0), cmd=30.0, n=20) == 1.5


def test_pressed_is_stock_on_the_frame_and_logged(tmp_path):
  """The Nissan controller scales its torque down from LKAS_MAX_TORQUE while pressed; from stock, not from Boost."""
  b, clock, target, refresh = boosted(tmp_path)
  assert frames(b, clock, CS(pressed=True, torque=2.0), n=1, refresh=refresh) == 1.0
  assert target.LKAS_MAX_TORQUE == 1.0
  assert [e["why"] for e in events(tmp_path) if e["event"] == "boost_off"] == ["pressed"]


def test_a_right_turn_push_is_positive_torque(tmp_path):
  b, clock, _, refresh = boosted(tmp_path, side=-1)
  assert frames(b, clock, CS(torque=-3.0), n=50, refresh=refresh) == 1.5            # helping a right turn
  frames(b, clock, CS(torque=1.5), n=17, refresh=refresh)
  assert frames(b, clock, CS(), n=50, refresh=refresh) == 1.0 and b.why == "push"


def test_a_short_blip_still_blocks_for_push_s(tmp_path):
  b, clock, _, refresh = boosted(tmp_path)
  frames(b, clock, CS(torque=-1.5), n=1, refresh=refresh)
  assert frames(b, clock, CS(), n=5, refresh=refresh) == 1.0                      # within PUSH_S of the blip
  assert frames(b, clock, CS(), n=12, refresh=refresh) == 1.5                     # a blip is not a held push


@pytest.mark.parametrize("mph,a", [(MAX_MPH, 0.0), (MAX_MPH + 2.0, 0.0), (MAX_MPH - 0.3, 1.5)])
def test_speed_at_or_over_the_cap_is_stock(tmp_path, mph, a):
  b, clock, _ = make(tmp_path)
  assert frames(b, clock, CS(mph=mph, a=a), refresh=lambda: phase(tmp_path, clock)) == 1.0 and b.why == "speed"


def test_speed_is_judged_on_the_panda_window_max(tmp_path):
  b, clock, _, refresh = boosted(tmp_path)
  frames(b, clock, CS(mph=MAX_MPH + 1.0), n=1, refresh=refresh)
  assert frames(b, clock, CS(mph=10.0), n=5, refresh=refresh) == 1.0             # the fast sample is still in the window
  assert frames(b, clock, CS(mph=10.0), n=15, refresh=refresh) == 1.5


def test_stopped_is_stock(tmp_path):
  """Waiting at a red light with the blinker on is a turn's entry, but no extra torque against a still tyre."""
  b, clock, _ = make(tmp_path)
  assert frames(b, clock, CS(mph=0.0), refresh=lambda: phase(tmp_path, clock)) == 1.0 and b.why == "stopped"


def test_wheel_speed_not_a_number_is_stock(tmp_path):
  b, clock, _, refresh = boosted(tmp_path)
  cs = CS()
  cs.vEgoRaw = float("nan")
  assert frames(b, clock, cs, n=1, refresh=refresh) == 1.0


def test_lateral_off_is_stock(tmp_path):
  b, clock, _, refresh = boosted(tmp_path)
  assert frames(b, clock, CS(), n=1, lat=False, refresh=refresh) == 1.0 and b.why == "lat"


def test_unreadable_latch_file_is_stock(tmp_path):
  (tmp_path / "assist_latch").write_text("not a time")
  b, clock, _ = make(tmp_path, "5")
  assert frames(b, clock, CS(), refresh=lambda: phase(tmp_path, clock)) == 1.0 and b.why == "latch"


@pytest.mark.parametrize("body", ["not a number", "", "nan", "inf", "3; rm"])
def test_level_file_garbage_is_stock(tmp_path, body):
  b, clock, _ = make(tmp_path, body)
  assert frames(b, clock, CS(), refresh=lambda: phase(tmp_path, clock)) == 1.0


def test_level_file_is_a_directory_is_stock(tmp_path):
  (tmp_path / "boost_level").mkdir()
  b, clock, _ = make(tmp_path, None, legacy="5")
  assert frames(b, clock, CS(), refresh=lambda: phase(tmp_path, clock)) == 1.0


def test_level_one_is_stock(tmp_path):
  b, clock, _ = make(tmp_path, "1")
  assert frames(b, clock, CS(), refresh=lambda: phase(tmp_path, clock)) == 1.0 and b.why == "level"


def test_no_level_files_is_stock(tmp_path):
  b, clock, _ = make(tmp_path, None)
  assert frames(b, clock, CS(), refresh=lambda: phase(tmp_path, clock)) == 1.0


def test_before_the_panda_window_fills_it_is_stock(tmp_path):
  b, clock, _ = make(tmp_path)
  phase(tmp_path, clock)
  assert frames(b, clock, CS(), n=1, refresh=lambda: phase(tmp_path, clock)) == 1.0 and b.why == "stale"


def test_level_change_is_seen_within_read_s(tmp_path):
  b, clock, _, refresh = boosted(tmp_path)
  (tmp_path / "boost_level").write_text("1")
  assert frames(b, clock, CS(), n=int(bm.READ_S / 0.01) + 1, refresh=refresh) == 1.0


# ---- the fault latch: real faults only ----

def fault_for(b, clock, seconds, refresh, **kw):
  """steerFaultTemporary for this long, then clear frames: returns the torque on the fault's frames."""
  out = [frames(b, clock, CS(fault=True, **kw), n=1, refresh=refresh) for _ in range(int(round(seconds / 0.01)))]
  frames(b, clock, CS(**kw), n=1, refresh=refresh)
  return out


def test_a_fault_frame_is_stock(tmp_path):
  b, clock, target, refresh = boosted(tmp_path)
  assert frames(b, clock, CS(fault=True), n=1, refresh=refresh) == 1.0 and b.why == "fault"
  assert not b.latched


def test_a_long_fault_while_boosting_latches_for_the_drive(tmp_path):
  b, clock, target, refresh = boosted(tmp_path)
  assert set(fault_for(b, clock, 0.5, refresh)) == {1.0}
  assert b.latched and (tmp_path / "assist_latch").exists()
  assert frames(b, clock, CS(), n=30, refresh=refresh) == 1.0 and b.why == "latch"
  b.now = lambda: __import__("time").time() + bm.LATCH_HOLD_S + 1        # the file has lapsed: memory still holds
  assert frames(b, clock, CS(), n=30, refresh=lambda: phase(tmp_path, clock, ep=2)) == 1.0 and b.why == "latch"
  latches = [e for e in events(tmp_path) if e["event"] == "fault_latch"]
  assert len(latches) == 1 and latches[0]["why"] == "long"


def test_one_short_fault_does_not_latch(tmp_path):
  b, clock, target, refresh = boosted(tmp_path)
  fault_for(b, clock, 0.2, refresh)
  assert not b.latched and not (tmp_path / "assist_latch").exists()
  assert frames(b, clock, CS(), n=20, refresh=refresh) == 1.5


def test_two_short_faults_within_a_minute_latch(tmp_path):
  b, clock, target, refresh = boosted(tmp_path)
  fault_for(b, clock, 0.2, refresh)
  clock.t += 30.0
  frames(b, clock, CS(), n=20, refresh=refresh)
  assert target.LKAS_MAX_TORQUE == 1.5
  fault_for(b, clock, 0.1, refresh)
  assert b.latched and [e["why"] for e in events(tmp_path) if e["event"] == "fault_latch"] == ["onsets"]


def test_two_short_faults_a_minute_apart_do_not_latch(tmp_path):
  b, clock, target, refresh = boosted(tmp_path)
  fault_for(b, clock, 0.2, refresh)
  clock.t += bm.FAULT_WINDOW_S + 1.0
  frames(b, clock, CS(), n=20, refresh=refresh)
  fault_for(b, clock, 0.2, refresh)
  assert not b.latched


@pytest.mark.parametrize("why,lat,mph", [("lat_off", False, 8.0), ("slow", True, 0.68 / MPH_TO_MS)])
def test_faults_not_under_real_boost_are_ignored(tmp_path, why, lat, mph):
  """Route 5a: a fault at drive start, 0.68 m/s, lateral off, latched Boost off for the whole drive."""
  b, clock, target, refresh = boosted(tmp_path)
  for _ in range(3):
    frames(b, clock, CS(mph=mph, fault=True), n=100, lat=lat, refresh=refresh)
    frames(b, clock, CS(mph=mph), n=1, lat=lat, refresh=refresh)
  assert not b.latched and not (tmp_path / "assist_latch").exists()
  ignored = [e for e in events(tmp_path) if e["event"] == "fault_ignored"]
  assert len(ignored) == 1                                                  # rate-limited
  assert ignored[0]["why"] == why


def test_fault_while_stock_is_ignored(tmp_path):
  b, clock, target = make(tmp_path, "5")
  frames(b, clock, CS(fault=True), n=100, refresh=lambda: phase(tmp_path, clock, phase="exit"))
  assert not b.latched
  assert [e["why"] for e in events(tmp_path) if e["event"] == "fault_ignored"] == ["not_boosted"]


def test_latch_survives_a_restart(tmp_path):
  b, clock, _, refresh = boosted(tmp_path)
  fault_for(b, clock, 0.5, refresh)
  again, clock2, _ = make(tmp_path)
  assert frames(again, clock2, CS(), refresh=lambda: phase(tmp_path, clock2)) == 1.0 and again.why == "latch"


def test_latch_file_holds_ten_minutes(tmp_path):
  b, clock, _, refresh = boosted(tmp_path)
  fault_for(b, clock, 0.5, refresh)
  assert bm.LATCH_HOLD_S == 600.0
  later, clock2, _ = make(tmp_path)
  later.now = lambda: __import__("time").time() + bm.LATCH_HOLD_S - 5
  assert frames(later, clock2, CS(), refresh=lambda: phase(tmp_path, clock2)) == 1.0
  later, clock2, _ = make(tmp_path)
  later.now = lambda: __import__("time").time() + bm.LATCH_HOLD_S + 1
  assert frames(later, clock2, CS(), refresh=lambda: phase(tmp_path, clock2)) == 1.5


def test_fault_at_stock_writes_no_latch(tmp_path):
  b, clock, _ = make(tmp_path, "1")
  frames(b, clock, CS(fault=True), n=1)
  assert not (tmp_path / "assist_latch").exists()


# ---- the return ----

def returning(tmp_path, side=1, ep=1, why="unwinding"):
  b, clock, target = make(tmp_path)
  def refresh():
    phase(tmp_path, clock, phase="return", side=side, ep=ep, desire=False, why=why)
  return b, clock, target, refresh


def test_return_boosts_while_the_wheel_lags_the_command(tmp_path):
  b, clock, target, refresh = returning(tmp_path)
  assert frames(b, clock, CS(angle=80.0), cmd=40.0, refresh=refresh) == 1.5 and target.LKAS_MAX_TORQUE == 1.5
  assert frames(b, clock, CS(angle=42.0), cmd=40.0, n=1, refresh=refresh) == 1.0 and b.why == "caught_up"
  assert frames(b, clock, CS(angle=45.0), cmd=30.0, n=20, refresh=refresh) == 1.5       # behind again: still in return
  assert frames(b, clock, CS(angle=9.0), cmd=0.0, n=1, refresh=refresh) == 1.0 and b.why == "return_done"
  assert frames(b, clock, CS(angle=40.0), cmd=0.0, n=20, refresh=refresh) == 1.0         # done for this turn
  ev = [e for e in events(tmp_path) if e["event"].startswith("return")]
  assert [e["event"] for e in ev] == ["return_start", "return_done"]
  assert ev[0]["why"] == "unwinding" and ev[1]["angle"] == 9.0


def test_return_right_turn_lag_sign(tmp_path):
  b, clock, _, refresh = returning(tmp_path, side=-1)
  assert frames(b, clock, CS(angle=-80.0), cmd=-40.0, refresh=refresh) == 1.5
  assert frames(b, clock, CS(angle=-30.0), cmd=-40.0, n=1, refresh=refresh) == 1.0      # wheel short of it: no help
  assert b.why == "caught_up"


def test_return_lag_at_three_degrees_is_stock(tmp_path):
  b, clock, _, refresh = returning(tmp_path)
  assert frames(b, clock, CS(angle=43.0), cmd=40.0, refresh=refresh) == 1.0
  assert frames(b, clock, CS(angle=43.5), cmd=40.0, n=1, refresh=refresh) == 1.5


def test_return_times_out_after_four_seconds(tmp_path):
  b, clock, _, refresh = returning(tmp_path)
  assert frames(b, clock, CS(angle=90.0), cmd=40.0, n=int(bm.RETURN_S / 0.01) - 5, refresh=refresh) == 1.5
  assert frames(b, clock, CS(angle=90.0), cmd=40.0, n=10, refresh=refresh) == 1.0 and b.why == "return_over"
  assert frames(b, clock, CS(angle=90.0), cmd=40.0, n=50, refresh=refresh) == 1.0
  assert [e["event"] for e in events(tmp_path)].count("return_timeout") == 1
  assert frames(b, clock, CS(angle=90.0), cmd=40.0, refresh=lambda: phase(tmp_path, clock, phase="return", ep=2,
                                                                        desire=False)) == 1.5   # the next turn


def test_driver_press_cuts_the_return_for_the_turn(tmp_path):
  b, clock, _, refresh = returning(tmp_path)
  assert frames(b, clock, CS(angle=80.0), cmd=40.0, refresh=refresh) == 1.5
  frames(b, clock, CS(angle=80.0, torque=-1.5), cmd=40.0, n=17, refresh=refresh)
  assert frames(b, clock, CS(angle=80.0), cmd=40.0, n=50, refresh=refresh) == 1.0 and b.why == "push"


@pytest.mark.parametrize("kw,why", [({"mph": MAX_MPH + 1.0}, "speed"), ({"mph": 0.0}, "stopped")])
def test_return_keeps_the_speed_rules(tmp_path, kw, why):
  b, clock, _, refresh = returning(tmp_path)
  assert frames(b, clock, CS(angle=80.0, **kw), cmd=40.0, refresh=refresh) == 1.0 and b.why == why


def test_return_needs_a_known_target_lat_and_a_command(tmp_path):
  b, clock, _ = make(tmp_path)
  assert frames(b, clock, CS(angle=80.0), cmd=40.0,
                refresh=lambda: phase(tmp_path, clock, phase="return", source="default", desire=False)) == 1.0
  assert b.why == "target"
  b, clock, _, refresh = returning(tmp_path)
  assert frames(b, clock, CS(angle=80.0), cmd=40.0, lat=False, refresh=refresh) == 1.0 and b.why == "lat"
  assert frames(b, clock, CS(angle=80.0), cmd=None, refresh=refresh) == 1.0 and b.why == "angle"
  assert frames(b, clock, CS(angle=float("nan")), cmd=40.0, refresh=refresh) == 1.0 and b.why == "angle"


# ---- level files ----

def test_cfg_paths():
  assert CFG_PATH == "/data/canopy/boost_level" and LEGACY_CFG_PATH == "/data/canopy/assist_level"
  assert bm.LOG_PATH == "/data/canopy/boost.jsonl"


@pytest.mark.parametrize("level,nm", [(1, 1.0), (2, 1.25), (3, 1.5), (4, 1.75), (5, 2.0)])
def test_level_to_nm(level, nm):
  assert level_to_nm(level) == nm


def test_assist_level_is_read_when_boost_level_is_absent(tmp_path):
  (tmp_path / "assist_level").write_text("3")
  assert read_level(str(tmp_path / "boost_level"), str(tmp_path / "assist_level")) == 3


def test_boost_level_wins_when_both_exist(tmp_path):
  (tmp_path / "assist_level").write_text("4")
  (tmp_path / "boost_level").write_text("2")
  assert read_level(str(tmp_path / "boost_level"), str(tmp_path / "assist_level")) == 2
  (tmp_path / "boost_level").write_text("junk")     # boost_level there but unreadable: 1, not assist_level's 4
  assert read_level(str(tmp_path / "boost_level"), str(tmp_path / "assist_level")) == 1


def test_read_level_clamps(tmp_path):
  p = tmp_path / "boost_level"
  p.write_text("9")
  assert read_level(str(p), None) == LEVEL_MAX
  p.write_text("0")
  assert read_level(str(p), None) == LEVEL_MIN


def test_write_read_round_trip_writes_both_names(tmp_path):
  cfg, legacy = tmp_path / "nested" / "boost_level", tmp_path / "nested" / "assist_level"
  for level in range(LEVEL_MIN, LEVEL_MAX + 1):
    write_level(level, str(cfg), str(legacy))
    assert read_level(str(cfg), str(legacy)) == level and legacy.read_text().strip() == str(level)
  write_level(9, str(cfg), str(legacy))
  assert read_level(str(cfg), None) == LEVEL_MAX


def test_write_never_raises_on_bad_path(tmp_path):
  write_level(3, str(tmp_path), str(tmp_path))  # directories


# ---- the slow path (Mark, Dec 17): every slow turn's entry, known size or not ----

def slow_cs(cmd_side=1, angle=10.0, left=False, right=False, **kw):
  cs = CS(angle=angle * cmd_side, **kw)
  cs.leftBlinker, cs.rightBlinker = left, right
  return cs


def test_slow_turn_with_no_turn_phase_boosts_while_the_wheel_lags(tmp_path):
  b, clock, target = make(tmp_path)
  assert frames(b, clock, slow_cs(angle=10.0), cmd=30.0) == 1.5 and target.LKAS_MAX_TORQUE == 1.5
  on = [e for e in events(tmp_path) if e["event"] == "boost_on"]
  assert len(on) == 1 and on[0]["path"] == "slow" and on[0]["side"] == 1


@pytest.mark.parametrize("side", [1, -1])
def test_slow_turn_either_side(tmp_path, side):
  b, clock, _ = make(tmp_path)
  assert frames(b, clock, slow_cs(cmd_side=side, angle=10.0), cmd=30.0 * side) == 1.5


def test_slow_turn_stays_on_until_the_wheel_is_close_then_stock(tmp_path):
  b, clock, _ = make(tmp_path)
  assert frames(b, clock, slow_cs(angle=10.0), cmd=30.0) == 1.5
  assert frames(b, clock, slow_cs(angle=28.0), cmd=30.0, n=1) == 1.5            # within LEAD_DEG, over LEAD_OFF_DEG
  assert frames(b, clock, slow_cs(angle=29.5), cmd=30.0, n=1) == 1.0 and b.why == "caught_up"
  assert frames(b, clock, slow_cs(angle=28.0), cmd=30.0, n=5) == 1.0            # back on only past LEAD_DEG
  assert frames(b, clock, slow_cs(angle=26.0), cmd=30.0, n=1) == 1.5


def test_wheel_ahead_of_the_command_is_stock(tmp_path):
  b, clock, _ = make(tmp_path)
  assert frames(b, clock, slow_cs(angle=40.0), cmd=30.0) == 1.0 and b.why == "caught_up"


def test_small_command_needs_a_blinker_or_desire_toward_it(tmp_path):
  b, clock, _ = make(tmp_path)
  assert frames(b, clock, slow_cs(angle=0.0), cmd=10.0) == 1.0 and b.why == "phase"            # a straight wiggle
  assert frames(b, clock, slow_cs(angle=0.0, right=True), cmd=10.0) == 1.0                    # blinker the other way
  assert frames(b, clock, slow_cs(angle=0.0, left=True), cmd=10.0) == 1.5
  assert frames(b, clock, slow_cs(angle=0.0), cmd=4.0, n=150) == 1.0                          # under HINT_CMD_DEG


def test_small_command_with_a_default_turn_desire_toward_it(tmp_path):
  """A blinker turn with no known size: turn_phase entry, source default. The known path says no, the slow path yes."""
  b, clock, _ = make(tmp_path)
  refresh = lambda: phase(tmp_path, clock, source="default", side=1)  # noqa: E731
  assert frames(b, clock, slow_cs(angle=0.0), cmd=8.0, refresh=refresh) == 1.5
  refresh = lambda: phase(tmp_path, clock, source="default", side=-1, ep=2)  # noqa: E731
  assert frames(b, clock, slow_cs(angle=0.0), cmd=8.0, n=150, refresh=refresh) == 1.0


def test_a_known_turn_still_boosts_by_the_known_path(tmp_path):
  b, clock, _, refresh = boosted(tmp_path)
  frames(b, clock, slow_cs(angle=10.0), cmd=30.0, refresh=refresh)
  assert b.path == "known"


@pytest.mark.parametrize("ph", ["unwinding", "done", "return"])
def test_no_slow_entry_while_any_turn_comes_back(tmp_path, ph):
  b, clock, _ = make(tmp_path)
  refresh = lambda: phase(tmp_path, clock, phase=ph, side=-1, source="default")  # noqa: E731
  assert frames(b, clock, slow_cs(angle=10.0), cmd=30.0, refresh=refresh) == 1.0


def test_wheel_still_round_the_other_way_is_no_entry(tmp_path):
  b, clock, _ = make(tmp_path)
  assert frames(b, clock, slow_cs(angle=-40.0), cmd=30.0) == 1.0


def test_no_entry_once_the_command_comes_back_from_its_peak(tmp_path):
  b, clock, _ = make(tmp_path)
  assert frames(b, clock, slow_cs(angle=30.0), cmd=60.0) == 1.5
  assert frames(b, clock, slow_cs(angle=30.0), cmd=50.0, n=30) == 1.0            # more than PEAK_DROP_FRAC back
  assert frames(b, clock, slow_cs(angle=30.0), cmd=60.0, n=20) == 1.5            # winding in again


def test_no_entry_while_the_command_is_falling(tmp_path):
  """Within PEAK_DROP_FRAC of a 200 deg peak, but falling: the way out."""
  b, clock, _ = make(tmp_path)
  assert frames(b, clock, slow_cs(angle=150.0), cmd=200.0) == 1.5
  out = [frames(b, clock, slow_cs(angle=150.0), cmd=200.0 - 0.5 * i, n=1) for i in range(1, 30)]
  assert out[-1] == 1.0 and all(nm == 1.0 for nm in out[8:])


def test_a_new_slow_turn_after_the_command_settles(tmp_path):
  b, clock, _ = make(tmp_path)
  frames(b, clock, slow_cs(angle=30.0), cmd=60.0)
  frames(b, clock, slow_cs(angle=30.0), cmd=50.0, n=2)
  frames(b, clock, slow_cs(angle=0.0), cmd=0.0, n=int(bm.END_S / 0.01) + 5)
  assert frames(b, clock, slow_cs(angle=10.0), cmd=30.0) == 1.5


def test_driver_push_ends_the_slow_turn(tmp_path):
  b, clock, _ = make(tmp_path)
  assert frames(b, clock, slow_cs(angle=10.0), cmd=30.0) == 1.5
  assert frames(b, clock, slow_cs(angle=10.0, torque=-1.5), cmd=30.0, n=1) == 1.0     # at once
  frames(b, clock, slow_cs(angle=10.0, torque=-1.5), cmd=30.0, n=17)
  assert frames(b, clock, slow_cs(angle=10.0), cmd=40.0, n=50) == 1.0 and b.why == "push"
  frames(b, clock, slow_cs(angle=0.0), cmd=0.0, n=int(bm.END_S / 0.01) + 5)
  assert frames(b, clock, slow_cs(angle=10.0), cmd=30.0) == 1.5                        # the next turn earns it


def test_torque_against_the_slow_turn_is_a_push(tmp_path):
  b, clock, _ = make(tmp_path)
  assert frames(b, clock, slow_cs(angle=10.0, torque=-1.5), cmd=30.0) == 1.0 and b.why == "push"


def test_a_push_in_the_known_turn_holds_on_the_slow_path(tmp_path):
  """Pushed in a map turn's entry, then the record says exit: the slow path must not boost the same turn."""
  b, clock, _ = make(tmp_path)
  refresh = lambda: phase(tmp_path, clock)  # noqa: E731
  assert frames(b, clock, slow_cs(angle=10.0), cmd=30.0, refresh=refresh) == 1.5
  frames(b, clock, slow_cs(angle=10.0, torque=-1.5), cmd=30.0, n=17, refresh=refresh)
  refresh = lambda: phase(tmp_path, clock, phase="exit", desire=False)  # noqa: E731
  assert frames(b, clock, slow_cs(angle=10.0), cmd=40.0, n=50, refresh=refresh) == 1.0 and b.why == "push"


def test_a_push_in_the_slow_turn_holds_on_the_known_return(tmp_path):
  b, clock, _ = make(tmp_path)
  refresh = lambda: phase(tmp_path, clock, phase="exit", desire=False)  # noqa: E731
  frames(b, clock, slow_cs(angle=10.0, torque=-1.5), cmd=30.0, n=17, refresh=refresh)
  refresh = lambda: phase(tmp_path, clock, phase="return")  # noqa: E731
  assert frames(b, clock, slow_cs(angle=60.0), cmd=20.0, n=20, refresh=refresh) == 1.0 and b.why == "push"


@pytest.mark.parametrize("mph,a,why", [(MAX_MPH, 0.0, "speed"), (MAX_MPH - 0.3, 1.5, "speed"), (0.0, 0.0, "stopped")])
def test_slow_turn_keeps_the_speed_rules(tmp_path, mph, a, why):
  b, clock, _ = make(tmp_path)
  assert frames(b, clock, slow_cs(angle=10.0, mph=mph, a=a), cmd=30.0) == 1.0 and b.why == why


def test_slow_turn_keeps_lat_fault_level_and_latch(tmp_path):
  b, clock, _ = make(tmp_path)
  assert frames(b, clock, slow_cs(angle=10.0), cmd=30.0, lat=False) == 1.0 and b.why == "lat"
  assert frames(b, clock, slow_cs(angle=10.0, fault=True), cmd=30.0, n=1) == 1.0 and b.why == "fault"
  b, clock, _ = make(tmp_path, "1")
  assert frames(b, clock, slow_cs(angle=10.0), cmd=30.0) == 1.0 and b.why == "level"
  b, clock, _ = make(tmp_path)
  b.latched = True
  assert frames(b, clock, slow_cs(angle=10.0), cmd=30.0) == 1.0 and b.why == "latch"


@pytest.mark.parametrize("cmd,angle,torque", [(None, 10.0, 0.0), (float("nan"), 10.0, 0.0), (30.0, float("nan"), 0.0),
                                              (30.0, 10.0, float("nan")), (float("inf"), 10.0, 0.0)])
def test_slow_turn_unknown_input_is_stock(tmp_path, cmd, angle, torque):
  b, clock, _ = make(tmp_path)
  cs = slow_cs(angle=1.0, torque=torque)
  cs.steeringAngleDeg = angle
  assert frames(b, clock, cs, cmd=cmd) == 1.0


def test_slow_turn_grant_expires_when_update_stops(tmp_path):
  b, clock, target = make(tmp_path)
  frames(b, clock, slow_cs(angle=10.0), cmd=30.0)
  expire_grant(b, clock.t + bm.GRANT_S + 0.001)
  assert target.LKAS_MAX_TORQUE == 1.0


def test_slow_turn_faults_still_latch(tmp_path):
  """Two counted faults under slow-path Boost latch it off for the drive, like the known path."""
  b, clock, target = make(tmp_path)
  for _ in range(bm.FAULT_COUNT):
    assert frames(b, clock, slow_cs(angle=10.0), cmd=30.0) == 1.5
    frames(b, clock, slow_cs(angle=10.0, fault=True), cmd=30.0, n=2)
    frames(b, clock, slow_cs(angle=10.0), cmd=30.0, n=1)
  assert b.latched and frames(b, clock, slow_cs(angle=10.0), cmd=30.0) == 1.0 and b.why == "latch"


def test_a_push_before_a_known_turn_began_does_not_block_it(tmp_path):
  """Replay 6e: a push held early in a long slow turn must not end Boost for a map turn that starts later in it."""
  b, clock, _ = make(tmp_path)
  frames(b, clock, slow_cs(angle=10.0, torque=-1.5), cmd=30.0, n=17)
  assert frames(b, clock, slow_cs(angle=10.0), cmd=30.0, n=20) == 1.0 and b.why == "push"
  assert frames(b, clock, slow_cs(angle=10.0), cmd=30.0, refresh=lambda: phase(tmp_path, clock, ep=7)) == 1.5
  assert b.path == "known"
