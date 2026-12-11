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
  def __init__(self, mph=8.0, a=0.0, pressed=False, torque=0.0, fault=False):
    self.vEgo = self.vEgoRaw = mph * MPH_TO_MS
    self.aEgo = a
    self.steeringPressed = pressed
    self.steeringTorque = torque
    self.steerFaultTemporary = fault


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


def phase(tmp_path, clock, phase="entry", source="map", target=90.0, side=1, desire=True, ep=1, age=0.0, heading=10.0):
  rec = {"t": clock.t - age, "ep": ep, "side": side, "phase": phase, "target": target, "source": source,
         "heading": heading, "desire": desire}
  (tmp_path / "turn_phase").write_text(json.dumps(rec))


def frames(b, clock, cs, n=20, lat=True, refresh=None):
  out = None
  for _ in range(n):
    clock.t += 0.01
    if refresh:
      refresh()
    out = b.update(cs, lat)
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


@pytest.mark.parametrize("ph", ["unwinding", "exit", "done", "none"])
def test_any_phase_but_entry_is_stock(tmp_path, ph):
  b, clock, _ = make(tmp_path)
  assert frames(b, clock, CS(), refresh=lambda: phase(tmp_path, clock, phase=ph)) == 1.0 and b.why == "phase"


def test_desire_ended_is_stock(tmp_path):
  b, clock, _ = make(tmp_path)
  assert frames(b, clock, CS(), refresh=lambda: phase(tmp_path, clock, desire=False)) == 1.0


def test_driver_push_ends_boost_for_the_rest_of_the_turn(tmp_path):
  b, clock, target, refresh = boosted(tmp_path)
  assert frames(b, clock, CS(pressed=True), n=1, refresh=refresh) == 1.0          # at once
  frames(b, clock, CS(pressed=True), n=15, refresh=refresh)                       # held past PUSH_S
  assert frames(b, clock, CS(), n=50, refresh=refresh) == 1.0 and b.why == "push"  # let go: still stock this turn
  assert [e["why"] for e in events(tmp_path) if e["event"] == "boost_off"] == ["push"]
  assert frames(b, clock, CS(), refresh=lambda: phase(tmp_path, clock, ep=2)) == 1.5  # the next turn earns it again


def test_torque_against_the_turn_is_a_push(tmp_path):
  b, clock, _, refresh = boosted(tmp_path, side=1)
  assert frames(b, clock, CS(torque=-1.5), n=1, refresh=refresh) == 1.0 and b.why == "push"


def test_a_short_blip_still_blocks_for_push_s(tmp_path):
  b, clock, _, refresh = boosted(tmp_path)
  frames(b, clock, CS(pressed=True), n=1, refresh=refresh)
  assert frames(b, clock, CS(), n=5, refresh=refresh) == 1.0                      # within 0.1 s of the blip
  assert frames(b, clock, CS(), n=10, refresh=refresh) == 1.5                     # a blip is not a held push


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


# ---- the fault latch ----

def test_fault_latches_back_to_stock(tmp_path):
  b, clock, target, refresh = boosted(tmp_path)
  assert frames(b, clock, CS(fault=True), n=1, refresh=refresh) == 1.0
  assert b.latched
  assert frames(b, clock, CS(), n=30, refresh=refresh) == 1.0
  assert [e["event"] for e in events(tmp_path)].count("fault_latch") == 1


def test_fault_with_lateral_inactive_still_latches(tmp_path):
  b, clock, _ = make(tmp_path, "5")
  frames(b, clock, CS(fault=True), n=1, lat=False)
  assert b.latched


def test_latch_survives_a_restart(tmp_path):
  b, clock, _, refresh = boosted(tmp_path)
  frames(b, clock, CS(fault=True), n=1, refresh=refresh)
  again, clock2, _ = make(tmp_path)
  assert frames(again, clock2, CS(), refresh=lambda: phase(tmp_path, clock2)) == 1.0 and again.why == "latch"


def test_latch_expires_after_the_hold(tmp_path):
  b, clock, _, refresh = boosted(tmp_path)
  frames(b, clock, CS(fault=True), n=1, refresh=refresh)
  later, clock2, _ = make(tmp_path)
  later.now = lambda: __import__("time").time() + bm.LATCH_HOLD_S + 1
  assert frames(later, clock2, CS(), refresh=lambda: phase(tmp_path, clock2)) == 1.5


def test_fault_at_stock_writes_no_latch(tmp_path):
  b, clock, _ = make(tmp_path, "1")
  frames(b, clock, CS(fault=True), n=1)
  assert not (tmp_path / "assist_latch").exists()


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
