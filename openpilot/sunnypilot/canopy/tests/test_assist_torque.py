"""Tests for canopy/assist_torque.py: level file, low-speed gate, and the EPS fault latch."""
import json
import re
from pathlib import Path

import pytest

from openpilot.sunnypilot.canopy.assist_torque import (AssistTorque, CFG_PATH, LEVEL_MAX, LEVEL_MIN, MAX_MPH, MAX_NM,
                                                      MPH_TO_MS, PANDA_LOW_SPEED_MPH, PANDA_MAX_NM,
                                                      level_to_nm, read_level, write_level)

NISSAN_H = Path(__file__).resolve().parents[4] / "opendbc_repo/opendbc/safety/modes/nissan.h"


class DummyTarget:
  LKAS_MAX_TORQUE = 1.0


def make(tmp_path, body=None):
  cfg = tmp_path / "assist_level"
  if body is not None:
    cfg.write_text(body)
  log = tmp_path / "assist_torque.jsonl"
  target = DummyTarget()
  return AssistTorque(cfg_path=str(cfg), log_path=str(log), target=target,
                      latch_path=str(tmp_path / "assist_latch")), log, target


def test_cfg_path_is_the_level_file():
  assert CFG_PATH == "/data/canopy/assist_level"


@pytest.mark.parametrize("level,nm", [(1, 1.0), (2, 1.25), (3, 1.5), (4, 1.75), (5, 2.0)])
def test_level_to_nm(level, nm):
  assert level_to_nm(level) == nm


def test_missing_file_is_stock(tmp_path):
  at, _, _ = make(tmp_path)
  assert at.update(5.0, False, True) == 1.0
  assert at.level == 1


def test_level_three_is_half_again_below_18mph(tmp_path):
  at, _, _ = make(tmp_path, "3")
  assert at.update(5.0, False, True) == 1.5
  assert at.update(10.0, False, True) == 1.0


@pytest.mark.parametrize("mph,nm", [(0.0, 2.0), (17.9, 2.0), (18.0, 1.0), (19.0, 1.0), (20.0, 1.0), (40.0, 1.0)])
def test_above_stock_ends_at_18mph(tmp_path, mph, nm):
  at, _, _ = make(tmp_path, "5")
  assert at.update(mph * MPH_TO_MS, False, True) == nm


def test_python_drops_to_stock_before_the_panda():
  """The panda blocks LKAS above 1 Nm from 20 mph; Python must already be back at stock by then, with margin."""
  assert MAX_MPH == 18.0
  assert MAX_MPH < PANDA_LOW_SPEED_MPH
  assert MAX_NM <= PANDA_MAX_NM


def test_panda_numbers_match_opendbc():
  if not NISSAN_H.exists():
    pytest.skip("opendbc_repo not checked out")
  src = NISSAN_H.read_text()
  speed = re.search(r"NISSAN_LEAF_LOW_SPEED_MAX = ([0-9.]+)f;", src)
  torque = re.search(r"NISSAN_LEAF_LOW_SPEED_MAX_LKAS_TORQUE = ([0-9]+)U;", src)
  assert speed and torque, "nissan.h no longer has the Leaf low-speed cap"
  assert float(speed.group(1)) == pytest.approx(PANDA_LOW_SPEED_MPH * MPH_TO_MS, abs=1e-4)
  assert int(torque.group(1)) == round(PANDA_MAX_NM * 100)
  assert MAX_MPH * MPH_TO_MS < float(speed.group(1))


def test_clamp_high(tmp_path):
  at, _, _ = make(tmp_path, "9")
  assert at.update(5.0, False, True) == 2.0
  assert at.level == LEVEL_MAX


def test_clamp_low(tmp_path):
  at, _, _ = make(tmp_path, "0")
  assert at.update(5.0, False, True) == 1.0
  assert at.level == LEVEL_MIN


def test_garbage_is_stock(tmp_path):
  at, _, _ = make(tmp_path, "not a number")
  assert at.update(5.0, False, True) == 1.0


def test_empty_is_stock(tmp_path):
  at, _, _ = make(tmp_path, "")
  assert at.update(5.0, False, True) == 1.0


def test_fault_latches_back_to_stock(tmp_path):
  at, log, _ = make(tmp_path, "3")
  assert at.update(5.0, False, True) == 1.5
  assert at.update(5.0, True, True) == 1.0
  assert at.latched
  assert at.update(5.0, False, True) == 1.0
  assert at.update(5.0, False, True) == 1.0
  events = [json.loads(line)["event"] for line in log.read_text().splitlines()]
  assert "fault_latch" in events
  assert events.count("fault_latch") == 1


def test_logs_level_and_nm(tmp_path):
  at, log, _ = make(tmp_path, "4")
  at.update(5.0, False, True)
  applied = [json.loads(line) for line in log.read_text().splitlines() if json.loads(line)["event"] == "applied"]
  assert applied[-1]["level"] == 4
  assert applied[-1]["nm"] == 1.75


def test_target_attribute_set(tmp_path):
  at, _, target = make(tmp_path, "3")
  at.update(5.0, False, True)
  assert target.LKAS_MAX_TORQUE == 1.5
  at.update(10.0, False, True)
  assert target.LKAS_MAX_TORQUE == 1.0


def test_never_raises_on_bare_target(tmp_path):
  class Bare:
    pass

  cfg = tmp_path / "assist_level"
  cfg.write_text("3")
  at = AssistTorque(cfg_path=str(cfg), log_path=str(tmp_path / "log.jsonl"), target=Bare())
  assert at.update(5.0, False, True) == 1.5
  assert at.target.LKAS_MAX_TORQUE == 1.5


def test_never_raises_when_cfg_is_a_directory(tmp_path):
  cfg = tmp_path / "assist_level_dir"
  cfg.mkdir()
  at = AssistTorque(cfg_path=str(cfg), log_path=str(tmp_path / "log.jsonl"), target=DummyTarget())
  assert at.update(5.0, False, True) == 1.0


def test_read_level_missing_and_garbage(tmp_path):
  assert read_level(str(tmp_path / "nope")) == 1
  bad = tmp_path / "bad"
  bad.write_text("level four")
  assert read_level(str(bad)) == 1


def test_write_read_round_trip(tmp_path):
  cfg = tmp_path / "nested" / "assist_level"
  for level in range(LEVEL_MIN, LEVEL_MAX + 1):
    write_level(level, str(cfg))
    assert read_level(str(cfg)) == level


def test_write_clamps(tmp_path):
  cfg = tmp_path / "assist_level"
  write_level(9, str(cfg))
  assert read_level(str(cfg)) == LEVEL_MAX
  write_level(0, str(cfg))
  assert read_level(str(cfg)) == LEVEL_MIN


def test_write_never_raises_on_bad_path(tmp_path):
  write_level(3, str(tmp_path))  # a directory


def test_fault_with_lateral_inactive_still_latches(tmp_path):
  at, _, _ = make(tmp_path, "5")
  assert at.update(5.0, True, False) == 1.0
  assert at.update(5.0, False, True) == 1.0


def test_latch_survives_a_restart(tmp_path):
  at, _, _ = make(tmp_path, "5")
  at.update(5.0, True, True)
  again, _, _ = make(tmp_path, "5")
  assert again.update(5.0, False, True) == 1.0


def test_latch_expires_after_the_hold(tmp_path):
  from openpilot.sunnypilot.canopy.assist_torque import LATCH_HOLD_S
  at, _, _ = make(tmp_path, "3")
  at.update(5.0, True, True)
  later, _, _ = make(tmp_path, "3")
  later.now = lambda: __import__("time").time() + LATCH_HOLD_S + 1
  assert later.update(5.0, False, True) == 1.5


def test_fault_at_stock_writes_no_latch(tmp_path):
  at, _, _ = make(tmp_path)
  at.update(5.0, True, True)
  assert not (tmp_path / "assist_latch").exists()


def test_unreadable_latch_fails_toward_stock(tmp_path):
  (tmp_path / "assist_latch").write_text("not a time")
  at, _, _ = make(tmp_path, "5")
  assert at.update(5.0, False, True) == 1.0
