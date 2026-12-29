"""No disk in card's or controlsd's loop (Mark, Dec 29: "Comma keeps dropping out")."""
import builtins
import json
import os
import threading
import time
from types import SimpleNamespace

import pytest

from openpilot.sunnypilot.canopy import boost as bm
from openpilot.sunnypilot.canopy.offload import MAX_JOBS, Offload
from openpilot.sunnypilot.canopy.turn_exit import TurnExit
from openpilot.sunnypilot.canopy.turn_model import TurnModel
from openpilot.sunnypilot.canopy.turn_release import TurnRelease

SLOW_S = 0.25


def cs(**k):
  d = dict(vEgo=29.0, vEgoRaw=29.0, steerFaultTemporary=False, steeringPressed=False, steeringAngleDeg=0.0, steeringTorque=0.0,
           steeringRateDeg=0.0, leftBlinker=False, rightBlinker=False)
  d.update(k)
  return SimpleNamespace(**d)


@pytest.fixture
def disk(tmp_path, monkeypatch):
  """Every file call under tmp_path/data takes SLOW_S, and the thread that made it is noted. The phase file is in memory on the car."""
  data = tmp_path / "data"
  data.mkdir()
  (data / "boost_level").write_text("5\n")
  hits = []

  def slow(real):
    def f(path, *a, **k):
      if str(path).startswith(str(data)):
        hits.append(threading.current_thread().name)
        time.sleep(SLOW_S)
      return real(path, *a, **k)
    return f
  monkeypatch.setattr(builtins, "open", slow(builtins.open))
  for n in ("exists", "lexists", "getsize"):
    monkeypatch.setattr(os.path, n, slow(getattr(os.path, n)))
  return SimpleNamespace(data=data, hits=hits, shm=str(tmp_path / "turn_phase"))


def build(disk, off):
  d = disk.data
  b = bm.Boost(cfg_path=str(d / "boost_level"), legacy_cfg_path=str(d / "assist_level"), log_path=str(d / "boost.jsonl"),
               latch_path=str(d / "assist_latch"), phase_path=disk.shm, target=SimpleNamespace(LKAS_MAX_TORQUE=1.0), offload=off)
  m = TurnModel(enable_path=str(d / "turn_model_on"), phase_path=disk.shm, offload=off)
  x = TurnExit(phase_path=disk.shm, off_yield=str(d / "hand_yield_off"), off_unwind=str(d / "turn_unwind_off"),
               log_path=str(d / "turn_exit.jsonl"), offload=off)
  r = TurnRelease(gates=SimpleNamespace(conditions=lambda *a: {}, is_live=lambda *a: False), log_path=str(d / "turn_release.jsonl"),
                  decisions_path=str(d / "decisions.jsonl"), off_flag=str(d / "off"), offload=off)
  return b, m, x, r


def loop(parts, seconds):
  """card's frame for a while, with everything that logs: a fault every 0.3 s, a hand on the wheel. The longest frame, s."""
  b, m, x, r = parts
  worst, end, i = 0.0, time.monotonic() + seconds, 0
  while time.monotonic() < end:
    s = cs(steerFaultTemporary=i % 30 < 3, steeringPressed=i % 60 < 30)
    t = time.monotonic()
    now = b.clock()
    b.fault_logged_at = None
    b.update(s, True, 0.0)
    m._read(now)
    x._read(now)
    x._log(s, 1.0, 1.0, i % 40 < 20)
    if i % 50 == 25:
      r._later(r._finish, {"t0": now, "peak": 100.0, "press_s": 1.0, "mph": 10.0, "conf": 1.0, "side": "left", "ts": 1.0, "live": False}, now)
    worst = max(worst, time.monotonic() - t)
    time.sleep(0.01)
    i += 1
  return worst


def test_a_slow_disk_stops_the_loop_without_the_thread(disk):
  parts = build(disk, None)
  disk.hits.clear()
  assert loop(parts, 1.0) >= SLOW_S          # what happened on the road
  assert "MainThread" in disk.hits


def test_a_slow_disk_never_stops_the_loop(disk):
  off = Offload()
  parts = build(disk, off)
  disk.hits.clear()
  off.start()
  assert loop(parts, 3.0) < 0.05
  assert disk.hits and "MainThread" not in disk.hits


def test_the_lines_still_get_written_in_order(tmp_path):
  off = Offload()
  p = tmp_path / "x" / "boost.jsonl"
  b = bm.Boost(cfg_path=str(tmp_path / "l"), legacy_cfg_path=None, log_path=str(p), latch_path=str(tmp_path / "latch"),
               phase_path=str(tmp_path / "ph"), target=SimpleNamespace(LKAS_MAX_TORQUE=1.0), offload=off)
  for i in range(3):
    b._log({"event": i})
  b._latch("onsets", cs())
  assert b.latched and not p.exists()        # the latch holds in memory at once
  off.step()
  assert [json.loads(line)["event"] for line in p.read_text().splitlines()] == [0, 1, 2, "fault_latch"]
  assert b._latch_fresh()


def test_boost_is_stock_until_read_and_when_the_thread_dies(tmp_path):
  t = [100.0]
  off = Offload(clock=lambda: t[0])
  (tmp_path / "l").write_text("5\n")
  b = bm.Boost(cfg_path=str(tmp_path / "l"), legacy_cfg_path=None, log_path=str(tmp_path / "b"), latch_path=str(tmp_path / "latch"),
               phase_path=str(tmp_path / "ph"), target=SimpleNamespace(LKAS_MAX_TORQUE=1.0), clock=lambda: t[0], offload=off)

  def why():
    assert b.update(cs(), True, 0.0) == bm.STOCK_NM
    return b.why
  assert why() == "stale"
  off.step()
  assert why() != "stale" and b.level == 5
  t[0] += bm.BG_STALE_S - 0.1
  assert why() != "stale"                    # a busy disk does not drop Boost in a turn
  t[0] += 0.2
  assert why() == "stale"


def test_the_turn_model_is_off_when_not_read_lately(tmp_path):
  t = [100.0]
  off = Offload(clock=lambda: t[0])
  (tmp_path / "on").write_text("1\n")
  m = TurnModel(enable_path=str(tmp_path / "on"), phase_path=str(tmp_path / "ph"), clock=lambda: t[0], offload=off)
  m._read(t[0])
  assert not m.on
  off.step()
  m._read(t[0])
  assert m.on and m.w is not None
  m._read(t[0] + 3.1)
  assert not m.on and m.w is None


def test_a_bad_job_does_not_end_the_thread_and_the_queue_is_bounded():
  off = Offload()
  got = []
  off.submit(lambda: 1 / 0)
  off.submit(got.append, 1)
  off.step()
  assert got == [1]
  for i in range(MAX_JOBS + 50):
    off.submit(got.append, i)
  assert len(off.jobs) == MAX_JOBS
