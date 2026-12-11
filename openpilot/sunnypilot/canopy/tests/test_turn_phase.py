"""Tests for canopy/turn_phase.py: modeld writes the turn's phase to tmpfs, card reads it fresh or not at all."""
import json

from openpilot.sunnypilot.canopy import turn_phase as tp


class Clock:
  def __init__(self):
    self.t = 50.0

  def __call__(self):
    return self.t


def writer(tmp_path):
  clock = Clock()
  path = tmp_path / "shm" / "turn_phase"
  return tp.TurnPhaseWriter(str(path), clock=clock), clock, path


def test_nothing_is_written_on_a_straight(tmp_path):
  w, clock, path = writer(tmp_path)
  for _ in range(10):
    w.publish(0, 0, "none", 90.0, "default", 0.0, False)
  assert not path.exists()


def test_entry_is_written_every_frame_other_phases_once(tmp_path):
  w, clock, path = writer(tmp_path)
  w.publish(1, 1, "entry", 87.0, "map", 3.0, True)
  assert tp.read(str(path), clock.t) == ({"t": 50.0, "ep": 1, "side": 1, "phase": "entry", "target": 87.0,
                                          "source": "map", "heading": 3.0, "desire": True, "why": None}, "ok")
  clock.t += 0.05
  w.publish(1, 1, "entry", 87.0, "map", 4.0, True)
  assert json.loads(path.read_text())["t"] == 50.05
  clock.t += 0.05
  w.publish(1, 1, "exit", 87.0, "map", 55.0, True)
  clock.t += 0.05
  w.publish(1, 1, "exit", 87.0, "map", 60.0, True)
  assert json.loads(path.read_text())["t"] == 50.1           # not rewritten: an exit record may go stale
  clock.t += 0.05
  w.publish(1, 0, "none", 90.0, "default", 0.0, False)       # the turn ends: one last record
  assert json.loads(path.read_text())["phase"] == "none"


def test_read_stale_missing_bad(tmp_path):
  w, clock, path = writer(tmp_path)
  assert tp.read(str(path), clock.t) == (None, "missing")
  w.publish(1, -1, "entry", 90.0, "map", 0.0, True)
  assert tp.read(str(path), clock.t + tp.STALE_S + 0.01) == (None, "stale")
  assert tp.read(str(path), clock.t - 1.0) == (None, "stale")      # from the future: not trusted either
  path.write_text("{")
  assert tp.read(str(path), clock.t) == (None, "bad")
  path.write_text(json.dumps({"t": clock.t, "ep": 1, "side": 1, "phase": "entry", "target": 90, "source": "map",
                              "heading": 0, "desire": "yes"}))
  assert tp.read(str(path), clock.t) == (None, "bad")


def test_publish_never_raises(tmp_path):
  (tmp_path / "file").write_text("x")
  w = tp.TurnPhaseWriter(str(tmp_path / "file" / "turn_phase"))
  w.publish(1, 1, "entry", "ninety", "map", 0.0, True)
  w.publish(1, 1, "entry", 90.0, "map", 0.0, True)


def test_return_is_written_every_frame_with_its_reason(tmp_path):
  w, clock, path = writer(tmp_path)
  for _ in range(3):
    clock.t += 0.05
    w.publish(1, -1, "return", 87.0, "map", 70.0, False, "unwinding")
    rec, why = tp.read(str(path), clock.t + 0.001)
    assert why == "ok" and rec["t"] == round(clock.t, 4) and rec["phase"] == "return" and rec["why"] == "unwinding"
  clock.t += 0.05
  w.publish(1, 0, "none", 90.0, "default", 0.0, False)        # the return ends: one last record
  assert json.loads(path.read_text())["phase"] == "none"
