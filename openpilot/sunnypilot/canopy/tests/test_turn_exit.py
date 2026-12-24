"""canopy/turn_exit.py: lets go before the EPS faults, starts unwinding in time, and is the same CarControl on any doubt."""
import json
import math
import types

import capnp
import pytest

from openpilot.sunnypilot.canopy import turn_exit as te

SCHEMA = """@0xd3b7a1c2e4f50618;
struct ExitControl {
  latActive @0 :Bool;
  actuators @1 :Acts;
  struct Acts {
    steeringAngleDeg @0 :Float32;
  }
}
"""


@pytest.fixture(scope="module")
def exit_schema(tmp_path_factory):
  p = tmp_path_factory.mktemp("capnp") / "exit.capnp"
  p.write_text(SCHEMA)
  return capnp.load(str(p))


@pytest.fixture
def cc(exit_schema):
  keep = []   # a reader is only as good as the message under it

  def make(angle, lat=True):
    m = exit_schema.ExitControl.new_message()
    m.latActive, m.actuators.steeringAngleDeg = lat, angle
    keep.append(m)
    return m.as_reader()
  return make


def CS(angle=0.0, tq=0.0, v=4.0):
  return types.SimpleNamespace(steeringAngleDeg=angle, steeringTorque=tq, vEgo=v)


class Rig:
  def __init__(self, tmp_path):
    self.t, self.p = 100.0, tmp_path
    self.x = te.TurnExit(str(tmp_path / "phase"), str(tmp_path / "oy"), str(tmp_path / "ou"), str(tmp_path / "log"), lambda: self.t)

  def phase(self, heading, side=1, phase="entry", target=90.0, source="map", ep=1):
    (self.p / "phase").write_text(json.dumps({"t": self.t, "ep": ep, "side": side, "phase": phase, "target": target, "source": source,
                                              "heading": heading, "desire": True, "why": None}))

  def step(self, cs, c, n=1):
    for _ in range(n):
      self.t += 0.01
      out = self.x.shape(cs, c)
    return out


@pytest.mark.parametrize("tq", [2.6, -2.6])
def test_yields_before_the_fault_and_comes_back(tmp_path, cc, tq):
  r, c = Rig(tmp_path), cc(50.0)
  assert r.step(CS(40.0, tq), c, 4).latActive
  out = r.step(CS(40.0, tq), c, 4)
  assert not out.latActive and out.actuators.steeringAngleDeg == 40.0
  assert not r.step(CS(41.0, tq * 0.7), c, 50).latActive          # eased to 1.8: still his
  assert r.step(CS(41.0, 0.5), c, 20) is c                        # let go: Canopy is back


def test_a_helping_hand_a_spike_and_highway_speed_do_not_yield(tmp_path, cc):
  r, c = Rig(tmp_path), cc(50.0)
  assert r.step(CS(40.0, 2.0), c, 100) is c
  assert r.step(CS(40.0, 3.0), c, 3) is c
  r.step(CS(40.0, 0.0), c)
  assert r.step(CS(5.0, 3.0, v=25.0), c, 100) is c


@pytest.mark.parametrize("side", [1, -1])
def test_starts_back_in_time_and_only_toward_straight(tmp_path, cc, side):
  r = Rig(tmp_path)
  r.phase(10.0, side)
  c = cc(250.0 * side)
  assert r.step(CS(100.0 * side), c) is c                         # early in the turn: untouched
  r.phase(60.0, side)
  assert 150.0 < r.step(CS(250.0 * side), c).actuators.steeringAngleDeg * side < 200.0   # held back
  r.phase(72.0, side)
  out = r.step(CS(250.0 * side), c).actuators.steeringAngleDeg
  assert out * side == pytest.approx(150.0, abs=0.5)              # late: down to the floor, same side
  r.phase(80.0, side)
  assert r.step(CS(60.0 * side), cc(-30.0 * side)).actuators.steeringAngleDeg == -30.0 * side   # already coming back: untouched


def test_dead_reckons_after_entry_then_lets_go(tmp_path, cc):
  r = Rig(tmp_path)
  r.phase(30.0)
  c = cc(250.0)
  r.step(CS(250.0), c)
  h = r.x.unwind.heading
  r.step(CS(250.0), c, 100)
  assert r.x.unwind.heading - h > 15.0
  r.phase(0.0, side=0, phase="none", source="default", ep=1)
  assert r.step(CS(250.0), c) is c and r.x.unwind.ep is None


@pytest.mark.parametrize("kw", [{"source": "default"}, {"target": float("nan")}, {"side": 0}])
def test_unknown_turns_are_untouched(tmp_path, cc, kw):
  r, c = Rig(tmp_path), cc(250.0)
  r.phase(80.0, **kw)
  assert r.step(CS(250.0), c, 5) is c


def test_off_switches_lateral_off_and_bad_input_pass_through(tmp_path, cc):
  r = Rig(tmp_path)
  (tmp_path / "oy").write_text("")
  (tmp_path / "ou").write_text("")
  c = cc(250.0)
  r.phase(80.0)
  assert r.step(CS(250.0, 3.0), c, 20) is c
  r2, off = Rig(tmp_path / ".."), cc(250.0, lat=False)
  assert r2.step(CS(250.0, 3.0), off, 20) is off
  assert r.x.shape(CS(math.nan, math.nan, math.nan), c) is c
  assert r.x.shape(object(), c) is c


def test_cap_shrinks_with_the_heading_left_and_with_speed():
  assert te.cap_deg(0.0, 4.0) == 0.0 and te.cap_deg(-5.0, 4.0) == 0.0
  assert te.cap_deg(10.0, 4.0) < te.cap_deg(30.0, 4.0) and te.cap_deg(30.0, 8.0) < te.cap_deg(30.0, 4.0)
