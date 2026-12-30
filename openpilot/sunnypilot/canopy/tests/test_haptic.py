"""Canopy haptic request (haptic.py): the wheel buzz any feature can ask for, card's hook, the parked test."""
import ast
import json
import os
import subprocess
import sys
from types import SimpleNamespace as N

import capnp
import pytest

from openpilot.sunnypilot.canopy import haptic as H
from openpilot.sunnypilot.canopy.haptic import HapticRequest
from openpilot.sunnypilot.canopy.offload import Offload

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
CARD = os.path.join(REPO, "openpilot", "selfdrive", "car", "card.py")

SCHEMA = """@0xd3b7a1c2e4f5061a;
struct CarControl {
  latActive @0 :Bool;
  actuators @1 :Actuators;
  hudControl @2 :HUDControl;
  struct Actuators {
    steeringAngleDeg @0 :Float32;
  }
  struct HUDControl {
    leftLaneDepart @0 :Bool;
    rightLaneDepart @1 :Bool;
    visualAlert @2 :UInt8;
  }
}
"""


@pytest.fixture(scope="module")
def schema(tmp_path_factory):
  path = tmp_path_factory.mktemp("capnp") / "cc.capnp"
  path.write_text(SCHEMA)
  return capnp.load(str(path))


def cc(schema, angle=12.0):
  m = schema.CarControl.new_message()
  m.latActive = True
  m.actuators.steeringAngleDeg = angle
  m.hudControl.visualAlert = 3
  return m.as_reader()


@pytest.fixture
def rig(tmp_path):
  t = [1000.0]
  off = Offload(clock=lambda: t[0])
  h = HapticRequest(offload=off, path=str(tmp_path / "shm" / "haptic.json"), off_path=str(tmp_path / "data" / "haptic_off"), wall=lambda: t[0])

  def poll():
    """One offload tick, as the thread would: the clock moves POLL_S."""
    t[0] += H.POLL_S
    off.step()

  return N(h=h, off=off, t=t, poll=poll, path=str(tmp_path / "shm" / "haptic.json"), off_path=str(tmp_path / "data" / "haptic_off"))


def park(v=0.0):
  return N(gearShifter="park", vEgo=v)


# --- the request and its reader --------------------------------------------------------------------------------------

def test_a_request_is_fresh_for_half_a_second_then_lapses(rig):
  assert not rig.h.fresh()
  H.request("drowsy", path=rig.path, now=rig.t[0])
  rig.poll()                                   # the clock moved POLL_S
  assert rig.h.fresh()
  rig.t[0] += H.FRESH_S - H.POLL_S - 0.01
  assert rig.h.fresh()
  rig.t[0] += 0.02
  assert not rig.h.fresh(), "a writer that stops renewing loses the buzz inside 0.5 s"


def test_the_off_file_stops_every_request(rig):
  os.makedirs(os.path.dirname(rig.off_path))
  open(rig.off_path, "w").close()
  H.request("drowsy", path=rig.path, now=rig.t[0])
  rig.t[0] += H.FLAG_POLL_S
  rig.poll()
  assert rig.h.off and not rig.h.fresh()


def test_a_broken_request_file_is_no_request(rig):
  os.makedirs(os.path.dirname(rig.path))
  with open(rig.path, "w") as f:
    f.write("{nope")
  rig.poll()
  assert not rig.h.fresh()


def test_clear_takes_the_request_away_at_once(rig):
  H.request("drowsy", path=rig.path, now=rig.t[0])
  rig.poll()
  assert rig.h.fresh()
  H.clear(path=rig.path)
  rig.poll()
  assert not rig.h.fresh()
  H.clear(path=rig.path)   # a second clear with no file is fine


def test_the_loop_side_never_touches_the_disk(rig, monkeypatch):
  import builtins
  H.request("drowsy", path=rig.path, now=rig.t[0])
  rig.poll()
  monkeypatch.setattr(builtins, "open", lambda *a, **k: (_ for _ in ()).throw(AssertionError("open in the loop")))
  monkeypatch.setattr(os, "stat", lambda *a, **k: (_ for _ in ()).throw(AssertionError("stat in the loop")))
  assert rig.h.fresh()


# --- shape: both lane flash flags, nothing else -----------------------------------------------------------------------

def test_no_request_returns_the_same_carcontrol(schema, rig):
  c = cc(schema)
  assert rig.h.shape(c) is c


def test_a_fresh_request_sets_both_lane_flash_flags_and_nothing_else(schema, rig):
  H.request("drowsy", path=rig.path, now=rig.t[0])
  rig.poll()
  c = cc(schema)
  out = rig.h.shape(c)
  assert out is not c
  assert out.hudControl.leftLaneDepart and out.hudControl.rightLaneDepart
  assert out.latActive == c.latActive and out.actuators.steeringAngleDeg == c.actuators.steeringAngleDeg
  assert out.hudControl.visualAlert == c.hudControl.visualAlert
  assert hasattr(out, "as_builder"), "the controller wants a reader (Dec 17: a builder killed card)"


def test_the_off_file_leaves_the_carcontrol_alone(schema, rig):
  os.makedirs(os.path.dirname(rig.off_path))
  open(rig.off_path, "w").close()
  H.request("drowsy", path=rig.path, now=rig.t[0])
  rig.t[0] += H.FLAG_POLL_S
  rig.poll()
  c = cc(schema)
  assert rig.h.shape(c) is c


def test_shape_never_raises(rig):
  H.request("drowsy", path=rig.path, now=rig.t[0])
  rig.poll()
  c = object()
  assert rig.h.shape(c) is c


# --- the dash tone, parked test only ---------------------------------------------------------------------------------

def hud(byte5=0x00, byte1=0x00):
  return [0x2B1, bytes([0x00, byte1, 0x00, 0x00, 0x00, byte5, 0x00, 0x00]), 0]


def test_tone_is_patched_into_propilot_hud_only_in_park_at_standstill(rig):
  H.request("haptic_test", tone=3, path=rig.path, now=rig.t[0])
  rig.poll()
  sends = [[0x169, b"\x01\x02\x03\x04\x05\x06\x07\x08", 0], hud(byte5=0x05)]
  out = rig.h.patch_tone(sends, park())
  assert out[0] is sends[0]
  assert out[1][0] == 0x2B1 and out[1][2] == 0
  assert out[1][1] == bytes([0, 0, 0, 0, 0, 0x05 | (3 << 5), 0, 0]), "the three tone bits only; the rest of the byte stays"
  assert rig.h.patch_tone(sends, N(gearShifter="drive", vEgo=0.0)) is sends
  assert rig.h.patch_tone(sends, park(v=1.0)) is sends


def test_tone_outside_1_to_7_or_no_tone_changes_nothing(rig):
  sends = [hud()]
  H.request("haptic_test", tone=8, path=rig.path, now=rig.t[0])
  rig.poll()
  assert rig.h.patch_tone(sends, park()) is sends
  H.request("drowsy", path=rig.path, now=rig.t[0])
  rig.poll()
  assert rig.h.patch_tone(sends, park()) is sends


def test_tone_patch_never_raises(rig):
  H.request("haptic_test", tone=3, path=rig.path, now=rig.t[0])
  rig.poll()
  sends = [object()]
  assert rig.h.patch_tone(sends, park()) is sends


# --- card.py ---------------------------------------------------------------------------------------------------------

def test_card_shapes_before_apply_and_patches_the_tone_after():
  tree = ast.parse(open(CARD, encoding="utf-8").read())
  fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "controls_update")
  src = ast.unparse(fn)
  i_shape, i_apply, i_tone, i_send = src.index("haptic.shape("), src.index("apply_led("), src.index("haptic.patch_tone("), src.index("sendcan")
  assert i_shape < i_apply < i_tone < i_send


def _opendbc_python():
  pythons = [sys.executable, os.environ.get("CANOPY_OPENDBC_PY"), "/opt/leaf-can/venv-op311/bin/python"]
  roots = [os.path.join(REPO, "opendbc_repo"), os.environ.get("CANOPY_OPENDBC"), "/opt/leaf-sp/canopy-branch/sp/opendbc_repo"]
  for py in filter(None, pythons):
    if not os.path.exists(py):
      continue
    for root in filter(None, roots):
      if not os.path.isdir(os.path.join(root, "opendbc", "car", "nissan")):
        continue
      path = os.pathsep.join([root, os.path.join(REPO, "openpilot"), REPO])
      probe = subprocess.run([py, "-c", "import opendbc.car.nissan.interface"], env=dict(os.environ, PYTHONPATH=path),
                             capture_output=True, timeout=120)
      if probe.returncode == 0:
        return py, path
  return None


def test_real_nissan_controller_sendcan_is_byte_identical_except_the_two_flash_bits():
  found = _opendbc_python()
  if found is None:
    pytest.skip("no interpreter here can import opendbc's Nissan controller")
  py, path = found
  code = "from openpilot.sunnypilot.canopy.haptic_check import run; ok, why = run(); print(why); raise SystemExit(0 if ok else 1)"
  proc = subprocess.run([py, "-c", code], env=dict(os.environ, PYTHONPATH=path), capture_output=True, text=True, timeout=300, cwd=REPO)
  assert proc.returncode == 0, proc.stdout + proc.stderr[-2000:]
  assert "PROPILOT_HUD" in proc.stdout and "LKAS" in proc.stdout


# --- the parked test ---------------------------------------------------------------------------------------------------

def test_parked_test_refuses_out_of_park_or_rolling(tmp_path):
  from openpilot.sunnypilot.canopy.haptic_test import ParkedTest
  sent = []
  pt = ParkedTest(car_state=lambda: ("drive", 0.0), frames=lambda: [], wall=lambda: 0.0, sleep=lambda s: None, path=str(tmp_path / "h.json"))
  ok, why = pt.run("flash")
  assert not ok and "Park" in why and not os.path.exists(tmp_path / "h.json")
  pt = ParkedTest(car_state=lambda: ("park", 1.2), frames=lambda: [], wall=lambda: 0.0, sleep=lambda s: None, path=str(tmp_path / "h.json"))
  ok, why = pt.run("flash")
  assert not ok and "standstill" in why
  pt = ParkedTest(car_state=lambda: None, frames=lambda: [], wall=lambda: 0.0, sleep=lambda s: None, path=str(tmp_path / "h.json"))
  ok, why = pt.run("flash")
  assert not ok and "carState" in why
  assert not sent


def test_parked_test_holds_the_flash_2_s_and_reports_what_went_out(tmp_path):
  from openpilot.sunnypilot.canopy.haptic_test import ParkedTest
  t = [100.0]
  writes = []

  def sleep(s):
    t[0] += s

  def frames():
    # what sendcan carried since the last look: the HUD message with both flash bits, and an LKAS frame
    return [(0x2B1, bytes([0, 0x30, 0, 0, 0, 0, 0, 0])), (0x169, bytes(8)), (0x2B1, bytes([0, 0x30, 0, 0, 0, 0, 0, 0]))]

  pt = ParkedTest(car_state=lambda: ("park", 0.0), frames=frames, wall=lambda: t[0], sleep=sleep, path=str(tmp_path / "h.json"),
                  on_request=lambda d: writes.append(d))
  ok, report = pt.run("flash")
  assert ok
  assert t[0] - 100.0 == pytest.approx(2.0, abs=0.11), "held 2 s"
  assert len(writes) >= 18 and all(w["source"] == "haptic_test" and w.get("tone") is None for w in writes), "renewed inside the freshness"
  assert "both lane flash bits" in report and "LKAS" not in report
  assert not os.path.exists(tmp_path / "h.json"), "cleared at the end"


def test_parked_test_tone_n_holds_audible_tone_2_s(tmp_path):
  from openpilot.sunnypilot.canopy.haptic_test import ParkedTest
  t = [100.0]
  writes = []
  pt = ParkedTest(car_state=lambda: ("park", 0.0), frames=lambda: [(0x2B1, bytes([0, 0, 0, 0, 0, 5 << 5, 0, 0]))], wall=lambda: t[0],
                  sleep=lambda s: t.__setitem__(0, t[0] + s), path=str(tmp_path / "h.json"), on_request=lambda d: writes.append(d))
  ok, report = pt.run("tone", 5)
  assert ok and all(w["tone"] == 5 for w in writes)
  assert "AUDIBLE_TONE 5" in report
  ok, why = pt.run("tone", 9)
  assert not ok and "1 to 7" in why


def test_parked_test_summary_counts_frames():
  from openpilot.sunnypilot.canopy.haptic_test import summary
  fr = [(0x2B1, bytes([0, 0x30, 0, 0, 0, 0, 0, 0]))] * 3 + [(0x2B1, bytes([0, 0x10, 0, 0, 0, 0, 0, 0]))] + [(0x2B1, bytes([0, 0, 0, 0, 0, 3 << 5, 0, 0]))]
  s = summary(fr, "flash", None)
  assert s["hud_frames"] == 5 and s["flash_frames"] == 3
  s = summary(fr, "tone", 3)
  assert s["hud_frames"] == 5 and s["tone_frames"] == 1


def test_request_file_has_time_source_and_tone(tmp_path):
  p = str(tmp_path / "h.json")
  H.request("drowsy", path=p, now=5.0)
  d = json.load(open(p))
  assert d == {"t": 5.0, "source": "drowsy", "tone": None}
  H.request("haptic_test", tone=2, path=p, now=6.0)
  assert json.load(open(p))["tone"] == 2


def test_a_buzz_has_no_gap_at_the_worst_timing():
  """A renewal reaches card late by: the writer's 20 Hz step, its offload tick, card's poll (its period plus one tick).
  The request must still be fresh then, or the flash flags drop out for a few frames in the middle of a buzz."""
  from openpilot.sunnypilot.canopy import drowsy, offload
  worst = drowsy.HAPTIC_RENEW_S + 1 / drowsy.HZ + offload.TICK_S + H.POLL_S + offload.TICK_S
  assert worst < H.FRESH_S - 0.1, f"worst renewal age {worst:.2f} s against {H.FRESH_S} s"
