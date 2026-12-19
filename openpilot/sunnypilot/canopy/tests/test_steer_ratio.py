"""Tests for canopy/steer_ratio.py: identity on the highway and on unsignalled bends, the Leaf's measured ratio in signalled
turns, only ever less angle."""
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from openpilot.sunnypilot.canopy import steer_ratio as sr
from openpilot.sunnypilot.canopy.steer_ratio import ANG, FRAC, LIN, wheel_from_linear

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


def test_identity_under_20_deg():
  for d in (0.0, 0.3, -5.0, 12.5, -19.99, 20.0, -20.0):
    assert wheel_from_linear(d) == d


def test_measured_points():
  # each knot: the single-ratio angle maps onto the wheel angle the Leaf needs
  for a, f, lin in zip(ANG[1:], FRAC[1:], LIN[1:], strict=True):
    assert wheel_from_linear(lin) == pytest.approx(a, abs=1e-6)
    assert wheel_from_linear(-lin) == pytest.approx(-a, abs=1e-6)
    assert a == pytest.approx(lin * f)


def test_a_250_deg_junction_command_loses_about_30_deg():
  # what the study saw: 18.2 vs about 16 at a tight turn is roughly 35 deg of overshoot at 250 deg
  out = wheel_from_linear(250.0)
  assert 215.0 < out < 225.0


def test_odd_symmetric_monotone_continuous_and_only_toward_zero():
  x = np.linspace(-700.0, 700.0, 28001)
  y = np.array([wheel_from_linear(float(v)) for v in x])
  assert np.allclose(y, -np.array([wheel_from_linear(float(-v)) for v in x]))
  assert np.all(np.diff(y) > 0)                      # never reverses or stalls the wheel
  assert np.max(np.abs(np.diff(y))) < 0.06          # no step anywhere (grid is 0.05 deg)
  assert np.all(np.abs(y) <= np.abs(x) + 1e-9)       # never more angle than stock
  assert np.all(np.sign(y) == np.sign(x))            # never past zero
  assert np.all(np.abs(y) >= FRAC[-1] * np.abs(x) - 1e-9)


def test_beyond_the_table_holds_the_last_ratio():
  assert wheel_from_linear(800.0) == pytest.approx(800.0 * FRAC[-1])


def test_non_finite_passes_through():
  assert math.isnan(wheel_from_linear(float("nan")))
  assert wheel_from_linear(float("inf")) == float("inf")


def test_enabled_only_for_nissan_and_without_the_off_file(tmp_path):
  off = tmp_path / "steer_ratio_off"
  assert sr.enabled("nissan", str(off))
  assert not sr.enabled("toyota", str(off))
  off.write_text("1")
  assert not sr.enabled("nissan", str(off))


def test_rack_only_on_a_signalled_turn():
  r = sr.Rack()
  assert r.update(250.0, False) == 250.0            # a plain bend: unchanged however tight
  assert r.update(10.0, True) == 10.0               # blinker at a small angle latches
  assert r.update(250.0, False) == wheel_from_linear(250.0)   # held through the turn after the blinker cancels
  assert r.update(-300.0, False) == wheel_from_linear(-300.0)
  assert r.update(15.0, False) == 15.0              # back under 20 deg, blinker off: lets go
  assert r.update(250.0, False) == 250.0


def test_rack_never_switches_past_20_deg():
  r = sr.Rack()
  assert r.update(120.0, True) == 120.0             # blinker first lit mid-bend: that turn stays uncorrected
  r.update(5.0, True)
  r.reset()                                         # lateral went off
  assert r.update(120.0, False) == 120.0


def test_rack_command_never_steps():
  # any blinker pattern: consecutive outputs differ no more than the table's own slope allows
  rng = np.random.default_rng(0)
  x = np.concatenate([np.linspace(0, 400, 4000), np.linspace(400, -400, 8000), np.linspace(-400, 0, 4000)])
  for _ in range(20):
    r = sr.Rack()
    blink = rng.random(len(x)) < rng.random()
    y = np.array([r.update(float(a), bool(b)) for a, b in zip(x, blink, strict=True)])
    assert np.max(np.abs(np.diff(y))) <= np.max(np.abs(np.diff(x))) + 1e-9


def _opendbc_python():
  """(python, PYTHONPATH) able to import opendbc, or None (Forge's system python is 3.10)."""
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


# the real LatControlAngle with the real Leaf VehicleModel: the ratio applies to Nissan only, after the
# VehicleModel and before the angle offset
_REAL = r"""
import math, types
from opendbc.car.nissan.interface import CarInterface
from opendbc.car.nissan.values import CAR
from opendbc.car.vehicle_model import VehicleModel
from openpilot.selfdrive.controls.lib import latcontrol_angle as la
from openpilot.sunnypilot.canopy.steer_ratio import wheel_from_linear

CP = CarInterface.get_non_essential_params(CAR.NISSAN_LEAF)
VM = VehicleModel(CP)
VM.update_params(1.0, 17.75)
params = types.SimpleNamespace(roll=0.0, angleOffsetDeg=-1.2)
cs = types.SimpleNamespace(vEgo=5.0, steeringAngleDeg=0.0, steeringPressed=False, leftBlinker=False, rightBlinker=False)
lac = la.LatControlAngle(CP, None, None, 0.01)
assert lac.leaf_rack is not None

# a plain bend, no blinker: the stock angle at every curvature
for curv in (0.0005, -0.01, 0.06, -0.12, 0.2):
  lin = math.degrees(VM.get_steer_from_curvature(-curv, cs.vEgo, 0.0))
  _, out, _ = lac.update(True, cs, VM, params, False, curv, None, False, 0.2)
  assert abs(out - (lin - 1.2)) < 1e-9, (curv, out, lin)

# a signalled junction: blinker on into the turn, cancelled once the wheel is past 20 deg
cs.leftBlinker = True
for curv in (0.0, 0.0005, 0.06, 0.12, 0.2):
  lin = math.degrees(VM.get_steer_from_curvature(-curv, cs.vEgo, 0.0))
  _, out, log = lac.update(True, cs, VM, params, False, curv, None, False, 0.2)
  assert abs(out - (wheel_from_linear(lin) - 1.2)) < 1e-9, (curv, out, lin)
  assert abs(log.steeringAngleDesiredDeg - out) < 1e-3   # float32 in the log
  if abs(lin) >= 20:
    assert abs(out + 1.2) < abs(lin)
    cs.leftBlinker = False
_, out, _ = lac.update(False, cs, VM, params, False, 0.2, None, False, 0.2)
assert out == cs.steeringAngleDeg
assert not lac.leaf_rack.on                            # lateral off lets go

CP.brand = "toyota"
lac = la.LatControlAngle(CP, None, None, 0.01)
assert lac.leaf_rack is None
cs.leftBlinker = True
lac.update(True, cs, VM, params, False, 0.0, None, False, 0.2)
lin = math.degrees(VM.get_steer_from_curvature(-0.12, cs.vEgo, 0.0))
_, out, _ = lac.update(True, cs, VM, params, False, 0.12, None, False, 0.2)
assert abs(out - (lin - 1.2)) < 1e-9
print("ok")
"""


def test_real_latcontrol_angle_with_the_leaf_vehicle_model():
  found = _opendbc_python()
  if found is None:
    pytest.skip("no interpreter here can import opendbc")
  py, path = found
  proc = subprocess.run([py, "-c", _REAL], env=dict(os.environ, PYTHONPATH=path), capture_output=True, text=True,
                        timeout=300, cwd=REPO)
  assert proc.returncode == 0, proc.stdout + proc.stderr[-2000:]
