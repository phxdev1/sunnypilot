"""card.py's turn model hook into CI.apply (turn_model.apply_led). Dec 17: the hook passed CI.apply a capnp builder,
the Nissan controller called actuators.as_builder() on it and card died on the first led frame.

The real controller needs opendbc, which wants Python 3.11; when this interpreter cannot import it the check runs in
one that can (CANOPY_OPENDBC_PY, or Forge's /opt/leaf-can/venv-op311)."""
import ast
import os
import subprocess
import sys
import types

import capnp
import pytest

from openpilot.sunnypilot.canopy import turn_model as tm
from openpilot.sunnypilot.canopy.turn_model import apply_led

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
CARD = os.path.join(REPO, "openpilot", "selfdrive", "car", "card.py")

SCHEMA = """@0xd3b7a1c2e4f50617;
struct CarControl {
  latActive @0 :Bool;
  actuators @1 :Actuators;
  struct Actuators {
    steeringAngleDeg @0 :Float32;
  }
}
"""


@pytest.fixture(scope="module")
def schema(tmp_path_factory):
  path = tmp_path_factory.mktemp("capnp") / "cc.capnp"
  path.write_text(SCHEMA)
  return capnp.load(str(path))


def reader(schema, angle=12.0):
  m = schema.CarControl.new_message()
  m.latActive = True
  m.actuators.steeringAngleDeg = angle
  return m.as_reader()


class NissanLikeCI:
  """What the Nissan controller does with CC: actuators.as_builder(), which only a reader has."""
  def __init__(self, fail_led=False, fail_all=False):
    self.fail_led = fail_led
    self.fail_all = fail_all
    self.seen = []

  def apply(self, c, c_sp, now_nanos):
    angle = c.actuators.steeringAngleDeg
    self.seen.append(angle)
    if self.fail_all or (self.fail_led and angle != 12.0):
      raise RuntimeError("controller")
    out = c.actuators.as_builder()
    return out, ["can"]


class Lead:
  def __init__(self, lead=5.0, raise_in_update=False):
    self.lead = lead
    self.raise_in_update = raise_in_update

  def update(self, CS, lat_active, cmd, boost=None, boost_nm=1.0):
    if self.raise_in_update:
      raise RuntimeError("model")
    return cmd + self.lead, boost_nm


def boost(nm=1.5):
  return types.SimpleNamespace(target=types.SimpleNamespace(LKAS_MAX_TORQUE=nm), grant_until=1e12, latched=False,
                               file_latched=False)


def real_model(tmp_path, lead=5.0):
  m = tm.TurnModel(weights_path=str(tmp_path / "w.json"), enable_path=str(tmp_path / "on"),
                   phase_path=str(tmp_path / "turn_phase"))
  m.update = Lead(lead).update
  return m


def test_led_frame_reaches_the_controller_as_a_reader(schema, tmp_path):
  CI, b = NissanLikeCI(), boost()
  out, can = apply_led(CI, None, reader(schema), None, 0, real_model(tmp_path), b)
  assert CI.seen == [17.0]
  assert out.steeringAngleDeg == 17.0 and can == ["can"]
  assert b.target.LKAS_MAX_TORQUE == 1.5   # Boost's grant untouched on a good frame


def test_no_lead_sends_card_own_carcontrol(schema, tmp_path):
  CI, CC = NissanLikeCI(), reader(schema)
  seen = []
  CI.apply = lambda c, *a: (seen.append(c), (None, []))[1]
  apply_led(CI, None, CC, None, 0, real_model(tmp_path, lead=0.0), boost())
  assert seen == [CC]


def test_model_exception_is_stock_for_the_frame(schema, tmp_path):
  CI, b = NissanLikeCI(), boost()
  out, can = apply_led(CI, None, reader(schema), None, 0, Lead(raise_in_update=True), b)
  assert CI.seen == [12.0] and can == ["can"]
  assert b.target.LKAS_MAX_TORQUE == 1.0 and b.grant_until == 0.0


def test_controller_failing_on_a_led_frame_resends_it_stock_and_latches(schema, tmp_path):
  CI, b, m = NissanLikeCI(fail_led=True), boost(), real_model(tmp_path)
  out, can = apply_led(CI, None, reader(schema), None, 0, m, b)
  assert CI.seen == [17.0, 12.0]
  assert out.steeringAngleDeg == 12.0 and can == ["can"]
  assert m.latched and m.why == "apply" and m.applied == 0.0
  assert b.target.LKAS_MAX_TORQUE == 1.0 and b.grant_until == 0.0


def test_builder_bug_never_escapes(schema, tmp_path, monkeypatch):
  """The Dec 17 crash itself: a builder sent to the controller. The frame still goes out, stock."""
  CC = reader(schema)
  real_as_builder = CC.as_builder

  class NoReader:
    def __init__(self):
      self.b = real_as_builder()

    def __getattr__(self, name):
      return getattr(self.b, name)

    def as_reader(self):
      return self.b   # the old hook: a builder reaches CI.apply

  wrapped = types.SimpleNamespace(actuators=CC.actuators, latActive=CC.latActive, as_builder=NoReader)
  CI, b, m = NissanLikeCI(), boost(), real_model(tmp_path)
  seen = []
  orig = CI.apply
  CI.apply = lambda c, *a: (seen.append(c), orig(c, *a))[1]
  out, can = apply_led(CI, None, wrapped, None, 0, m, b)
  assert len(seen) == 2 and seen[1] is wrapped
  assert m.latched and b.target.LKAS_MAX_TORQUE == 1.0


def test_controller_failing_on_card_own_carcontrol_still_raises(schema, tmp_path):
  with pytest.raises(RuntimeError):
    apply_led(NissanLikeCI(fail_all=True), None, reader(schema), None, 0, real_model(tmp_path), boost())


def test_card_sends_through_apply_led():
  tree = ast.parse(open(CARD, encoding="utf-8").read())
  fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "controls_update")
  calls = [n.func.id for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
  assert "apply_led" in calls
  assert "as_builder" not in ast.unparse(fn)


def _opendbc_python():
  """(python, PYTHONPATH) able to import the real Nissan controller, or None."""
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


def test_real_nissan_controller_takes_a_led_frame():
  found = _opendbc_python()
  if found is None:
    pytest.skip("no interpreter here can import opendbc's Nissan controller")
  py, path = found
  code = "from openpilot.sunnypilot.canopy.card_apply_check import run; ok, why = run(); print(why); raise SystemExit(0 if ok else 1)"
  proc = subprocess.run([py, "-c", code], env=dict(os.environ, PYTHONPATH=path), capture_output=True, text=True,
                        timeout=300, cwd=REPO)
  assert proc.returncode == 0, proc.stdout + proc.stderr[-2000:]
