"""Every service name canopy subscribes to or publishes must exist in cereal.

The display loop died the whole drive on Nov 26 because hudd's SubMaster asked for "liveCalibration" after openpilot renamed the struct
to extrinsicsCalibration: SubMaster raises KeyError, the pump daemon thread ended, and /health showed frame_age_s: null with no error
anywhere. This test reads the names out of the source instead of trusting them, and checks that the pump now survives a raising step.
"""
import ast
from pathlib import Path

import pytest

from openpilot.sunnypilot.canopy import keepalive

CANOPY = Path(__file__).resolve().parents[1]
OPENPILOT = Path(__file__).resolve().parents[3]
SERVICES = OPENPILOT / "cereal" / "services.py"

CLIENTS = ("SubMaster", "PubMaster", "sub_sock", "pub_sock")

# the canopy modules that build a client at all: checked so a new one cannot slip past requested_names unnoticed
SUBSCRIBERS = ("drowsy.py", "haptic_test.py", "hudd.py", "light_probe.py", "livevideo.py", "sentry.py", "sentry_clip.py")
CALIBRATION_SUBSCRIBERS = ("hudd.py", "light_probe.py")   # livevideo reads only the encoder's stream


def service_names() -> set[str]:
  """The keys of cereal/services.py's _services dict, read from the AST: no capnp, no import of the cereal package."""
  tree = ast.parse(SERVICES.read_text())
  for node in tree.body:
    if not isinstance(node, (ast.Assign, ast.AnnAssign)):
      continue
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    if not any(isinstance(t, ast.Name) and t.id == "_services" for t in targets):
      continue
    assert isinstance(node.value, ast.Dict), "services.py's _services is not a dict literal any more: update this test"
    names = {k.value for k in node.value.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    assert len(names) > 50, "only %d service names read out of services.py: the parse went wrong" % len(names)
    return names
  raise AssertionError("no _services dict in %s" % SERVICES)


def requested_names(path: Path) -> list[tuple[str, int, str]]:
  """Every string literal in the list handed to a SubMaster/PubMaster/sub_sock/pub_sock call: (module, line, name)."""
  out = []
  tree = ast.parse(path.read_text())
  for node in ast.walk(tree):
    if not isinstance(node, ast.Call) or not node.args:
      continue
    fn = node.func
    called = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else None
    if called not in CLIENTS:
      continue
    first = node.args[0]
    if isinstance(first, ast.Name):  # a module constant such as hudd's _GPS: resolved at runtime, not a literal
      continue
    if isinstance(first, ast.Constant) and isinstance(first.value, str):   # sub_sock("name"): one service, a bare string
      out.append((path.name, node.lineno, first.value))
      continue
    if not isinstance(first, (ast.List, ast.Tuple, ast.Set)):
      continue
    for elt in first.elts:
      if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
        out.append((path.name, node.lineno, elt.value))
  return out


def test_services_are_readable():
  names = service_names()
  assert "extrinsicsCalibration" in names
  assert "liveCalibration" not in names, "the rename this test exists for was reverted in cereal"


def test_every_canopy_service_name_exists():
  known = service_names()
  found = []
  for path in sorted(CANOPY.glob("*.py")):
    found += requested_names(path)
  assert found, "no SubMaster/PubMaster call found in canopy: has the test stopped looking in the right place?"
  missing = [(m, line, name) for m, line, name in found if name not in known]
  assert not missing, "stale service names in canopy (not in cereal/services.py): " + ", ".join(
    "%s:%d %s" % (m, line, name) for m, line, name in missing)


def test_client_modules_are_all_inspected():
  """The check above only sees modules whose call holds a literal list of names. Assert the set of modules that build a client is the set we expect, and
  that each of them yielded names, so a new module (or one that switches to a module constant argument) fails here instead of going unchecked."""
  built = set()
  for path in sorted(CANOPY.glob("*.py")):
    if requested_names(path) or _calls_a_client(path):
      built.add(path.name)
  assert built == set(SUBSCRIBERS), "canopy modules that build a SubMaster/PubMaster changed: %s. Add the new one to SUBSCRIBERS so its service names " \
                                   "are checked against cereal." % sorted(built)
  for name in SUBSCRIBERS:
    assert requested_names(CANOPY / name), "%s: no service name literal read out of it, so the check is blind there" % name


def _calls_a_client(path: Path) -> bool:
  """True if the module calls any of CLIENTS, even with an argument requested_names cannot read (a name, a dict, no arg)."""
  for node in ast.walk(ast.parse(path.read_text())):
    if isinstance(node, ast.Call):
      fn = node.func
      called = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else None
      if called in CLIENTS:
        return True
  return False


@pytest.mark.parametrize("mod", CALIBRATION_SUBSCRIBERS)
def test_calibration_subscriptions_use_the_renamed_service(mod):
  """liveCalibration became extrinsicsCalibration in cereal: every canopy subscriber must ask for the name that exists."""
  names = [(m, line, name) for m, line, name in requested_names(CANOPY / mod) if name in ("liveCalibration", "extrinsicsCalibration")]
  assert names, "%s no longer subscribes to a calibration service: check the SubMaster it builds" % mod
  assert all(name == "extrinsicsCalibration" for _, _, name in names), "%s still asks for liveCalibration" % mod


def test_health_shows_the_pump_error():
  text = (CANOPY / "hudd.py").read_text()
  assert '"pump_err": _pump["err"]' in text, "/health no longer reports the display loop's last error"
  assert "keepalive.keep_alive(_pump_frames" in text, "pump no longer retries through keep_alive"


def test_health_shows_the_light_probe_error():
  """The colour read is a second display thread with the same hazard: it must retry and say why it stopped."""
  text = (CANOPY / "hudd.py").read_text()
  assert '"light_err": _LIGHT["err"]' in text, "/health no longer reports the colour read's last error"
  assert "keepalive.keep_alive(_light_probe_frames" in text, "the colour read no longer retries through keep_alive"


def test_keep_alive_keeps_the_error_and_retries():
  class Stop(Exception):
    pass

  state = {}
  ran = []

  def step():
    ran.append(1)
    raise KeyError("liveCalibration")

  def sleep(_s):
    if len(ran) >= 3:
      raise Stop()

  with pytest.raises(Stop):
    keepalive.keep_alive(step, sleep, state)
  assert len(ran) == 3, "the loop did not go again after the exceptions"
  assert "liveCalibration" in state["err"]


def test_keep_alive_sleeps_the_short_interval():
  class Stop(Exception):
    pass

  slept = []

  def sleep(s):
    slept.append(s)
    raise Stop()

  def step():
    raise RuntimeError("frame loop blew up")

  state = {}
  with pytest.raises(Stop):
    keepalive.keep_alive(step, sleep, state)
  assert slept == [2.0]
  assert "frame loop blew up" in state["err"] and len(state["err"]) <= 200
