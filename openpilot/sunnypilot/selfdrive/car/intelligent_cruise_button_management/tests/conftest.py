"""The controller imports Params and messaging for the car; neither is needed to test it. Stub them only when
their compiled parts (libparams_c.so, msgq) are not built here (Forge); on a built tree the real ones load."""
import importlib
import sys
import types


def _stub_if_unbuilt(name: str, **attrs) -> None:
  try:
    importlib.import_module(name)
  except (OSError, ImportError):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod


class _Params:
  def __init__(self, *a, **k):
    pass

  def get_bool(self, *a, **k):
    return False

  def get(self, key, *a, return_default=False, **k):
    return 0 if return_default else None


_stub_if_unbuilt("openpilot.common.params", Params=_Params)
try:
  importlib.import_module("openpilot.cereal.messaging")
except ImportError:
  # msgq not built: a stand-in for its names so the real messaging module loads (no sockets are used)
  msgq = types.ModuleType("msgq")
  msgq.__getattr__ = lambda name: type(name, (Exception,), {})
  sys.modules["msgq"] = msgq
  importlib.import_module("openpilot.cereal.messaging")
