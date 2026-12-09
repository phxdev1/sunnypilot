import pytest


@pytest.fixture(autouse=True)
def _route_turn_writes_inline(monkeypatch):
  """On the car route_turn's writes run on a background thread (they must never stall modeld's loop);
  in tests they run inline so a test can read back what was written."""
  try:
    from openpilot.sunnypilot.canopy import route_turn_learn
  except Exception:
    yield
    return
  monkeypatch.setattr(route_turn_learn, "SYNC", True)
  yield
