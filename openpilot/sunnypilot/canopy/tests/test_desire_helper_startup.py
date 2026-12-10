"""modeld builds DesireHelper() at startup. Dec 9: route_turn's lead-in pointed at a BlinkerIntent.lanes_now that the
rejected lane-change commit took with it, so DesireHelper() raised and modeld never started. The canopy tests used
stand-ins, so nothing built the real one. This builds the real DesireHelper with the real Canopy modules.

Only the compiled params library is stubbed when it is not built (Forge); everything else is the code the car runs."""
import importlib
import sys
import types

import pytest


def _stub_params_if_needed():
  try:
    importlib.import_module("openpilot.common.params")
    return
  except OSError:
    pass  # libparams_c.so not built here

  class Params:
    def __init__(self, *a, **k):
      pass

    def get_bool(self, *a, **k):
      return False

    def get(self, key, *a, return_default=False, **k):
      return 0 if return_default else None  # numeric keys read with return_default (LaneTurnValue, AutoLaneChangeTimer)

    def put_bool(self, *a, **k):
      pass

    def put(self, *a, **k):
      pass

  mod = types.ModuleType("openpilot.common.params")
  mod.Params = Params
  sys.modules["openpilot.common.params"] = mod


@pytest.fixture
def desire_helper_cls():
  try:
    _stub_params_if_needed()
    dh = importlib.import_module("openpilot.selfdrive.controls.lib.desire_helper")
  except ModuleNotFoundError as e:  # opendbc_repo not checked out
    pytest.skip(f"needs the car libraries: {e}")
  return dh.DesireHelper


def test_desire_helper_builds_with_the_real_canopy_modules(desire_helper_cls):
  d = desire_helper_cls()
  assert d.route_turn is not None and d.blinker_intent is not None
  assert callable(d.route_turn.lanes)  # the lead-in is wired to the real helper


def test_a_missing_canopy_helper_never_stops_modeld_starting(desire_helper_cls, monkeypatch):
  from openpilot.sunnypilot.canopy import blinker_intent
  monkeypatch.delattr(blinker_intent.BlinkerIntent, "lanes_now")
  d = desire_helper_cls()
  assert d.route_turn is not None and d.route_turn.lanes is None  # lead-in off, modeld up


def test_a_blinker_turn_ends_when_the_car_has_come_around(desire_helper_cls):
  """Dec 9: the Leaf's blinker stays on after the corner, so the lane turn kept saying turn into the other lane."""
  import math
  from types import SimpleNamespace
  from openpilot.cereal import log
  d = desire_helper_cls()
  d.lane_turn_controller.enabled = True
  d.lane_turn_controller.lane_turn_value = 20.0 * 0.44704
  d.lane_turn_controller.read_params = lambda: None
  d.lane_turn_controller.update_params = lambda: None

  def cs():
    return SimpleNamespace(vEgo=4.0, leftBlinker=False, rightBlinker=True, leftBlindspot=False, rightBlindspot=False,
                           steeringPressed=False, steeringTorque=0.0, steeringAngleDeg=-120.0, brakePressed=False,
                           gasPressed=False, standstill=False)

  desires = []
  for i in range(int(8.0 / 0.05)):
    d.update(cs(), True, 0.0, yaw_rate=math.radians(-25.0))
    desires.append(d.desire)
  assert desires[0] == log.Desire.turnRight
  first_none = desires.index(log.Desire.none)
  assert 2.5 <= first_none * 0.05 <= 3.5          # 75 deg at 25 deg/s, not "until the blinker cancels"
  assert all(x == log.Desire.none for x in desires[first_none:])   # blinker still on: stays off


def test_a_map_turn_of_120_holds_the_desire_until_the_car_points_down_the_exit(desire_helper_cls):
  """Mark, Dec 9: "Not every turn is 90 degrees." The map's exit road sizes the turn, not a fixed 75 deg."""
  import math
  from types import SimpleNamespace
  from openpilot.cereal import log
  d = desire_helper_cls()
  assert d.turn_geo is not None
  asked = []
  d.turn_geo.target = lambda lat, lon, hdg, side, route=None, habit=None: asked.append((lat, side)) or (120.0, "map")
  d.lane_turn_controller.enabled = True
  d.lane_turn_controller.lane_turn_value = 20.0 * 0.44704
  d.lane_turn_controller.read_params = lambda: None
  d.lane_turn_controller.update_params = lambda: None

  def cs():
    return SimpleNamespace(vEgo=4.0, leftBlinker=False, rightBlinker=True, leftBlindspot=False, rightBlindspot=False,
                           steeringPressed=False, steeringTorque=0.0, steeringAngleDeg=-120.0, brakePressed=False,
                           gasPressed=False, standstill=False)

  desires = []
  for _ in range(int(8.0 / 0.05)):
    d.update(cs(), True, 0.0, gps=(33.4, -111.9, 0.0), yaw_rate=math.radians(-25.0))
    desires.append(d.desire)
  first_none = desires.index(log.Desire.none)
  assert 4.2 <= first_none * 0.05 <= 4.8          # 112 deg at 25 deg/s
  assert asked == [(33.4, -1)] and d.turn_finish.source == "map"


def test_upstream_turn_repulse_gaps_do_not_restart_the_turn_count(desire_helper_cls):
  """Upstream (Dec 2026) drops a turn desire for one frame every turn_repulse frames. Turn finish must count the
  car's rotation across those gaps, or a short repulse period would hold the desire through the whole turn."""
  import math
  from types import SimpleNamespace
  from openpilot.cereal import log
  d = desire_helper_cls()
  d.turn_repulse = 20
  d.lane_turn_controller.enabled = True
  d.lane_turn_controller.lane_turn_value = 20.0 * 0.44704
  d.lane_turn_controller.read_params = lambda: None
  d.lane_turn_controller.update_params = lambda: None

  def cs():
    return SimpleNamespace(vEgo=4.0, leftBlinker=False, rightBlinker=True, leftBlindspot=False, rightBlindspot=False,
                           steeringPressed=False, steeringTorque=0.0, steeringAngleDeg=-120.0, brakePressed=False,
                           gasPressed=False, standstill=False)

  desires = []
  for _ in range(int(8.0 / 0.05)):
    d.update(cs(), True, 0.0, yaw_rate=math.radians(-25.0))
    desires.append(d.desire)
  gaps = [i for i, x in enumerate(desires[:40]) if x == log.Desire.none]
  assert gaps == [19, 39]                          # upstream's repulse frames are still there
  last_turn = max(i for i, x in enumerate(desires) if x == log.Desire.turnRight)
  assert 2.5 <= (last_turn + 1) * 0.05 <= 3.5      # still 75 deg at 25 deg/s
