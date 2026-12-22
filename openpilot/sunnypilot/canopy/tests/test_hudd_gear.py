"""Tests for canopy/hudd.py's /hud "gear": the phone's switch to the camera in reverse reads it. Display only."""
import pytest

pytest.importorskip("openpilot.cereal")

from opendbc.car.structs import car  # noqa: E402
from openpilot.sunnypilot.canopy import hudd  # noqa: E402

G = car.CarState.GearShifter


@pytest.mark.parametrize("g, letter", [(G.park, "P"), (G.reverse, "R"), (G.neutral, "N"), (G.drive, "D"), (G.low, "D"),
                                       (G.brake, "D"), (G.eco, "D"), (G.sport, "D"), (G.manumatic, "D"), (G.unknown, None)])
def test_every_gear_reads_as_one_letter(g, letter):
  assert hudd.gear_letter(g) == letter


def test_the_real_carstate_enum_reads_the_same():
  cs = car.CarState.new_message()
  cs.gearShifter = G.reverse
  assert hudd.gear_letter(cs.gearShifter) == "R"


def test_anything_odd_is_null_not_a_crash():
  assert hudd.gear_letter(None) is None
  assert hudd.gear_letter("warp") is None


def test_a_gear_change_goes_out_at_once():
  base = {"v": 2, "mph": 0.0, "gear": "D"}
  sent = {"frame": dict(base), "t": 10.0}
  assert not hudd.hud_due(sent, dict(base), 10.05)
  assert hudd.hud_due(sent, dict(base, gear="R"), 10.05)
