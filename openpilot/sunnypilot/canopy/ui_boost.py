"""Canopy: the Boost row on Settings > Steering.

The sunnypilot option stepper, except the value lives in /data/canopy/boost_level (read/written
through canopy/boost.py) instead of Params, so the parameter key is never touched. That
keeps the level out of params_keys.h and readable by card.py without a rebuild.
"""
from openpilot.sunnypilot.canopy.boost import LEVEL_MAX, LEVEL_MIN, read_level, write_level
from openpilot.system.ui.sunnypilot.widgets.list_view import ListItemSP
from openpilot.system.ui.sunnypilot.widgets.option_control import OptionControlSP

TITLE = "Boost"
DESCRIPTION = ("Extra steering push into a known turn below 18 mph, and back out of it while the wheel lags. "
               "1 is stock (off). It drops back to stock once the wheel is back, when you hold the wheel, and "
               "for the rest of the drive if the steering faults while boosted.")


class BoostControlSP(OptionControlSP):
  """A 1-5 stepper backed by the canopy level file. param_key is unused and never read."""

  def __init__(self):
    super().__init__("", LEVEL_MIN, LEVEL_MAX)

  def _load_value(self) -> int:
    return read_level()

  def _store_value(self, value: int):
    write_level(value)

  def refresh(self):
    self.current_value = read_level()

  def get_displayed_value(self) -> str:
    return "1 (stock)" if self.current_value == LEVEL_MIN else str(self.current_value)


def boost_item_sp() -> ListItemSP:
  return ListItemSP(title=TITLE, description=DESCRIPTION, action_item=BoostControlSP(), inline=False)
