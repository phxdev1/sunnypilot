"""Tap to park: one button on the comma screen that starts and ends Canopy Parking Mode.

A small pill at the bottom left, out of the banner's way. It writes a request on tmpfs
(/dev/shm/canopy/parking_request.json) that sunnypilot/canopy/parking.py reads on the planner side,
because the planner owns the mode: the button never assumes, it shows what the live file says and
its label follows. Tapping again while Parking Mode is on ends it.

It is shown onroad, up to SHOW_MAX_MPH: above that there is nothing to park, and a button that
silently does nothing is worse than no button. It steps aside for a real openpilot alert.
"""
import json
import os
import time

import pyray as rl

from openpilot.selfdrive.ui.mici.onroad.canopy_mode import CanopyMode
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.sunnypilot.canopy import banner
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget

REQ = os.path.join(banner.BANNER_DIR, "parking_request.json")
SHOW_MAX_MPH = 25.0
FONT_SIZE = 26
PAD_X = 20
HEIGHT = 48
SIDE_MARGIN = 16
BOTTOM_MARGIN = 23
MS_TO_MPH = 2.23694

PANEL = rl.Color(17, 20, 24, 225)          # Lantern surface
EDGE = rl.Color(255, 255, 255, 40)
EDGE_ON = rl.Color(255, 176, 46, 220)      # amber while Parking Mode is on
TEXT = rl.Color(240, 242, 245, 255)
TEXT_ON = rl.Color(255, 176, 46, 255)
IDLE = "Tap to park"
ON = "End parking"


class ParkingTap(Widget):
  def __init__(self):
    super().__init__()
    self._font = gui_app.font(FontWeight.SEMI_BOLD)
    self._mode = CanopyMode()
    self._on = False
    self._show = True
    self._blocked = False
    self._tapped = False
    self.set_visible(lambda: self._show)
    self.set_touch_valid_callback(lambda: self._show)
    self.set_click_callback(self._tap)

  def set_blocked(self, blocked: bool) -> None:
    """True while an openpilot alert is on screen: the button steps aside with the banner."""
    self._blocked = blocked

  def tapped(self) -> bool:
    """True once after a tap, so the road view does not also treat it as a tap to its own layout."""
    was, self._tapped = self._tapped, False
    return was

  def _update_state(self):
    self._on = self._mode.current()
    mph = None
    try:
      mph = float(ui_state.sm['carState'].vEgo) * MS_TO_MPH
    except Exception:
      mph = None
    moving = not ui_state.started or (mph is not None and mph >= SHOW_MAX_MPH)
    self._show = not moving and not self._blocked

  def place(self, rect: rl.Rectangle) -> rl.Rectangle:
    """Where the pill sits: bottom left of the camera view, level with the banner."""
    tw = measure_text_cached(self._font, self._text(), FONT_SIZE).x
    w = PAD_X * 2 + tw
    return rl.Rectangle(rect.x + SIDE_MARGIN, rect.y + rect.height - HEIGHT - BOTTOM_MARGIN, w, HEIGHT)

  def _text(self) -> str:
    return ON if self._on else IDLE

  def _tap(self):
    self._tapped = True
    try:
      os.makedirs(banner.BANNER_DIR, exist_ok=True)
      tmp = f"{REQ}.{os.getpid()}.tmp"
      with open(tmp, "w") as f:
        json.dump({"t": round(time.time(), 3)}, f, separators=(",", ":"))
      os.replace(tmp, REQ)
    except OSError:
      pass

  def _render(self, rect: rl.Rectangle):
    on = self._on
    rl.draw_rectangle_rounded(rect, 1.0, 16, PANEL)
    rl.draw_rectangle_rounded_lines_ex(rect, 1.0, 16, 2, EDGE_ON if on else EDGE)
    text = self._text()
    size = FONT_SIZE
    tw = measure_text_cached(self._font, text, size).x
    while tw > rect.width - PAD_X * 2 and size > 16:  # never clip a word: smaller type instead
      size -= 2
      tw = measure_text_cached(self._font, text, size).x
    rl.draw_text_ex(self._font, text, rl.Vector2(rect.x + (rect.width - tw) / 2, rect.y + (rect.height - size) / 2),
                    size, 0, TEXT_ON if on else TEXT)
