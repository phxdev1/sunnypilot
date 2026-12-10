"""Canopy route turn on the comma screen (state written by sunnypilot/canopy/route_turn.py).

While the route leans the model's turn intent, a small soft arrow sits on the right edge of the
camera view (left, right, keep left, keep right) with the feet to the maneuver under it, and
nothing else. It fades in and out, never covers a real openpilot alert, and is gone whenever
route turn is off, since route turn then writes none. Checked twice a second.
"""
import math
import time

import raylib_nb as rl

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.sunnypilot.canopy import route_turn
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget

CHECK_S = 0.5
SIZE = 64          # panel width
ARROW = 22         # half the arrow's reach
THICK = 6
HEAD = 11
FONT_SIZE = 22
PAD = 10
SIDE_MARGIN = 16

PANEL = rl.Color(17, 20, 24, 200)        # Lantern surface
INK = rl.Color(240, 242, 245, 230)
SOFT = rl.Color(240, 242, 245, 170)


def feet_text(ft: int) -> str:
  return f"{int(round(ft / 10.0) * 10)} ft"


class CanopyRouteArrow(Widget):
  def __init__(self):
    super().__init__()
    self._font = gui_app.font(FontWeight.SEMI_BOLD)
    self._alpha = FirstOrderFilter(0.0, 0.2, 1 / gui_app.target_fps)
    self._next_check = 0.0
    self._cur: tuple[str, int] | None = None
    self._shown: tuple[str, int] | None = None
    self._blocked = False

  def set_blocked(self, blocked: bool):
    """True while an openpilot alert is on screen: the arrow steps aside."""
    self._blocked = blocked

  def _update_state(self):
    now = rl.get_time()
    if now >= self._next_check:
      self._next_check = now + CHECK_S
      self._cur = route_turn.live(wall=time.time())
      if self._cur is not None:
        self._shown = self._cur
    self._alpha.update(1.0 if self._cur is not None and not self._blocked else 0.0)

  def _render(self, rect: rl.Rectangle):
    if self._alpha.x < 0.02 or self._shown is None:
      return
    a = self._alpha.x
    desire, ft = self._shown

    def fade(c: rl.Color) -> rl.Color:
      return rl.Color(c.r, c.g, c.b, int(c.a * a))

    text = feet_text(ft)
    tw = measure_text_cached(self._font, text, FONT_SIZE).x
    w = max(SIZE, tw + PAD * 2)
    h = SIZE + FONT_SIZE + PAD
    x = rect.x + rect.width - w - SIDE_MARGIN
    y = rect.y + (rect.height - h) / 2
    rl.draw_rectangle_rounded(rl.Rectangle(x, y, w, h), 0.35, 12, fade(PANEL))

    # stem up from the bottom, then out to the side: flat for a turn, on a slant for a keep
    s = -1.0 if desire.endswith("Left") else 1.0
    cx, cy = x + w / 2 - s * ARROW * 0.35, y + SIZE / 2 + 4
    base, bend = rl.Vector2(cx, cy + ARROW), rl.Vector2(cx, cy)
    ux, uy = (s, 0.0) if desire.startswith("turn") else (s * math.sqrt(0.5), -math.sqrt(0.5))
    end = rl.Vector2(cx + ux * (ARROW - HEAD * 0.5), cy + uy * (ARROW - HEAD * 0.5))
    rl.draw_line_ex(base, bend, THICK, fade(INK))
    rl.draw_line_ex(bend, end, THICK, fade(INK))
    rl.draw_circle_v(bend, THICK / 2, fade(INK))
    tip = rl.Vector2(end.x + ux * HEAD, end.y + uy * HEAD)
    p1 = rl.Vector2(end.x - uy * HEAD, end.y + ux * HEAD)
    p2 = rl.Vector2(end.x + uy * HEAD, end.y - ux * HEAD)
    rl.draw_triangle_fan([tip, p1, p2], 3, fade(INK))  # raylib draws one winding only: give it both
    rl.draw_triangle_fan([tip, p2, p1], 3, fade(INK))

    rl.draw_text_ex(self._font, text, rl.Vector2(x + (w - tw) / 2, y + SIZE - 2), FONT_SIZE, 0, fade(SOFT))
