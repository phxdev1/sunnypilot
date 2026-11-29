"""Canopy parking state on the comma screen: is Parking Mode on, and how its path looks.

One mode, one look: wherever it started (his garage spot, a lot, or a tap on the screen), the path
stops looking like normal driving and turns to amber dashes, so he can tell at a glance that Parking
Mode is on. The state comes from the live file parking.py writes on tmpfs, checked twice a second
and read only when it changes. A file older than STALE_S counts as off.
"""
import json
import os
import time

import numpy as np
import pyray as rl

from openpilot.sunnypilot.canopy import banner
from openpilot.system.ui.lib.shader_polygon import draw_polygon

LIVE = os.path.join(banner.BANNER_DIR, "parking_live.json")
CHECK_S = 0.5
STALE_S = 5.0

AMBER = rl.Color(255, 176, 46, 200)
# (color, on px, off px) measured along the path's centre line on screen
LOOK = (AMBER, 44, 26)


class CanopyMode:
  def __init__(self):
    self._next = 0.0
    self._mt = None
    self._on = False
    self._t = 0.0

  def current(self) -> bool:
    """True while Parking Mode is on."""
    now = time.monotonic()
    if now >= self._next:
      self._next = now + CHECK_S
      try:
        m = os.path.getmtime(LIVE)
      except OSError:
        self._mt, self._on = None, False
      else:
        if m != self._mt:
          self._mt = m
          try:
            with open(LIVE) as f:
              self._on = bool(json.load(f).get("active"))
          except (OSError, ValueError):
            self._on = False
        self._t = time.time() - m
    return self._on and self._t < STALE_S


def dash_runs(pts: np.ndarray, on_px: float, off_px: float) -> list[np.ndarray]:
  """Split a ribbon polygon [L0..Lk-1, Rk-1..R0] into dash polygons along its centre line."""
  n = len(pts) // 2
  if n < 2:
    return []
  left, right = pts[:n], pts[n:][::-1]
  centre = (left + right) / 2
  d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(centre, axis=0), axis=1))])
  on = (d % (on_px + off_px)) < on_px
  runs, start = [], None
  for i in range(n):
    if on[i] and start is None:
      start = i
    if (not on[i] or i == n - 1) and start is not None:
      end = i + 1  # the first point past the dash closes it
      if end - start >= 2:
        runs.append(np.concatenate([left[start:end], right[start:end][::-1]]))
      start = None
  return runs


def draw_mode_path(rect: rl.Rectangle, pts: np.ndarray) -> None:
  color, on_px, off_px = LOOK
  for poly in dash_runs(pts, on_px, off_px):
    draw_polygon(rect, poly, color)
