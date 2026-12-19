"""Canopy steer ratio: the Leaf's rack is quicker past 20 deg of wheel than the one ratio paramsd learns.

openpilot turns desired curvature into a wheel angle with one steer ratio (paramsd, about 17.7 on this car). paramsd
only learns under 45 deg of wheel (its linear region), mostly at highway speed. Measured on Forge from every recorded
drive (114 drives, Nov 25 to Dec 17 2026, wheel angle vs yaw-rate and GPS-bearing curvature through openpilot's own
VehicleModel, /opt/leaf-sp/steer-ratio/measure.py) the Leaf's effective ratio is 18.3 under 20 deg, 17.2 at 20-45,
16.2 at 80-120, 15.5 at 200-260 and 14.5 past 400, the same on every drive within about 2%. With one ratio a tight
junction command comes out 10-15% too deep (about 35 deg at 250 deg of wheel).

wheel_from_linear() maps the single-ratio angle onto the measured curve: FRAC is the measured ratio over 17.75 (the
ratio the controller used on those drives), taking the higher of the IMU and GPS readings in each band so the
correction is the smaller of the two. Under 20 deg it is the identity, so lane keeping and highway steering are
untouched. It only ever brings the angle toward zero, never past it, and never by more than 1 - FRAC[-1].
Off when OFF_PATH exists (read once when controlsd starts).

v2: Rack applies the table only on a signalled turn. On plain bends Canopy's model already asks for too little in
the tight ones (160-390 deg of wheel, 3-5 m/s), and v1 made those shorter: bend |peak error| p90 15.6 -> 23.4 deg
over 112 recorded bends. The blinker is on at the apex of 80% of engaged junction passes and 1% of bends.
"""
import math
import os

import numpy as np

OFF_PATH = "/data/canopy/steer_ratio_off"
ANG = (0., 20., 32., 62., 100., 140., 180., 230., 290., 360., 460.)        # wheel angle, deg
FRAC = (1.0, 1.0, .975, .92, .91, .90, .885, .875, .865, .855, .815)      # Leaf ratio / single ratio there
LIN = tuple(a / f for a, f in zip(ANG, FRAC, strict=True))                 # the single-ratio angle for each


def wheel_from_linear(deg: float) -> float:
  """The wheel angle for the Leaf's rack, from the angle the single-ratio VehicleModel gave (deg, signed)."""
  a = abs(deg)
  if not math.isfinite(a) or a <= LIN[1]:
    return deg
  out = a * FRAC[-1] if a >= LIN[-1] else float(np.interp(a, LIN, ANG))
  return math.copysign(out, deg)


def enabled(brand: str, path: str = OFF_PATH) -> bool:
  return brand == "nissan" and not os.path.exists(path)


class Rack:
  """wheel_from_linear on a signalled turn only. It latches while the wheel is under LIN[1] (where the table is the
  identity) with a blinker on, and lets go once the wheel is back under LIN[1] with both blinkers off. Both switches
  happen where the table changes nothing, so the command never steps. A blinker first lit past LIN[1] (mid-bend)
  leaves that turn uncorrected."""

  def __init__(self):
    self.on = False

  def update(self, deg: float, blinker: bool) -> float:
    if not abs(deg) > LIN[1]:
      self.on = bool(blinker)
    return wheel_from_linear(deg) if self.on else deg

  def reset(self):
    self.on = False
