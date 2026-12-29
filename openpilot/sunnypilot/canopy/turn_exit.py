"""Canopy turn exit (Mark, Dec 24: "I load up the steering and then it just lets go", "the return to straight still takes
way too much time"): two changes to the CarControl card sends to the Leaf, before Boost and the turn model see it.

Measured on Forge, 120 drives and drive 9b (/mnt/nvme/leaf-can/adhoc/9b):

HandYield. The Leaf's EPS drops LKAS for 2.6 to 4.7 s (steerFaultTemporary) under a strong hand: 0.03 faults/min hands off,
2/min at 2 to 2.5 Nm, 51/min at 3 to 3.5. With LKAS already off the rate at 3 to 3.5 Nm was about 15/min, so letting go first should
avoid most of them, not all. 2.5 Nm came at least 0.1 s before the fault in 96% of 226 faults (median 0.6 s). At 2.5 Nm the
Nissan controller has already scaled the limit to its 0.2 Nm floor, so little is given up. Yield: lateral off to the car at YIELD_NM
held YIELD_S, back once the hand has been under BACK_NM for BACK_S. The controller then starts from the wheel's own angle.

Unwind. The wheel turns at most about 90 deg/s under LKAS, at 1.0 and 2.0 Nm alike, so a 300 deg turn needs over 3 s to come back
and more torque cannot shorten it. In a known turn (turn_phase: route, map or habit) the command is held to the largest wheel angle
that can still be unwound at that rate before the car has come round. It only ever brings the command toward straight, never below
FLOOR of it, never past zero, and only under MAX_MS. The car's heading comes from turn_phase while it is fresh (entry), then from the
wheel and speed.

Any doubt or error passes the CarControl through unchanged. Off when OFF_YIELD / OFF_UNWIND exist (read once a second).
"""
import math
import os
import time

import numpy as np

from openpilot.sunnypilot.canopy import turn_phase
from openpilot.sunnypilot.canopy.offload import append_line
from openpilot.sunnypilot.canopy.steer_ratio import ANG, FRAC

OFF_YIELD = "/data/canopy/hand_yield_off"
OFF_UNWIND = "/data/canopy/turn_unwind_off"
LOG_PATH = "/data/canopy/turn_exit.jsonl"

YIELD_NM = 2.5
YIELD_S = 0.05
BACK_NM = 1.5
BACK_S = 0.15
YIELD_MAX_MS = 13.4      # 30 mph: above it the stock handling of a hand stays

RATE_DPS = 90.0 * 0.95   # the wheel's own limit, a little under
LAG_S = 0.3              # the wheel keeps going this long before it starts back
MARGIN_DEG = 8.0         # aim to be straight this much before the turn's size (maps read about that much long)
FLOOR = 0.6              # never less than this share of the command
MIN_CMD_DEG = 20.0
MAX_MS = 9.0
MAX_AGE_S = 10.0         # dead reckoning past the last fresh record at most this long
SR, WHEELBASE = 17.75, 2.7
DT_MAX = 0.1

_G = np.arange(0.0, 601.0)


def yaw_dps(v, wheel_deg):
  """Heading rate (deg/s) for a wheel angle (deg, >= 0) at v m/s, with the Leaf's measured ratio."""
  return np.degrees(v * np.tan(np.radians(wheel_deg / (SR * np.interp(wheel_deg, ANG, FRAC)))) / WHEELBASE)


_GAIN = np.concatenate([[0.0], np.cumsum(yaw_dps(1.0, _G[1:]))])   # heading gained unwinding from each angle, per v/rate


def cap_deg(remaining: float, v: float) -> float:
  """The largest wheel angle that can come back to straight within `remaining` degrees of heading."""
  return float(np.interp(max(remaining, 0.0) * RATE_DPS / max(v, 0.5), _GAIN, _G))


class HandYield:
  def __init__(self):
    self.yielding = False
    self.since = None

  def update(self, torque: float, v: float, now: float) -> bool:
    if not (math.isfinite(torque) and math.isfinite(v)):
      self.yielding, self.since = False, None
      return False
    if not self.yielding and v > YIELD_MAX_MS:
      self.since = None
      return False
    crossing = abs(torque) < BACK_NM if self.yielding else abs(torque) >= YIELD_NM
    if not crossing:
      self.since = None
      return self.yielding
    self.since = now if self.since is None else self.since
    if now - self.since >= (BACK_S if self.yielding else YIELD_S):
      self.yielding, self.since = not self.yielding, None
    return self.yielding


class Unwind:
  def __init__(self, phase_path=turn_phase.PATH):
    self.phase_path = phase_path
    self._clear()

  def _clear(self):
    self.ep = None
    self.side = 0
    self.target = 0.0
    self.heading = 0.0
    self.anchor_t = None
    self.prev_t = None

  def update(self, cmd: float, angle: float, v: float, now: float) -> float:
    """The command, held to what can still be unwound in time; unchanged outside a known turn."""
    if not (math.isfinite(cmd) and math.isfinite(angle) and math.isfinite(v)):
      self._clear()
      return cmd
    rec, _ = turn_phase.read(self.phase_path, now)
    if rec is not None and rec["phase"] == "entry":
      known = rec["side"] in (-1, 1) and rec["source"] in turn_phase.KNOWN_SOURCES and \
              math.isfinite(rec["target"]) and rec["target"] > 0.0 and math.isfinite(rec["heading"])
      if not known:
        self._clear()
        return cmd
      self.ep, self.side, self.target, self.heading, self.anchor_t = rec["ep"], rec["side"], rec["target"], rec["heading"], now
    elif rec is not None and self.ep is not None and (rec["ep"] != self.ep or rec["side"] == 0):
      self._clear()
      return cmd
    elif self.ep is not None:
      dt = now - self.prev_t if self.prev_t is not None else 0.0
      if not 0.0 <= dt <= DT_MAX or now - self.anchor_t > MAX_AGE_S:
        self._clear()
        return cmd
      self.heading += float(math.copysign(yaw_dps(v, abs(angle)), angle * self.side)) * dt
    self.prev_t = now
    if self.ep is None or v >= MAX_MS or cmd * self.side <= MIN_CMD_DEG:
      return cmd
    left = self.target - MARGIN_DEG - self.heading - float(yaw_dps(v, max(angle * self.side, 0.0))) * LAG_S
    mag = cmd * self.side
    return self.side * max(min(mag, cap_deg(left, v)), FLOOR * mag)


class TurnExit:
  def __init__(self, phase_path=turn_phase.PATH, off_yield=OFF_YIELD, off_unwind=OFF_UNWIND, log_path=LOG_PATH, clock=time.monotonic, offload=None):
    self.offload = offload
    if offload is not None:
      offload.every(1.0, self._refresh)      # canopy/offload.py: no disk in card's loop
    self.hand, self.unwind = HandYield(), Unwind(phase_path)
    self.off_yield, self.off_unwind, self.log_path, self.clock = off_yield, off_unwind, log_path, clock
    self.read_at = None
    self.yield_on = self.unwind_on = False
    self.was = (False, False)

  def _refresh(self):
    self.yield_on, self.unwind_on = not os.path.exists(self.off_yield), not os.path.exists(self.off_unwind)

  def _read(self, now):
    if self.offload is not None:
      return
    if self.read_at is not None and 0.0 <= now - self.read_at < 1.0:
      return
    self.read_at = now
    self._refresh()

  def _log(self, CS, cmd, out, yielding):
    held = out != cmd
    if (yielding, held) == self.was:
      return
    self.was = (yielding, held)
    try:
      rec = {"t": round(time.time(), 3), "yield": yielding, "hold": held, "cmd": round(cmd, 1), "out": round(out, 1),
             "angle": round(float(CS.steeringAngleDeg), 1), "tq": round(float(CS.steeringTorque), 2), "v": round(float(CS.vEgo), 2),
             "heading": round(self.unwind.heading, 1), "target": round(self.unwind.target, 1)}
      if self.offload is not None:
        self.offload.submit(append_line, self.log_path, rec)
      else:
        append_line(self.log_path, rec)
    except Exception:
      pass

  def shape(self, CS, CC):
    """The CarControl to use this frame: CC itself when nothing changes or anything goes wrong. Never raises."""
    try:
      now = self.clock()
      self._read(now)
      cmd, lat = float(CC.actuators.steeringAngleDeg), bool(CC.latActive)
      v = float(CS.vEgo)
      yielding = self.hand.update(float(CS.steeringTorque), v, now) and self.yield_on and lat
      out = self.unwind.update(cmd, float(CS.steeringAngleDeg), v, now)
      if not (self.unwind_on and lat) or not math.isfinite(out):
        out = cmd
      self._log(CS, cmd, out, yielding)
      if not yielding and out == cmd:
        return CC
      b = CC.as_builder()
      if yielding:
        b.latActive = False
        b.actuators.steeringAngleDeg = float(CS.steeringAngleDeg)
      else:
        b.actuators.steeringAngleDeg = out
      return b.as_reader()
    except Exception:
      return CC
