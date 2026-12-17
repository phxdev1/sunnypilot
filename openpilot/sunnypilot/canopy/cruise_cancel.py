"""Canopy cruise cancel: plannerd (TurnSlow) asks controlsd to press ProPILOT's CANCEL.

controlsd already sends CANCEL whenever CC.cruiseControl.cancel is set (the Nissan carcontroller hands it to ICBM's
interface, which puts CANCEL_BUTTON on CRUISE_THROTTLE); route drives show the car drops cruise 0.05-0.08 s after.
plannerd writes one small JSON record to tmpfs every frame it wants the cancel, with CLOCK_MONOTONIC, which both
processes share. controlsd cancels only while a record is under STALE_S old: a missing, unparsable or stale record
is no cancel, so nothing is pressed if plannerd stops writing.
"""
import json
import math
import os
import time

SHM_DIR = os.environ.get("CANOPY_BANNER_DIR", "/dev/shm/canopy")
PATH = os.path.join(SHM_DIR, "cruise_cancel")
STALE_S = 0.15   # plannerd runs at 20 Hz


def request(turn: int, path: str = PATH, clock=time.monotonic) -> None:
  """Ask for CANCEL this frame. Never raises."""
  try:
    parent = os.path.dirname(path)
    if parent:
      os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
      f.write(json.dumps({"t": round(clock(), 4), "turn": int(turn)}, separators=(",", ":")))
    os.replace(tmp, path)
  except Exception:
    pass


def wanted(path: str = PATH, now: float | None = None) -> bool:
  """True only for a fresh, well formed request. Never raises."""
  try:
    with open(path, encoding="utf-8") as f:
      rec = json.loads(f.read(256))
    t = float(rec["t"])
    int(rec["turn"])
    now = time.monotonic() if now is None else now
    return math.isfinite(t) and 0.0 <= now - t <= STALE_S
  except Exception:
    return False
