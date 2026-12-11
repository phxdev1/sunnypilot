"""Canopy turn phase: where the current turn is, from modeld (turn_finish) to card (Boost).

modeld's DesireHelper writes one small JSON record to tmpfs every model frame while a turn is in its entry or return
phase, and once on every change otherwise; nothing is written on a straight. "why" says what began the phase
(turn_finish: "unwinding", "desire_off", "done", "timeout"), or is null. The record carries CLOCK_MONOTONIC, which
both processes share, so the reader can tell a fresh record from a stale one. A missing, unparsable or stale record
is no turn at all, so Boost falls back to stock if modeld stops writing.
"""
import json
import math
import os
import time

SHM_DIR = os.environ.get("CANOPY_BANNER_DIR", "/dev/shm/canopy")
PATH = os.path.join(SHM_DIR, "turn_phase")
STALE_S = 0.2
EVERY_FRAME = ("entry", "return")   # Boost may grant in these, so they must stay fresh
KNOWN_SOURCES = ("route", "map", "habit")   # the bare default target is not a known turn


class TurnPhaseWriter:
  def __init__(self, path: str = PATH, clock=time.monotonic):
    self.path = path
    self.clock = clock
    self._last = None

  def publish(self, episode, side, phase, target, source, heading, desire, why=None) -> None:
    """Never raises. Writes every frame in entry and return, once per change otherwise, nothing while idle."""
    try:
      key = (episode, side, phase, source, bool(desire))
      if phase not in EVERY_FRAME and key == self._last:
        return
      if self._last is None and side == 0:
        return
      rec = {"t": round(self.clock(), 4), "ep": int(episode), "side": int(side), "phase": str(phase),
             "target": round(float(target), 1), "source": str(source), "heading": round(float(heading), 1),
             "desire": bool(desire), "why": None if why is None else str(why)}
      parent = os.path.dirname(self.path)
      if parent:
        os.makedirs(parent, exist_ok=True)
      tmp = f"{self.path}.tmp"
      with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(rec, separators=(",", ":")))
      os.replace(tmp, self.path)
      self._last = None if side == 0 else key
    except Exception:
      pass


def read(path: str = PATH, now: float | None = None) -> tuple[dict | None, str]:
  """(record, why): the record only when it is fresh and well formed, else (None, "stale" | "missing" | "bad")."""
  try:
    with open(path, encoding="utf-8") as f:
      rec = json.loads(f.read(512))
  except FileNotFoundError:
    return None, "missing"
  except Exception:
    return None, "bad"
  try:
    t = float(rec["t"])
    now = time.monotonic() if now is None else now
    if not math.isfinite(t) or not (0.0 <= now - t <= STALE_S):
      return None, "stale"
    rec["side"] = int(rec["side"])
    rec["target"] = float(rec["target"])
    rec["heading"] = float(rec["heading"])
    rec["ep"] = int(rec["ep"])
    if not isinstance(rec.get("phase"), str) or not isinstance(rec.get("source"), str) or \
       not isinstance(rec.get("desire"), bool):
      return None, "bad"
  except Exception:
    return None, "bad"
  return rec, "ok"
