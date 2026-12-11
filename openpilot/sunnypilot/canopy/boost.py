"""Canopy Boost: extra Leaf steering torque, only on the way into a known slow turn.

opendbc's Nissan carcontroller reads CarControllerParams.LKAS_MAX_TORQUE every frame when it
builds the LKAS message (stock is 1.0 Nm, the CAN field takes 0..2.55). card.py runs in the
same process as that controller, so setting the class attribute here changes the very next
frame.

Stock 1.0 Nm is the normal state. Boost (Mark, Dec 10: "boost is the keyword, it should always
fail back to the lower setting") is a grant that has to be earned again every frame, and only
when all of these are positively true:
  - the level is above 1 (/data/canopy/boost_level, or the older /data/canopy/assist_level;
    boost_level wins when both exist; 1..5 maps to 1.0..2.0 Nm), read at most READ_S ago
  - no EPS fault latch, in memory or in the latch file
  - lateral is active
  - a turn is under way with a known size (route, map arms or habit; the bare default is not),
    from a turn_phase record under 0.2 s old, in its entry phase (before ENTRY_FRAC of the
    turn, not unwinding) with the turn desire still on
  - the driver has not pushed on the wheel in the last PUSH_S; a push held longer than PUSH_S
    ends Boost for the rest of that turn
  - the car is rolling (MIN_MS): no extra torque against a tyre that is not turning (a red light
    with the blinker on is a turn's entry too)
  - the speed is under MAX_MPH by the panda's own measure: the highest mean rear wheel speed
    over the panda's 0.12 s sample window, plus LOOKAHEAD_S of acceleration. The Leaf's carstate
    leaves wheelSpeeds at 0 and puts that mean in vEgoRaw (route 59: wheelSpeeds 0 in every
    frame), so vEgoRaw it is, or vEgo if that is higher
Anything missing, stale, unparsable or raising is stock. A grant lasts GRANT_S: card.py calls
expire_grant() right before every CI.apply, so the controller sees stock once update() stops
renewing it, whatever the reason.

If the EPS reports a temperature fault while we are set above stock we latch back to stock for
LATCH_HOLD_S, in a file so a restart cannot clear it: a hot motor is not a place to keep leaning.
Boost on/off and turn phase changes go to boost.jsonl; assist_torque.jsonl is left as it was.
"""
import collections
import json
import math
import os
import time

from openpilot.sunnypilot.canopy import turn_phase

FEATURE = "boost"
CFG_PATH = "/data/canopy/boost_level"
LEGACY_CFG_PATH = "/data/canopy/assist_level"
LOG_PATH = "/data/canopy/boost.jsonl"
LATCH_PATH = "/data/canopy/assist_latch"  # holds the wall time of the last fault latch
LATCH_HOLD_S = 3600.0  # a latch survives restarts for this long, then re-arms by itself
STOCK_NM = 1.0
MAX_NM = 2.0
LEVEL_MIN = 1
LEVEL_MAX = 5
MAX_MPH = 18.0         # the panda allows the Leaf 2 Nm under 20 mph; 2 mph of room
MIN_MS = 1.0           # turn_finish's MOVING_MS: under this the car is waiting, not turning
MPH_TO_MS = 0.44704
PANDA_WINDOW_S = 0.12  # the panda judges the highest of its last 6 rear wheel samples at 50 Hz
LOOKAHEAD_S = 0.3      # and we may be this far ahead of it by the time it sees the boosted message
GRANT_S = 0.1
PUSH_S = 0.1
PUSH_NM = 1.0          # driver torque against the turn this hard counts as a push (the Leaf's STEER_THRESHOLD)
READ_S = 0.2           # level and latch files are re-read this often
DT = 0.01


def level_to_nm(level: int) -> float:
  """Level 1 is stock; each step adds a quarter Nm up to 2.0 at level 5."""
  try:
    level = int(round(level))
  except Exception:
    level = LEVEL_MIN
  level = max(LEVEL_MIN, min(LEVEL_MAX, level))
  return round(STOCK_NM + 0.25 * (level - LEVEL_MIN), 4)


def _read_one(path: str) -> int:
  try:
    with open(path, encoding="utf-8") as f:
      level = float(f.read().strip())
    if not math.isfinite(level):
      return LEVEL_MIN
  except Exception:
    return LEVEL_MIN
  return max(LEVEL_MIN, min(LEVEL_MAX, int(round(level))))


def read_level(path: str = CFG_PATH, legacy_path: str | None = LEGACY_CFG_PATH) -> int:
  """The configured level, 1..5. boost_level wins whenever it exists, even unreadable (then 1);
  without it, the older assist_level. Missing, empty or unparsable means level 1."""
  if legacy_path is not None and not os.path.lexists(path):
    return _read_one(legacy_path)
  return _read_one(path)


def write_level(level: int, path: str = CFG_PATH, legacy_path: str | None = LEGACY_CFG_PATH) -> None:
  """Persist a level, clamped to 1..5, atomically, to boost_level and the older assist_level. Never raises."""
  for p in (path, legacy_path):
    if p is None:
      continue
    try:
      level = max(LEVEL_MIN, min(LEVEL_MAX, int(round(level))))
      parent = os.path.dirname(p)
      if parent:
        os.makedirs(parent, exist_ok=True)
      tmp = f"{p}.tmp"
      with open(tmp, "w", encoding="utf-8") as f:
        f.write(f"{level}\n")
      os.replace(tmp, p)
    except Exception:
      pass


def _nissan_params():
  try:
    from opendbc.car.nissan.values import CarControllerParams
    return CarControllerParams
  except Exception:
    return None


def expire_grant(boost, now: float | None = None) -> None:
  """card.py, every frame right before CI.apply: stock unless update() renewed the grant within GRANT_S. Never raises."""
  try:
    now = time.monotonic() if now is None else now
    if now < boost.grant_until and STOCK_NM <= boost.target.LKAS_MAX_TORQUE <= MAX_NM:
      return
  except Exception:
    pass
  try:
    boost.target.LKAS_MAX_TORQUE = STOCK_NM
  except Exception:
    pass
  try:
    boost.grant_until = 0.0
  except Exception:
    pass


class Boost:
  def __init__(self, cfg_path=CFG_PATH, log_path=LOG_PATH, target=None, latch_path=LATCH_PATH,
               legacy_cfg_path=LEGACY_CFG_PATH, phase_path=turn_phase.PATH, clock=time.monotonic):
    self.cfg_path = cfg_path
    self.legacy_cfg_path = legacy_cfg_path
    self.latch_path = latch_path
    self.phase_path = phase_path
    self.log_path = log_path
    self.now = time.time          # wall clock, for the latch file
    self.clock = clock            # monotonic, for freshness and the grant
    self.level = LEVEL_MIN
    self.file_latched = True      # nothing read yet: not true until read
    self.read_at = None
    self.latched = False
    self.grant_until = 0.0
    self.on = False
    self.why = "start"
    self.phase_key = None
    self.done_ep = None           # the turn episode Boost has ended for: stays stock until the next one
    self.push_since = None
    self.push_at = None
    self.wheel = collections.deque(maxlen=max(1, int(round(PANDA_WINDOW_S / DT))))
    self.target = _nissan_params() if target is None else target

  # ---- inputs ----

  def _latch_fresh(self) -> bool:
    """A latch written within LATCH_HOLD_S. Unreadable counts as latched: fail toward stock."""
    try:
      with open(self.latch_path, encoding="utf-8") as f:
        t = float(f.read().strip())
    except FileNotFoundError:
      return False
    except Exception:
      return True
    if not math.isfinite(t):
      return True
    return self.now() - t < LATCH_HOLD_S

  def _write_latch(self) -> None:
    try:
      parent = os.path.dirname(self.latch_path)
      if parent:
        os.makedirs(parent, exist_ok=True)
      tmp = f"{self.latch_path}.tmp"
      with open(tmp, "w", encoding="utf-8") as f:
        f.write(f"{self.now():.3f}\n")
      os.replace(tmp, self.latch_path)
    except Exception:
      pass

  def _read_files(self, now: float) -> None:
    if self.read_at is not None and 0.0 <= now - self.read_at < READ_S:
      return
    self.read_at = None
    self.level = read_level(self.cfg_path, self.legacy_cfg_path)
    self.file_latched = self._latch_fresh()
    self.read_at = now

  def _log(self, rec: dict) -> None:
    try:
      parent = os.path.dirname(self.log_path)
      if parent:
        os.makedirs(parent, exist_ok=True)
      rec = {"t": round(time.time(), 3), **rec}
      with open(self.log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    except Exception:
      pass

  # ---- the grant ----

  def _judge(self, CS, lat_active: bool, now: float) -> tuple[str | None, dict | None]:
    """(None, phase record) when Boost is earned this frame, else (the first reason it is not, record or None)."""
    if not (self.read_at is not None and 0.0 <= now - self.read_at <= READ_S):
      return "stale", None
    if self.level <= LEVEL_MIN:
      return "level", None
    if self.latched or self.file_latched:
      return "latch", None
    if lat_active is not True:
      return "lat", None

    rec, why = turn_phase.read(self.phase_path, now)
    if rec is None:
      return ("stale" if why == "stale" else "phase"), None
    key = (rec["ep"], rec["phase"])
    if key != self.phase_key:
      self.phase_key = key
      self._log({"event": "phase", "ep": rec["ep"], "phase": rec["phase"], "side": rec["side"],
                 "target": rec["target"], "source": rec["source"], "heading": rec["heading"], "level": self.level})
    side = rec["side"]
    if side == 0 or rec["phase"] == "none":
      return "phase", rec
    if side not in (-1, 1) or rec["source"] not in turn_phase.KNOWN_SOURCES or \
       not (math.isfinite(rec["target"]) and rec["target"] > 0.0):
      return "target", rec
    if rec["phase"] != "entry" or rec["desire"] is not True:
      return "phase", rec
    if self.done_ep == rec["ep"]:
      return "push", rec

    # the driver on the wheel: steeringPressed, or driver torque against the turn (left positive)
    tq = float(CS.steeringTorque)
    if not math.isfinite(tq):
      return "stale", rec
    push = bool(CS.steeringPressed) or tq * side < -PUSH_NM
    if push:
      self.push_since = now if self.push_since is None else self.push_since
      self.push_at = now
      if now - self.push_since > PUSH_S:
        self.done_ep = rec["ep"]
      return "push", rec
    self.push_since = None
    if self.push_at is not None and now - self.push_at <= PUSH_S:
      return "push", rec

    # the panda's speed: the highest mean rear wheel speed over its window, plus a little acceleration
    v_panda = max(self.wheel) if len(self.wheel) == self.wheel.maxlen else float("nan")
    a = float(CS.aEgo)
    if not (math.isfinite(v_panda) and math.isfinite(a)):
      return "stale", rec
    if v_panda + max(0.0, a) * LOOKAHEAD_S >= MAX_MPH * MPH_TO_MS:
      return "speed", rec
    if self.wheel[-1] < MIN_MS:
      return "stopped", rec
    return None, rec

  def update(self, CS, lat_active: bool) -> float:
    """Once per card frame, before CI.apply. Returns the LKAS torque limit written (stock on any doubt)."""
    now = None
    try:
      now = self.clock()
      try:
        raw, v_ego = float(CS.vEgoRaw), float(CS.vEgo)
        if math.isfinite(raw) and math.isfinite(v_ego):
          self.wheel.append(max(raw, v_ego))
        else:
          self.wheel.clear()
      except Exception:
        self.wheel.clear()
      self._read_files(now)

      # A fault while we are set above stock latches back to stock, whether or not lateral is
      # active right now, and the latch is written to a file so a restart cannot clear it.
      if CS.steerFaultTemporary and self.level > LEVEL_MIN and not self.latched:
        self._log({"event": "fault_latch", "level": self.level, "nm": level_to_nm(self.level),
                   "v": round(float(CS.vEgo), 2), "lat_active": bool(lat_active)})
        self.latched = True
        self._write_latch()

      why, rec = self._judge(CS, lat_active, now)
      nm = min(MAX_NM, max(STOCK_NM, level_to_nm(self.level))) if why is None else STOCK_NM
      if nm <= STOCK_NM:
        why = why or "level"
      self._set(nm, why, rec, CS, now)
      return nm
    except Exception:
      self._fail(now)
      return STOCK_NM

  def _set(self, nm: float, why: str | None, rec: dict | None, CS, now: float) -> None:
    boosted = nm > STOCK_NM
    if boosted != self.on:
      ctx = {"ep": rec["ep"], "heading": rec["heading"], "target": rec["target"], "source": rec["source"]} if rec else {}
      if boosted:
        self._log({"event": "boost_on", "level": self.level, "nm": nm, "mph": round(float(CS.vEgo) / MPH_TO_MS, 1), **ctx})
      else:
        self._log({"event": "boost_off", "why": why, "mph": round(float(CS.vEgo) / MPH_TO_MS, 1), **ctx})
      self.on = boosted
    self.why = why
    self.grant_until = now + GRANT_S if boosted else 0.0
    if self.target is not None:
      self.target.LKAS_MAX_TORQUE = nm

  def _fail(self, now) -> None:
    self.grant_until = 0.0
    try:
      if self.target is not None:
        self.target.LKAS_MAX_TORQUE = STOCK_NM
    except Exception:
      pass
    if self.on:
      self.on = False
      self._log({"event": "boost_off", "why": "exception"})
    self.why = "exception"
