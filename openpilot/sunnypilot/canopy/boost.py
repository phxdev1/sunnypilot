"""Canopy Boost: extra Leaf steering torque into a known slow turn, and back out of it.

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
    from a turn_phase record under 0.2 s old, either
      - in its entry phase (before ENTRY_FRAC of the turn, not unwinding) with the turn desire
        still on, or
      - in its return phase (from the first sign of unwinding or the desire ending), for at most
        RETURN_S per turn, while the wheel is still more than RETURN_LAG_DEG further round than
        the command and more than RETURN_MIN_DEG off centre. Route 5a (Mark, Dec 10 evening:
        "the wheel doesn't return fast enough"): unwinding at stock, the wheel was >5 deg behind
        the command in 51% of frames, p90 89 deg. Once the wheel is within RETURN_MIN_DEG of
        centre the return is over for that turn
  - the driver has not pushed on the wheel in the last PUSH_S; a push held longer than PUSH_S,
    in any phase, ends Boost for the rest of that turn. A push is driver torque against the turn over PUSH_NM;
    torque with the turn (a hand helping) and steeringPressed alone never are. Routes 64-77 (Mark, Dec 17: "only a
    real push cancels"): steeringPressed had ended Boost for the turn in 62% of lagging entry frames, mostly on a
    hand helping the wheel round. Slow turns, wheel following, no override sign: torque against the turn held
    0.15 s p50 -0.71, p95 0.88, p99 1.12 Nm; with an override sign (lateral dropping, the opposite blinker, the
    wheel coming back while the command holds) the run's peak p50 0.94, p95 2.16 Nm. They overlap, so PUSH_NM sits
    just over the resting p99
  - steeringPressed is off this frame. A hand on the wheel pauses Boost (stock, so the Nissan controller's own
    press scaling starts from stock) and Boost comes back once it eases; only a push ends it for the turn. Every
    steerFaultTemporary on routes 64-77 began with the driver at about 4 Nm, pressed, mostly with the turn; boosting
    through the press there latched Boost off 11 times in the replay
  - the car is rolling (MIN_MS): no extra torque against a tyre that is not turning (a red light
    with the blinker on is a turn's entry too)
  - the speed is under MAX_MPH by the panda's own measure: the highest mean rear wheel speed
    over the panda's 0.12 s sample window, plus LOOKAHEAD_S of acceleration. The Leaf's carstate
    leaves wheelSpeeds at 0 and puts that mean in vEgoRaw (route 59: wheelSpeeds 0 in every
    frame), so vEgoRaw it is, or vEgo if that is higher
Every slow turn (Mark, Dec 17: "fix turns"): ~80% of turn misses were the wheel not reaching the command on the
way in, and with a known size required, routes 76/77 at level 5 logged 12 boost_on in ~20 turns. So a turn's entry
also earns Boost without a known size (the slow path), on the same rules as above (level, latch, lateral, fault,
push, rolling, panda speed), while the wheel is behind the command, toward the turn, by more than LEAD_DEG
(LEAD_OFF_DEG once on) and a turn is under way: the command at least TURN_CMD_DEG off centre, or at least
HINT_CMD_DEG with the blinker on that side or a turn_phase turn (blinker, route or habit desire) toward it. Routes
64-74 under 18 mph: |command| >= 15 deg was 85% of turn frames and 2.7% of the rest. A slow turn lasts until the
command has been under END_DEG for END_S, or a turn begins the other way; a push held over PUSH_S ends Boost for
the rest of it, on both paths. It is an entry while the command is within PEAK_DROP_DEG (or PEAK_DROP_FRAC) of the
turn's largest so far and has not fallen FALL_DEG within FALL_S; never while turn_phase says a turn is unwinding, done or returning, or while the wheel is
still more than RETURN_MIN_DEG round the other way. The return stays on the known path only. Without the command,
the wheel angle or the driver torque there is no slow path.
Anything missing, stale, unparsable or raising is stock. A grant lasts GRANT_S: card.py calls
expire_grant() right before every CI.apply, so the controller sees stock once update() stops
renewing it, whatever the reason.

Any steerFaultTemporary frame is stock. A fault counts toward the latch only when its first frame
came while Boost was actually applied (the limit the last LKAS message was built with was above
stock), with lateral active and above FAULT_MIN_MS; anything else is logged as fault_ignored
(route 5a: one fault at drive start, 0.68 m/s, lateral off, latched Boost off for the whole
drive). A counted fault lasting over FAULT_LONG_S, or FAULT_COUNT counted onsets within
FAULT_WINDOW_S, latches to stock for the rest of the drive (card runs only onroad, so the
in-memory latch ends with the drive) and writes the latch file, which holds for LATCH_HOLD_S so
a restart mid-drive cannot clear it.
Boost on/off, turn phase changes, the return's start/done/timeout and faults go to boost.jsonl;
assist_torque.jsonl is left as it was.
"""
import collections
import math
import os
import time

from openpilot.sunnypilot.canopy import turn_phase
from openpilot.sunnypilot.canopy.offload import append_line

FEATURE = "boost"
CFG_PATH = "/data/canopy/boost_level"
LEGACY_CFG_PATH = "/data/canopy/assist_level"
LOG_PATH = "/data/canopy/boost.jsonl"
LATCH_PATH = "/data/canopy/assist_latch"  # holds the wall time of the last fault latch
LATCH_HOLD_S = 600.0   # a latch survives restarts for this long, then re-arms by itself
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
PUSH_S = 0.15          # a push held this long ends Boost for the turn
PUSH_NM = 1.25         # driver torque against the turn over this is a push (resting hand held 0.15 s: p99 1.12)
READ_S = 0.2           # level and latch files are re-read this often
BG_STALE_S = 1.0       # read by the offload thread: this old at most, else stock (a busy disk takes 0.3 s)
RETURN_S = 4.0         # the return phase grants for at most this long per turn
RETURN_LAG_DEG = 3.0   # the wheel further round than the command by more than this: still lagging
RETURN_MIN_DEG = 10.0  # the wheel this close to centre: the return is done
FAULT_MIN_MS = 2.0     # a fault under this speed is not counted (a start-up fault)
FAULT_LONG_S = 0.3     # a counted fault longer than this latches
FAULT_COUNT = 2        # this many counted onsets
FAULT_WINDOW_S = 60.0  # within this long latch
FAULT_LOG_S = 10.0     # fault_ignored is logged at most this often
TURN_CMD_DEG = 15.0    # the slow path: a command this far off centre is a turn
HINT_CMD_DEG = 5.0     # or this far with the blinker or a turn desire toward it
LEAD_DEG = 3.0         # the command further round than the wheel by more than this: the wheel is lagging
LEAD_OFF_DEG = 1.0     # once on, until the wheel is within this of the command
END_DEG = 5.0          # a slow turn ends once the command has been under this
END_S = 1.0            # for this long
PEAK_DROP_DEG = 5.0    # the slow path's entry: the command within this of the turn's largest so far
PEAK_DROP_FRAC = 0.1   # or this share of it, whichever is more (a 200 deg command wobbles more than 5)
FALL_DEG = 3.0         # and not falling: down more than this
FALL_S = 0.2           # over this long is the command coming back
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


def _round1(x):
  try:
    return round(float(x), 1)
  except Exception:
    return None


def _round(CS, name):
  return _round1(getattr(CS, name, None))


def _nissan_params():
  try:
    from opendbc.car.nissan.values import CarControllerParams
    return CarControllerParams
  except Exception:
    return None


def pushes(torque: float, side: int) -> bool:
  """The driver pushing against a turn toward side (+1 left, -1 right): torque against it over PUSH_NM."""
  return torque * side < -PUSH_NM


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
               legacy_cfg_path=LEGACY_CFG_PATH, phase_path=turn_phase.PATH, clock=time.monotonic, offload=None):
    self.offload = offload        # canopy/offload.py: all disk work on its thread, none in card's loop
    self.snap = None              # (level, file_latched, read at), replaced whole by that thread
    self.stale_s = READ_S if offload is None else BG_STALE_S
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
    self.ret_ep = None            # the turn whose return Boost is in, since ret_start
    self.ret_start = None
    self.ret_over = None          # the turn whose return is done or timed out
    self.path_on = None           # the path Boost is on by
    self.slow_side = 0            # the slow path's turn under way: +1 left, -1 right, 0 none
    self.slow_ep = 0
    self.slow_quiet = None        # since when the command has been under END_DEG
    self.slow_peak = 0.0          # the slow turn's largest |command| so far
    self.slow_recent = collections.deque(maxlen=max(1, int(round(FALL_S / DT))))   # |command| over FALL_S
    self.slow_done = None         # the slow turn a push has ended Boost for
    self.slow_push_since = None
    self.slow_push_at = None
    self.slow_lead = math.nan     # this frame: how far the command leads the wheel into the slow turn
    self.path = None              # "known" or "slow": which path granted this frame
    self.fault_prev = False
    self.fault_since = None       # onset of the counted fault under way
    self.fault_onsets = collections.deque()
    self.fault_logged_at = None
    self.wheel = collections.deque(maxlen=max(1, int(round(PANDA_WINDOW_S / DT))))
    self.target = _nissan_params() if target is None else target
    if offload is not None:
      offload.every(READ_S, self._refresh)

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

  def _refresh(self) -> None:
    """On the offload thread. The time is from before the read, so a slow disk makes it older, never fresher."""
    at = self.clock()
    self.snap = (read_level(self.cfg_path, self.legacy_cfg_path), self._latch_fresh(), at)

  def _read_files(self, now: float) -> None:
    if self.offload is not None:
      snap = self.snap
      if snap is not None:
        self.level, self.file_latched, self.read_at = snap
      return
    if self.read_at is not None and 0.0 <= now - self.read_at < READ_S:
      return
    self.read_at = None
    self.level = read_level(self.cfg_path, self.legacy_cfg_path)
    self.file_latched = self._latch_fresh()
    self.read_at = now

  def _log(self, rec: dict) -> None:
    rec = {"t": round(time.time(), 3), **rec}
    if self.offload is not None:
      self.offload.submit(append_line, self.log_path, rec)
    else:
      append_line(self.log_path, rec)

  # ---- the grant ----

  def _judge(self, CS, lat_active: bool, now: float, cmd) -> tuple[str | None, dict | None]:
    """(None, phase record) when Boost is earned this frame, else (the first reason it is not, record or None)."""
    self.path = None
    if not (self.read_at is not None and 0.0 <= now - self.read_at <= self.stale_s):
      return "stale", None
    if self.level <= LEVEL_MIN:
      return "level", None
    if self.latched or self.file_latched:
      return "latch", None
    if lat_active is not True:
      return "lat", None
    if CS.steerFaultTemporary:
      return "fault", None

    rec, why = turn_phase.read(self.phase_path, now)
    self._slow_turn(CS, now, cmd, rec)
    if rec is None:
      return self._slow(CS, now, None, "stale" if why == "stale" else "phase")
    key = (rec["ep"], rec["phase"])
    if key != self.phase_key:
      self.phase_key = key
      self._log({"event": "phase", "ep": rec["ep"], "phase": rec["phase"], "why": rec.get("why"), "side": rec["side"],
                 "target": rec["target"], "source": rec["source"], "heading": rec["heading"], "level": self.level})
    side = rec["side"]
    if side == 0 or rec["phase"] == "none":
      return self._slow(CS, now, rec, "phase")
    if side not in (-1, 1) or rec["source"] not in turn_phase.KNOWN_SOURCES or \
       not (math.isfinite(rec["target"]) and rec["target"] > 0.0):
      return self._slow(CS, now, rec, "target")
    # the driver pushing, anywhere in the turn: torque against the turn (left positive) over PUSH_NM. Held longer
    # than PUSH_S, Boost is over for the rest of the turn, the return included. Torque with the turn never is.
    tq = float(CS.steeringTorque)
    if not math.isfinite(tq):
      return "stale", rec
    if pushes(tq, side):
      self.push_since = now if self.push_since is None else self.push_since
      self.push_at = now
      if now - self.push_since > PUSH_S:
        self.done_ep = rec["ep"]
    else:
      self.push_since = None
    pushing = self.push_at is not None and 0.0 <= now - self.push_at <= PUSH_S

    ret = rec["phase"] == "return"
    if not (ret or (rec["phase"] == "entry" and rec["desire"] is True)):
      return self._slow(CS, now, rec, "phase")
    if self.done_ep == rec["ep"]:
      return "push", rec
    if ret:
      if self.ret_over == rec["ep"]:
        return self._slow(CS, now, rec, "return_over")
      if self.ret_ep != rec["ep"]:
        self.ret_ep, self.ret_start = rec["ep"], now
        self._log({"event": "return_start", "ep": rec["ep"], "why": rec.get("why"),
                   "angle": _round(CS, "steeringAngleDeg"), "cmd": _round1(cmd)})
      if now - self.ret_start > RETURN_S:
        self.ret_over = rec["ep"]
        self._log({"event": "return_timeout", "ep": rec["ep"], "angle": _round(CS, "steeringAngleDeg"),
                   "cmd": _round1(cmd)})
        return "return_timeout", rec
    if pushing:
      return "push", rec

    why = self._speed(CS)
    if why is not None:
      return why, rec

    if ret:
      angle = float(getattr(CS, "steeringAngleDeg", math.nan))
      cmd_ = math.nan if cmd is None else float(cmd)
      if not (math.isfinite(angle) and math.isfinite(cmd_)):
        return "angle", rec
      if abs(angle) <= RETURN_MIN_DEG:
        self.ret_over = rec["ep"]
        self._log({"event": "return_done", "ep": rec["ep"], "angle": round(angle, 1), "cmd": round(cmd_, 1),
                   "s": round(now - self.ret_start, 2)})
        return "return_done", rec
      if (angle - cmd_) * side <= RETURN_LAG_DEG:
        return self._slow(CS, now, rec, "caught_up")
    self.path = "known"
    return None, rec

  def _speed(self, CS) -> str | None:
    """None when the panda's own speed is under the cap and the car is rolling, else why not."""
    # the panda's speed: the highest mean rear wheel speed over its window, plus a little acceleration
    v_panda = max(self.wheel) if len(self.wheel) == self.wheel.maxlen else float("nan")
    a = float(CS.aEgo)
    if not (math.isfinite(v_panda) and math.isfinite(a)):
      return "stale"
    if v_panda + max(0.0, a) * LOOKAHEAD_S >= MAX_MPH * MPH_TO_MS:
      return "speed"
    if self.wheel[-1] < MIN_MS:
      return "stopped"
    return None

  def _slow_turn(self, CS, now: float, cmd, rec: dict | None) -> None:
    """Every frame: the slow path's turn under way (self.slow_lead: how far the command leads the wheel toward it,
    nan when there is none this frame), its episode, and the driver's pushes in it. A push that ended Boost on one
    path ends it on the other for the same turn."""
    self.slow_lead = math.nan
    try:
      cmd = math.nan if cmd is None else float(cmd)
      angle = float(CS.steeringAngleDeg)
      tq = float(CS.steeringTorque)
    except Exception:
      return
    if not (math.isfinite(cmd) and math.isfinite(angle) and math.isfinite(tq)):
      return
    side = 1 if cmd > 0.0 else -1
    mag = abs(cmd)
    blinker = getattr(CS, "leftBlinker" if side > 0 else "rightBlinker", False) is True
    desire = rec is not None and rec["side"] == side and rec["phase"] in ("entry", "exit")
    turn = mag >= TURN_CMD_DEG or (mag >= HINT_CMD_DEG and (blinker or desire))
    if turn and side != self.slow_side:
      self.slow_side, self.slow_ep, self.slow_quiet = side, self.slow_ep + 1, None
      self.slow_push_since = self.slow_push_at = None
      self.slow_peak = 0.0
      self.slow_recent.clear()
    if self.slow_side == 0:
      return
    if mag < END_DEG:
      self.slow_quiet = now if self.slow_quiet is None else self.slow_quiet
      if now - self.slow_quiet >= END_S:
        self.slow_side, self.slow_quiet = 0, None
        return
    else:
      self.slow_quiet = None
    # the same turn on both paths: a turn_phase turn toward this side, still on its way in
    same = rec is not None and rec["side"] == self.slow_side and rec["phase"] in ("entry", "exit")
    if pushes(tq, self.slow_side):
      self.slow_push_since = now if self.slow_push_since is None else self.slow_push_since
      self.slow_push_at = now
      if now - self.slow_push_since > PUSH_S:
        self.slow_done = self.slow_ep
        if same:
          self.done_ep = rec["ep"]
    else:
      self.slow_push_since = None
    if same and self.done_ep == rec["ep"]:
      self.slow_done = self.slow_ep
    if side != self.slow_side:
      return
    self.slow_peak = max(self.slow_peak, mag)
    self.slow_recent.append(mag)
    # winding in: the command near the largest it has been this turn and not falling. Coming out (the command
    # falling back, turn_phase says so, or the wheel still round the other way) is no entry.
    winding_in = mag >= self.slow_peak - max(PEAK_DROP_DEG, PEAK_DROP_FRAC * self.slow_peak) and \
                 mag >= max(self.slow_recent) - FALL_DEG
    out = (rec is not None and rec["phase"] in ("unwinding", "done", "return")) or angle * side < -RETURN_MIN_DEG
    if turn and winding_in and not out:
      self.slow_lead = (cmd - angle) * side

  def _slow(self, CS, now: float, rec: dict | None, why: str) -> tuple[str | None, dict | None]:
    """The slow path, where the known path has no turn to boost: (None, rec) when granted, else the known path's
    reason unless a slow turn is under way, then the slow path's own."""
    if not math.isfinite(self.slow_lead):
      return why, rec
    if self.slow_done == self.slow_ep or \
       (self.slow_push_at is not None and 0.0 <= now - self.slow_push_at <= PUSH_S):
      return "push", rec
    speed = self._speed(CS)
    if speed is not None:
      return speed, rec
    if self.slow_lead <= (LEAD_OFF_DEG if self.on and self.path_on == "slow" else LEAD_DEG):
      return "caught_up", rec
    self.path = "slow"
    return None, rec

  def _latch(self, why: str, CS) -> None:
    self._log({"event": "fault_latch", "why": why, "level": self.level, "nm": level_to_nm(self.level),
               "v": round(float(CS.vEgo), 2)})
    self.latched = True
    if self.offload is not None:
      self.offload.submit(self._write_latch)
    else:
      self._write_latch()

  def _faults(self, CS, lat_active: bool, applied: bool, now: float) -> None:
    """Count steerFaultTemporary only when it starts under real Boost (see the module doc); latch on a long one or a
    second within FAULT_WINDOW_S."""
    fault = bool(CS.steerFaultTemporary)
    onset, self.fault_prev = fault and not self.fault_prev, fault
    if not fault:
      self.fault_since = None
      return
    if onset:
      v = float(CS.vEgo)
      why = None if applied else "not_boosted"
      why = why or (None if lat_active is True else "lat_off")
      why = why or (None if math.isfinite(v) and v > FAULT_MIN_MS else "slow")
      if why is not None:
        if self.fault_logged_at is None or not (0.0 <= now - self.fault_logged_at < FAULT_LOG_S):
          self.fault_logged_at = now
          self._log({"event": "fault_ignored", "why": why, "v": round(v, 2), "lat_active": bool(lat_active)})
        return
      self.fault_since = now
      while self.fault_onsets and now - self.fault_onsets[0] > FAULT_WINDOW_S:
        self.fault_onsets.popleft()
      self.fault_onsets.append(now)
      self._log({"event": "fault", "onsets": len(self.fault_onsets), "v": round(v, 2)})
      if len(self.fault_onsets) >= FAULT_COUNT and not self.latched:
        self._latch("onsets", CS)
    elif self.fault_since is not None and now - self.fault_since > FAULT_LONG_S and not self.latched:
      self._latch("long", CS)

  def update(self, CS, lat_active: bool, cmd: float | None = None) -> float:
    """Once per card frame, before CI.apply. cmd: this frame's commanded wheel angle (actuators.steeringAngleDeg),
    for the return. Returns the LKAS torque limit written (stock on any doubt)."""
    now = None
    try:
      now = self.clock()
      try:   # what the last LKAS message was built with: expire_grant ran right before that CI.apply
        applied = self.target is not None and float(self.target.LKAS_MAX_TORQUE) > STOCK_NM
      except Exception:
        applied = True   # unknown: count the fault
      try:
        raw, v_ego = float(CS.vEgoRaw), float(CS.vEgo)
        if math.isfinite(raw) and math.isfinite(v_ego):
          self.wheel.append(max(raw, v_ego))
        else:
          self.wheel.clear()
      except Exception:
        self.wheel.clear()
      self._read_files(now)

      self._faults(CS, lat_active, applied, now)

      why, rec = self._judge(CS, lat_active, now, cmd)
      if why is None and bool(CS.steeringPressed):
        why = "pressed"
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
        if self.path == "slow":
          ctx.update(slow_ep=self.slow_ep, side=self.slow_side, angle=_round(CS, "steeringAngleDeg"))
        self._log({"event": "boost_on", "level": self.level, "nm": nm, "mph": round(float(CS.vEgo) / MPH_TO_MS, 1),
                   "path": self.path, **ctx})
      else:
        self._log({"event": "boost_off", "why": why, "mph": round(float(CS.vEgo) / MPH_TO_MS, 1), **ctx})
      self.on = boosted
    if boosted and self.path_on != self.path:
      if self.path_on is not None:
        self._log({"event": "boost_path", "path": self.path})
    self.path_on = self.path if boosted else None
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
