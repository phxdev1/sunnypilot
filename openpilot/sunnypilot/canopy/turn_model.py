"""Canopy turn model: a learned lead on the angle command and a narrower Boost grant, in known slow turns only.

Trained offline on Forge (/opt/leaf-can/turn_model) from the recorded drives: a plant model of how the Leaf's wheel
follows the CAN angle target, then a small controller tuned against it on older drives and scored on the newest.
This file only carries the controller; its numbers are in turn_model_weights.json next to it.

Per card frame, after Boost.update and before CI.apply, update() returns (angle command, torque limit). It only
ever narrows toward stock:
  - switched off (ENABLE_PATH) or without valid weights it does nothing: the command and Boost's grant go through
  - without a known turn (no fresh turn_phase record in entry or return with a known target) it adds no lead and
    leaves Boost's grant as it is, so Boost's slow path (every slow turn's entry) keeps working with the model on
  - the torque limit is never above what Boost granted this frame, and drops to stock when the weights say the wheel
    is not behind the command, or on any of the doubts below (Boost's own envelope, latch and gates stay in charge)
  - the lead is added only while all of these are positively true, else the command passes through unchanged:
    weights loaded and valid, no Boost fault latch (memory or file), lateral active, no steerFaultTemporary, a
    fresh turn_phase record in entry or return with a known target (route, map, habit), under MAX_MPH, finite
    inputs, a fresh command history, and the driver is not pushing and has not pushed in this turn. Boost's hand
    rule: torque against the turn over boost.PUSH_NM drops the lead on the frame, held over boost.PUSH_S it cancels
    for the turn; torque with the turn (a hand helping) and steeringPressed alone never cancel. steeringPressed
    still drops the held lead on the frame, as it pauses Boost: the Leaf's EPS faults start under a pressed hand
  - the lead is clamped to LEAD_MAX_DEG whatever the weights say, and the Nissan controller's own rate limit and
    the panda's limits still apply after it
The law runs at 20 Hz (every STEP_FRAMES card frames) and holds between.
"""
import json
import math
import os

import numpy as np

from openpilot.sunnypilot.canopy import turn_phase
from openpilot.sunnypilot.canopy.boost import PUSH_S, pushes

WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "turn_model_weights.json")
ENABLE_PATH = "/data/canopy/turn_model_on"   # off unless this file holds 1
FORMAT = 1
MAX_MPH = 30.0
MPH_TO_MS = 0.44704
LEAD_MAX_DEG = 20.0      # hard ceiling on the lead whatever the weights say
STEP_FRAMES = 5          # card runs at 100 Hz; the law at 20 Hz
DT = 0.05
BG_STALE_S = 3.0         # files read by the offload thread: this old at most, else stock
STALE_S = 0.2            # the command history must be this fresh
RATE_TAU_S = 0.15        # command rate smoothing
FAULT_MIN_MS = 2.0       # Boost's: a fault under this speed is a start-up fault, not ours
LEAD_ON_DEG = 0.5        # a lead this big counts as applied for the fault latch
STOCK_NM = 1.0
PHASES = {"entry": 1, "return": 2}
# the model is not in play (off, no weights, no known turn): Boost's own grant goes through untouched
PASS = ("off", "weights", "phase", "phase_stale", "target")


# ---- the law (numpy; arrays or scalars, so the offline replay runs exactly this) ----

def lead_deg(w, phase, v, cmd_rate, gap):
  """Lead (deg) for phase 1 entry / 2 return, speed v (m/s), smoothed command rate (deg/s), gap = cmd - wheel."""
  bp = w["speed_bp"]
  out = np.zeros(np.broadcast(phase, v, cmd_rate, gap).shape)
  for name, p in PHASES.items():
    tau = np.interp(v, bp, w[name]["tau"])
    kap = np.interp(v, bp, w[name]["gap"])
    out = np.where(phase == p, tau * cmd_rate + kap * gap, out)
  lim = min(float(w["lead_max_deg"]), LEAD_MAX_DEG)
  return np.clip(out, -lim, lim)


def behind(w, phase, side, cmd, ang):
  """True where the wheel trails the command the way the command is going by more than the phase's threshold:
  short of it on the way in, still further round than it on the way back."""
  e = np.where(phase == 2, (ang - cmd) * side, (cmd - ang) * side)
  thr = np.where(phase == 2, w["return"]["torque_behind_deg"], w["entry"]["torque_behind_deg"])
  return e > thr


def load_weights(path: str = WEIGHTS_PATH):
  """The weights dict, or None when missing, unreadable or malformed."""
  try:
    with open(path, encoding="utf-8") as f:
      w = json.load(f)
    if w.get("format") != FORMAT:
      return None
    bp = [float(x) for x in w["speed_bp"]]
    if len(bp) < 2 or any(not math.isfinite(x) for x in bp) or any(b <= a for a, b in zip(bp, bp[1:])):
      return None
    out = {"format": FORMAT, "speed_bp": bp, "lead_max_deg": float(w["lead_max_deg"])}
    if not (math.isfinite(out["lead_max_deg"]) and out["lead_max_deg"] >= 0.0):
      return None
    for name in PHASES:
      p = w[name]
      tau = [float(x) for x in p["tau"]]
      gap = [float(x) for x in p["gap"]]
      thr = float(p["torque_behind_deg"])
      if len(tau) != len(bp) or len(gap) != len(bp) or not all(math.isfinite(x) for x in tau + gap + [thr]):
        return None
      out[name] = {"tau": tau, "gap": gap, "torque_behind_deg": thr}
    return out
  except Exception:
    return None


def narrow(boost, nm) -> None:
  """Lower Boost's torque limit to nm: never above what Boost set this frame, never below stock. Never raises."""
  try:
    cur = float(boost.target.LKAS_MAX_TORQUE)
    nm = float(nm)
    if math.isfinite(cur) and math.isfinite(nm) and nm < cur:
      boost.target.LKAS_MAX_TORQUE = max(STOCK_NM, nm)
  except Exception:
    pass


def apply_led(CI, CS, CC, CC_SP, now_nanos, model, boost):
  """card.py's CI.apply with the turn model in it, after Boost.update and expire_grant. Returns what CI.apply returns.

  The led command goes to the controller as a reader, like the carControl card got: the Nissan controller calls
  actuators.as_builder(), which a builder does not have (Dec 17: a builder here killed card on the first led frame).
  The model can never take card down: an error in it is stock for the frame, and CI.apply failing on a led CarControl
  latches the model off for the drive, puts Boost to stock and sends the same frame again with card's own CarControl.
  Only CI.apply failing on that original CarControl raises, as it would without the model."""
  from openpilot.sunnypilot.canopy.boost import expire_grant
  CC_out = CC
  try:
    cmd = CC.actuators.steeringAngleDeg
    cmd_out, nm = model.update(CS, CC.latActive, cmd, boost, boost.target.LKAS_MAX_TORQUE)
    narrow(boost, nm)
    if cmd_out != cmd:
      led = CC.as_builder()
      led.actuators.steeringAngleDeg = cmd_out
      CC_out = led.as_reader()
  except Exception:
    CC_out = CC
    expire_grant(boost, float("inf"))
  if CC_out is CC:
    return CI.apply(CC, CC_SP, now_nanos)
  try:
    return CI.apply(CC_out, CC_SP, now_nanos)
  except Exception:
    try:
      model.latched = True
      model._stock("apply")
      model.applied = 0.0
    except Exception:
      pass
    expire_grant(boost, float("inf"))
    return CI.apply(CC, CC_SP, now_nanos)


def enabled(path: str = ENABLE_PATH) -> bool:
  try:
    with open(path, encoding="utf-8") as f:
      return f.read().strip() == "1"
  except Exception:
    return False


class TurnModel:
  def __init__(self, weights_path=WEIGHTS_PATH, enable_path=ENABLE_PATH, phase_path=turn_phase.PATH, clock=None, offload=None):
    import time
    self.clock = time.monotonic if clock is None else clock
    self.offload = offload       # canopy/offload.py: the files are read on its thread
    self.snap = None             # (on, weights, read at)
    self.weights_path = weights_path
    self.enable_path = enable_path
    self.phase_path = phase_path
    self.w = None
    self.on = False
    self.read_at = None
    self.frame = 0
    self.lead = 0.0
    self.want_torque = False
    self.cmd_prev = None
    self.cmd_prev_t = None
    self.rate = 0.0
    self.cancel_ep = None
    self.side = 0                # the known turn the last step read: its side and episode
    self.ep = None
    self.push_since = None
    self.why = "start"
    self.latched = False
    if offload is not None:
      offload.every(1.0, self._refresh)
    self.fault_prev = False
    self.applied = 0.0           # the lead the last returned command carried

  def _refresh(self):
    at = self.clock()
    on = enabled(self.enable_path)
    self.snap = (on, load_weights(self.weights_path) if on else None, at)

  def _read(self, now):
    if self.offload is not None:
      snap = self.snap
      if snap is None or not (0.0 <= now - snap[2] <= BG_STALE_S):
        self.on, self.w = False, None      # not read lately: stock
      else:
        self.on, self.w, self.read_at = snap
      return
    if self.read_at is not None and 0.0 <= now - self.read_at < 1.0:
      return
    self.read_at = now
    self.on = enabled(self.enable_path)
    self.w = load_weights(self.weights_path) if self.on else None

  def _stock(self, why):
    self.lead = 0.0
    self.want_torque = False
    self.why = why

  def update(self, CS, lat_active, cmd, boost=None, boost_nm=1.0):
    """Once per card frame after Boost.update. Returns (angle command, torque limit); (cmd, 1.0 or less) on doubt."""
    stock_nm = 1.0
    try:
      boost_nm = float(boost_nm)
      if not math.isfinite(boost_nm):
        boost_nm = stock_nm
    except Exception:
      boost_nm = stock_nm
    try:
      now = self.clock()
      self._read(now)
      self._fault(CS, lat_active, boost)
      cmd = float(cmd)
      if not math.isfinite(cmd):
        self.cmd_prev = None
        self._stock("cmd")
        self.applied = 0.0
        return cmd, min(boost_nm, stock_nm)
      self.frame += 1
      stale = self.cmd_prev_t is None or not (0.0 < now - self.cmd_prev_t <= STALE_S)
      if self.frame % STEP_FRAMES == 0 or stale:
        self._step(CS, lat_active, cmd, boost, now)
      pushing = self._push(CS, now)
      # between 20 Hz steps the held lead still drops on the frame anything safety related changes
      if self.why is None and (self.latched or lat_active is not True or bool(CS.steerFaultTemporary) or
                               bool(CS.steeringPressed)):
        self._stock("latch" if self.latched else "frame")
      if self.why is None and pushing:
        self._stock("push")
      self.applied = 0.0
      if self.why in PASS:
        return cmd, boost_nm
      if self.why is not None:
        return cmd, min(boost_nm, stock_nm)
      nm = boost_nm if self.want_torque else stock_nm
      self.applied = self.lead
      return cmd + self.lead, min(boost_nm, nm)
    except Exception:
      self._stock("exception")
      self.applied = 0.0
      try:
        return float(cmd), stock_nm
      except Exception:
        return cmd, stock_nm

  def _push(self, CS, now):
    """Every frame, in the known turn the last step read: True while the driver pushes against it. Held over PUSH_S,
    the model is cancelled for that turn."""
    tq = float(CS.steeringTorque)
    if self.ep is None or not (math.isfinite(tq) and pushes(tq, self.side)):
      self.push_since = None
      return False
    self.push_since = now if self.push_since is None else self.push_since
    if now - self.push_since > PUSH_S:
      self.cancel_ep = self.ep
    return True

  def _fault(self, CS, lat_active, boost):
    """Boost's latch, shared: a steerFaultTemporary that starts while a lead is applied, lateral active and above
    FAULT_MIN_MS latches the model off for the drive and latches Boost too (memory and latch file)."""
    fault = bool(CS.steerFaultTemporary)
    onset, self.fault_prev = fault and not self.fault_prev, fault
    if not onset or abs(self.applied) < LEAD_ON_DEG or lat_active is not True:
      return
    v = float(CS.vEgo)
    if not (math.isfinite(v) and v > FAULT_MIN_MS):
      return
    self.latched = True
    try:
      if not boost.latched:
        boost._latch("turn_model", CS)
    except Exception:
      pass

  def _step(self, CS, lat_active, cmd, boost, now):
    # the command rate needs a fresh previous command; anything else restarts it
    fresh = self.cmd_prev is not None and 0.0 < now - self.cmd_prev_t <= STALE_S
    raw = (cmd - self.cmd_prev) / (now - self.cmd_prev_t) if fresh else 0.0
    a = DT / (RATE_TAU_S + DT)
    self.rate = self.rate + a * (raw - self.rate) if fresh else 0.0
    self.cmd_prev, self.cmd_prev_t = cmd, now
    w = self.w
    if not self.on:
      return self._stock("off")
    if w is None:
      return self._stock("weights")
    if not fresh:
      return self._stock("stale")
    if self.latched or boost is None or getattr(boost, "latched", True) or getattr(boost, "file_latched", True):
      return self._stock("latch")
    if lat_active is not True:
      return self._stock("lat")
    if bool(CS.steerFaultTemporary) or bool(getattr(CS, "steerFaultPermanent", False)):
      return self._stock("fault")
    rec, why = turn_phase.read(self.phase_path, now)
    if rec is None:
      return self._stock("phase_stale" if why == "stale" else "phase")
    phase = PHASES.get(rec["phase"])
    side = rec["side"]
    if phase is None or side not in (-1, 1):
      return self._stock("phase")
    if rec["source"] not in turn_phase.KNOWN_SOURCES or not (math.isfinite(rec["target"]) and rec["target"] > 0.0):
      return self._stock("target")
    tq = float(CS.steeringTorque)
    if not math.isfinite(tq):
      return self._stock("stale")
    if (side, rec["ep"]) != (self.side, self.ep):
      self.side, self.ep, self.push_since = side, rec["ep"], None
    if self.cancel_ep == rec["ep"] or self.push_since is not None:
      return self._stock("push")
    v = max(float(CS.vEgo), float(CS.vEgoRaw))
    ang = float(CS.steeringAngleDeg)
    if not (math.isfinite(v) and math.isfinite(ang) and math.isfinite(self.rate)):
      return self._stock("stale")
    if v >= MAX_MPH * MPH_TO_MS:
      return self._stock("speed")
    self.lead = float(lead_deg(w, phase, v, self.rate, cmd - ang))
    self.want_torque = bool(behind(w, phase, side, cmd, ang))
    self.why = None
