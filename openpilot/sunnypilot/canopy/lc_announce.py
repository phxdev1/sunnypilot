"""Canopy: announce, pause, then move (Mark, Dec 19 10:32: "We also shouldn't change lanes silently. We should
announce, pause, and then maneuver.")

Every lane change Canopy starts without his nudge goes through here: the blinker alone at 50+ mph, a blinker_intent
start, the lane-closure move (his tap after the prompt), and each extra change of a held hold-to-merge.
  1. Announce: the chime and the on-screen countdown on the comma (plannerd), and the spoken line on Nav when it is
     connected (hudd GET /lanechange and the /hud field "lanechange"; Nav says `text` once per `seq`).
  2. Pause: PAUSE_S from the announce, his blinker on, before any lateral move.
  3. Go only if, at the end, nothing cancelled it and the blind spot allows it (bsm_abort.side_occupied: the change side
     only). Blocked at the end, it waits with the stock blocked alert; once clear it
     announces and pauses again, so it never moves off silently.
During the pause he cancels by turning the blinker off, the opposite blinker, steering against it, the brake, or the
swipe on Nav (POST /lanechange/cancel -> CANCEL_PATH). A cancel says "Staying in lane", and nothing restarts under
that blinker. Canopy disengaging or slowing out of the band ends the pause quietly.
A change he starts himself with a nudge is not delayed (he chose it); it gets the chime only.

The Leaf's 3-flash tap goes dark on its own TAP_S after blinker-on. A blinker that goes dark at a tap's length is his
tap, so the pause carries on, and so does a shorter flick (Mark, Dec 19: keep quick taps); only dark after he had held it
longer than a tap is him turning it off.

Timing (Dec 19, 58 Canopy changes at 50+ mph, /opt/leaf-sp/lc-announce/timing/): today the change starts 0.2 s after
blinker-on, the car starts moving over 1.2 s after (p10 0.8, p90 1.7) and crosses the line at 3.85 s. His own
blinker-to-move time can't be read: every recorded freeway change was Canopy's. PAUSE_S = 2.0 puts the lateral move
about 3.2 s after blinker-on, and ends the pause before his tap's blinker goes dark (carState's blinker is the steady
0x358 status: a 3-flash tap reads lit 1.8 s, then DesireHelper's 0.5 s hold). 8 of the 58 were taps.

Every announce, pause, go and cancel goes to cloudlog `canopy_lc_announce` and decisions.jsonl (feature lc_announce).
Off switch: /data/canopy/lc_announce_off (the old start, no pause).
"""
import json
import math
import os
import time

try:
  from openpilot.sunnypilot.canopy.decision_log import log_decision as _log_decision
except Exception:
  _log_decision = None
try:
  from openpilot.common.swaglog import cloudlog
except Exception:
  cloudlog = None

FEATURE = "lc_announce"
LIVE_PATH = "/dev/shm/canopy/lane_change.json"
CANCEL_PATH = "/dev/shm/canopy/lane_change_cancel.json"
OFF_PATH = "/data/canopy/lc_announce_off"

PAUSE_S = 2.0
# The Leaf's tap: 3 flashes at 0.7 s, carState lit 1.8 s, plus DesireHelper's 0.5 s hold: the held signal ends TAP_S
# after blinker-on. Dark inside TAP_WINDOW_S of that is the tap ending (a 4-flash tap ends after the pause anyway).
TAP_S = 2.3
TAP_WINDOW_S = 0.5
CANCEL_FRESH_S = 5.
BLOCKED_MAX_S = 10.   # after his tap has gone dark, a blocked change waits at most this long
OFF_CHECK_S = 2.
LIVE_HZ = 4.

TEXT = {
  ("left", "closure"): "Moving left for the closed lane",
  ("right", "closure"): "Moving right for the closed lane",
  ("left", "hold"): "Changing lanes left for the exit",
  ("right", "hold"): "Changing lanes right for the exit",
  "left": "Changing lanes left",
  "right": "Changing lanes right",
  "stay": "Staying in lane",
}

WAIT, GO, CANCEL = "wait", "go", "cancel"


def say_text(side, reason):
  return TEXT.get((side, reason)) or TEXT[side]


class LaneChangeAnnounce:
  def __init__(self, live_path=LIVE_PATH, cancel_path=CANCEL_PATH, off_path=OFF_PATH, wall=time.time,
               pause_s=PAUSE_S):
    self.live_path, self.cancel_path, self.off_path = live_path, cancel_path, off_path
    self._wall = wall
    self.pause_s = pause_s
    self.phase = "idle"      # idle | pause | blocked | go | cancel | chime
    self.side = None
    self.reason = None
    self.id = 0              # one per announced change
    self.seq = 0             # one per cue (announce, cancel, chime): plannerd and Nav play each once
    self.cue = None
    self.cue_wall = 0.
    self.text = ""
    self.t = 0.              # seconds into the pause
    self.why = None
    self._t_wall0 = 0.
    self._lit_s = 0.         # his blinker, seconds lit since it came on
    self._dark = False
    self._blocked_s = 0.
    self._off = False
    self._off_t = -1e9
    self._live_key = None
    self._live_t = -1e9

  # --- DesireHelper ---------------------------------------------------------------------------------------------

  def enabled(self, now=None):
    now = time.monotonic() if now is None else now
    if now - self._off_t >= OFF_CHECK_S:
      self._off_t = now
      self._off = os.path.exists(self.off_path)
    return not self._off

  @property
  def pausing(self):
    return self.phase == "pause"

  @property
  def tap_carried(self):
    """The blinker went dark at the end of his tap during this pause: the change still stands."""
    return self.phase in ("pause", "blocked") and self._dark

  def on_blinker(self):
    """A fresh blinker: forget the last one."""
    self._lit_s, self._dark = 0., False
    if self.phase not in ("idle", "pause", "blocked"):
      self.phase = "idle"

  def blinker_frame(self, lit, since_on):
    """Every pause frame: his (held) blinker on the change's side, since_on seconds after it came on. Returns "off"
    when it went dark in a way that is him turning it off, else None."""
    if lit:
      self._lit_s = since_on
      return None
    if self._dark:
      return None
    # Dec 19 (Mark: "keep quick taps"): any blinker that goes dark no later than a full tap's length is a tap, short flicks
    # included (5 of 63 replayed changes came from flicks of 0.8 s or less), and the change carries on. Only a blinker he
    # held past a tap and then turned off cancels; the opposite blinker, steering against it, the brake and the Nav swipe
    # still cancel at any time.
    if self.phase in ("pause", "blocked") and self._lit_s <= TAP_S + TAP_WINDOW_S:
      self._dark = True
      self._event("tap", lit_s=round(self._lit_s, 2))
      return None
    return "off"

  def begin(self, side, reason, mph=None):
    """Announce a change toward side and start the pause."""
    self.id += 1
    self.side, self.reason, self.t, self.why = side, reason, 0., None
    self._t_wall0 = self._wall()
    self.phase = "pause"
    self._emit("announce", say_text(side, reason))
    self._event("announce", mph=mph, lit_s=round(self._lit_s, 2))

  def step(self, dt, *, opposite=False, torque_against=False, brake=False, nudge=False, can_go=True,
           blindspot=False, mph=None):
    """One frame of the pause, or of the wait after one that ended blocked. can_go: the start would be allowed now
    apart from the pause; blindspot: the side_occupied rule. Returns WAIT, GO or CANCEL."""
    if self.phase not in ("pause", "blocked"):
      return WAIT
    why = "opposite_blinker" if opposite else "torque_against" if torque_against else "brake" if brake else \
          "nav_swipe" if self._nav_cancel() else None
    if why is None and self.phase == "blocked" and self._dark:
      self._blocked_s += dt
      if self._blocked_s >= BLOCKED_MAX_S:
        why = "blocked_too_long"   # his tap is long over: don't move off on it much later
    if why is not None:
      self.cancel(why)
      return CANCEL
    if nudge:
      self._go("nudge")
      return GO
    if self.phase == "blocked":
      if can_go and not blindspot:
        self.begin(self.side, self.reason, mph)   # clear again: announce and pause again, never a silent go
      return WAIT
    self.t += dt
    if self.t + 1e-6 < self.pause_s:
      return WAIT
    if blindspot or not can_go:
      self.phase, self.why, self._blocked_s = "blocked", "blindspot" if blindspot else "not_allowed", 0.
      self._event("blocked", t=round(self.t, 2))
      return WAIT
    self._go("pause_done")
    return GO

  def cancel(self, why, quiet=False):
    """End the pause. Spoken ("Staying in lane") unless quiet (Canopy disengaged, speed)."""
    if self.phase not in ("pause", "blocked"):
      return
    self.phase, self.why = "cancel", why
    if not quiet:
      self._emit("cancel", TEXT["stay"])
    self._event("cancel", t=round(self.t, 2), quiet=quiet)

  def claim(self):
    """merge_v2 (Dec 29): one id for its held request, so Nav's swipe on the merge card (POST /lanechange/cancel with
    that id) cancels it through _nav_cancel as a pause's would be."""
    self.id += 1
    self._t_wall0 = self._wall()
    return self.id

  def sound(self, name, text=""):
    """A tone outside a pause (merge_v2's merge_go, merge_cancel, merge_expired): plannerd plays the slot once, Nav sees
    the cue once. The phase is untouched, so nothing shows a countdown."""
    self._emit(name, text)

  def chime(self, side):
    """He started it himself with a nudge: no pause, the chime only."""
    self.side, self.reason, self.why = side, "nudge", None
    self.phase = "chime"
    self._emit("chime", "")
    self._event("nudge")

  def reset(self):
    """The blinker is off and nothing is pending."""
    if self.phase in ("pause", "blocked"):
      self.cancel("blinker_off")
    self._lit_s, self._dark = 0., False

  def tick(self):
    """Every model frame: keeps the live file current while a pause runs."""
    self._live()

  # --- inside ---------------------------------------------------------------------------------------------------

  def _go(self, how):
    self.phase, self.why = "go", how
    self._event("go", t=round(self.t, 2))

  def _nav_cancel(self):
    try:
      with open(self.cancel_path) as f:
        d = json.load(f)
      t = float(d.get("t", 0.))
    except (OSError, ValueError, TypeError, AttributeError):
      return False
    wall = self._wall()
    if t < self._t_wall0 - 0.5 or wall - t > CANCEL_FRESH_S:
      return False
    cid = d.get("id")
    return cid is None or cid == self.id

  def _emit(self, cue, text):
    self.seq += 1
    self.cue, self.cue_wall, self.text = cue, self._wall(), text
    self._live_t = -1e9   # write it now: plannerd and Nav play it

  def _event(self, action, **kw):
    ctx = {"id": self.id, "side": self.side, "reason": self.reason, "why": self.why, "phase": self.phase,
           "pause_s": self.pause_s, **kw}
    if cloudlog is not None:
      try:
        cloudlog.event("canopy_lc_announce", action=action, **{k: v for k, v in ctx.items() if v is not None})
      except Exception:
        pass
    if _log_decision is not None:
      try:
        _log_decision(FEATURE, action, 1., ctx=ctx, live=True)
      except Exception:
        pass
    self._live_t = -1e9

  def left_s(self):
    return max(0., self.pause_s - self.t) if self.phase == "pause" else 0.

  def _live(self):
    """LIVE_PATH for plannerd (chime, countdown) and hudd (Nav): on every change, LIVE_HZ while pausing."""
    now = time.monotonic()
    key = (self.id, self.phase, self.seq, math.ceil(self.left_s()))
    if key == self._live_key and (self.phase != "pause" or now - self._live_t < 1. / LIVE_HZ):
      return
    self._live_key, self._live_t = key, now
    out = {"t": round(self._wall(), 2), "id": self.id, "phase": self.phase, "side": self.side, "reason": self.reason,
           "why": self.why, "left_s": round(self.left_s(), 2), "pause_s": self.pause_s,
           "cue": self.cue, "text": self.text, "seq": self.seq, "ct": round(self.cue_wall, 2)}
    try:
      os.makedirs(os.path.dirname(self.live_path), exist_ok=True)
      tmp = self.live_path + ".tmp"
      with open(tmp, "w") as f:
        json.dump(out, f, separators=(",", ":"))
      os.replace(tmp, self.live_path)
    except OSError:
      pass


def request_cancel(path=CANCEL_PATH, cid=None, wall=None):
  """Nav's swipe (hudd POST /lanechange/cancel): a one-shot cancel the pause reads while it is fresh."""
  try:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
      json.dump({"t": round(time.time() if wall is None else wall, 3), "id": cid}, f, separators=(",", ":"))
    os.replace(tmp, path)
    return True
  except OSError:
    return False


CUE_FRESH_S = 2.
LIVE_FRESH_S = 1.


class CueReader:
  """plannerd and selfdrived: each new cue once while fresh (never replayed at start), and the live countdown."""

  def __init__(self, path=LIVE_PATH):
    self.path, self.seq, self.key, self.data = path, None, None, None

  def _read(self):
    try:
      st = os.stat(self.path)
    except OSError:
      self.data = None
      return False
    key = (st.st_ino, st.st_mtime_ns, st.st_size)   # each write is a new file (os.replace): the inode moves
    if key == self.key:
      return False
    self.key = key
    try:
      with open(self.path) as f:
        d = json.load(f)
      self.data = d if isinstance(d, dict) else None
    except (OSError, ValueError):
      self.data = None
    return self.data is not None

  def poll(self, wall=None):
    """(new cue or None, the countdown dict while a pause runs or None)."""
    changed = self._read()
    d = self.data
    wall = time.time() if wall is None else wall
    if d is None:
      return None, None
    cue = None
    if changed:
      try:
        seq = int(d.get("seq", 0))
      except (TypeError, ValueError):
        seq = 0
      prev, self.seq = self.seq, seq
      if prev is not None and seq != prev and seq and wall - float(d.get("ct", 0.)) <= CUE_FRESH_S:
        cue = (d.get("cue"), d.get("side"))
    countdown = None
    if d.get("phase") == "pause" and wall - float(d.get("t", 0.)) <= LIVE_FRESH_S:
      countdown = d
    return cue, countdown


def countdown_text(d):
  """The comma's countdown lines for one live state: ("Changing lanes left in 2", second line)."""
  side = d.get("side") or "left"
  n = max(1, math.ceil(float(d.get("left_s") or 0.) - 1e-6))
  why = "For the closed lane. " if d.get("reason") == "closure" else ""
  return f"Changing lanes {side} in {n}", f"{why}Blinker off, brake or steer to stay"
