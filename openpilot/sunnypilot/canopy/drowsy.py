"""Canopy drowsy cue (Mark, Dec 29 2026: "let's work on sleep detection. I was having trouble keeping my eyes open through
Mayer today").

Dec 29, AZ 69 past Mayer at 65 mph: from 15:06:30 his eyes read closed 85% of 22 s, head level on the headrest, and stock
monitoring said nothing (awareness 92 to 100: sleepProb never passes 0.07 in 614 freeway minutes, and its blink check only
counts when eyeProb is over 0.65, which his glasses rarely allow). This cue reads the raw driver model and only ever
prompts: a banner, a sound, a line in a log. It never disengages, slows the car, steers, changes lanes or touches stock
monitoring.

The rule, fed one driverStateV2 and the speed at 20 Hz (every number from the store, /opt/leaf-sp/drowsy, tuned on half
the drives, reported on the other half):
  closed   faceProb > 0.7, mean of the two blink probs > 0.5, sunglassesProb < 0.9. The last cut is stock's own: on the
           frames where the model takes his glasses for sunglasses (67% of them) the blink read is glare noise, and the
           cut takes the other fires from 0.81 to 0.14 an hour on the held-out drives while both known episodes stay.
  level    the face's pitch not more than 8 deg under its own 60 s running median (lower = looking down: his phone look
           at 15:03:10 the same day must not count, and does not).
  fire     closed and level for 80% of the last 10 s, or one closure of 2.5 s or more with the head level (the fast
           first stage: it fires 15:06:33 at Mayer, 7 s before the window, and costs 0.27 extra cues an hour), above
           15 m/s.
  end      his eyes read open for 2 s, or the car stands still.
Measured: fires 15:06:33 on Dec 29 and 14:48:50 on Dec 23 (the same road, the last drive home from Prescott, 34.351,
-112.161), 0 fires in the phone look, 0.41 an hour elsewhere on the held-out half (3 fires, all three on that same
Dec 23 drive). There are no labels but Mayer, so what is a true fire elsewhere is not known.

The cue: banner "Eyes closed" (banner.py), the drowsy sound slot (sounds.py: the stock take-control sound until
/data/canopy/sounds/drowsy.wav exists) through the cue file plannerd reads (LIVE_PATH, same path as lc_announce), again
every 4 s while the rule holds; the second cue within 10 min says "Take a break". hudd forwards the slot's cue event to
the phone as it does every Canopy prompt. The screen draws every frame while it is up (screen_rate.py).

It runs inside dmonitoringd (the one process with driverStateV2 and speed at 20 Hz, no new process, no new subscription)
after stock monitoring has run and published, behind a try/except that switches it off for the drive. It never writes
into the DriverMonitoring object or the SubMaster. Every file it touches goes through canopy/offload.py: the loop only
touches memory.

Every fire and end: /data/canopy/drowsy.jsonl. Off: /data/canopy/drowsy_off. Log only (no banner, no sound):
/data/canopy/drowsy_shadow.

Slow down (Mark, Dec 29 6:41 PM: "cancel set speed so we decelerate. The shift in G should jolt me awake"). Not a
cancel: the store's one feet-off cancel at 59.5 mph gave 0.42 m/s2 (0.68 at most), steering was off after it, and a
cancel ends the car's own following. Lowering the set speed with cruise on (235 cases above 45 mph) gave a peak of
0.85 m/s2 (0.93 to 1.05 for drops over 7 mph), starting about 0.7 s after the drop, with following and steering kept.
So: while the cue's sustained stage holds (the window rule has been met in this cue; the live file says "slow"), plannerd
(DrowsySlow, SlowGuard) puts his set speed minus SLOW_DROP, never under SLOW_FLOOR, into the longitudinal plan as the
source canopyDrowsySlow, the path the turn slowdown uses, which ICBM chases with SET- presses. Only with cruise on and the
car above SLOW_MIN_V; never a raise (the lowest target wins, and a target at or above his set speed is not asked); never a
brake request (the target carries a_ego, like canopyTurn). The cue's end (eyes open 2 s) takes the target away and ICBM
brings his own set speed back (the store: the cluster is back within about 1.5 s). His pedal, his cruise going off or his
own set speed change lets go for this cue. Off: /data/canopy/drowsy_slow_off (read on the offload thread). Shadow writes
no live file, so it never slows.
"""
import bisect
import collections
import json
import math
import os
import time

FEATURE = "drowsy"
LIVE_PATH = "/dev/shm/canopy/drowsy.json"
LOG_PATH = "/data/canopy/drowsy.jsonl"
OFF_PATH = "/data/canopy/drowsy_off"
SHADOW_PATH = "/data/canopy/drowsy_shadow"
BANNER_SOURCE = "drowsy"
TEXT_EYES = "Eyes closed"
TEXT_BREAK = "Take a break"

HZ = 20
FACE_PROB = 0.7
BLINK = 0.5
SUNGLASSES_MAX = 0.9
MIN_SPEED = 15.0            # m/s
WINDOW_S = 10
WINDOW_FRAC = 0.8
RUN_S = 2.5
MEDIAN_S = 60
MEDIAN_HZ = 2
MEDIAN_MIN = 20             # samples (10 s of face) before the head's level is known
DOWN_DEG = 8.0
OPEN_END_S = 2.0
STANDSTILL = 0.5            # m/s
REPEAT_S = 4.0
BREAK_WINDOW_S = 600.0
FLAG_POLL_S = 2.0
LIVE_FRESH_S = REPEAT_S + 2.0

# Quiet first (Mark, Dec 29 6:23 PM: "Instead of the warning sound, could we vibrate the steering wheel?" Ashley is often
# asleep beside him). With /data/canopy/haptic_ok (written once Mark has felt the buzz in the parked test, haptic_test.py)
# the cue goes in stages: one closure of 2.5 s -> a 1 s wheel buzz and the banner, no sound; the sustained window -> a
# buzz 1 s on, 0.5 s off and the banner; the sound only once the sustained stage has held SOUND_AFTER_S more with no
# eyes-open, or at once when the buzz is off (haptic_off) or untested (no haptic_ok). Without haptic_ok nothing changes.
EARLY, SUSTAINED, SOUND = "early", "sustained", "sound"
UPGRADE = "upgrade"
EARLY_BUZZ_S = 1.0
BUZZ_ON_S, BUZZ_OFF_S = 1.0, 0.5
SOUND_AFTER_S = 5.0
HAPTIC_RENEW_S = 0.1        # well under haptic.FRESH_S (0.5): no gap in a buzz, whatever the two offload threads' ticks
CUE_QUIET = "drowsy_quiet"  # the live file's cue name in the quiet stages: plannerd plays the sound on "drowsy" only

# Slow down (Mark, Dec 29 6:41 PM)
SLOW_OFF_PATH = "/data/canopy/drowsy_slow_off"
MS_PER_MPH = 0.44704
SLOW_DROP = 10. * MS_PER_MPH        # under ICBM's MAX_DROP (4.5 m/s), so the jump_down hold never catches it
SLOW_FLOOR = 45. * MS_PER_MPH
SLOW_MIN_V = 50. * MS_PER_MPH       # the car must be above this to ask
SET_CHANGE = 0.2                    # m/s: his own set speed moved (his smallest press is 1 mph or 1 km/h)
V_CRUISE_UNSET_MS = 145. / 3.6      # the planner clamps carState.vCruise to V_CRUISE_MAX (145 km/h): unset reads as this

WINDOW_N = WINDOW_S * HZ
WINDOW_MIN = int(round(WINDOW_FRAC * WINDOW_N))
RUN_N = int(round(RUN_S * HZ))
OPEN_N = int(round(OPEN_END_S * HZ))
MEDIAN_N = MEDIAN_S * MEDIAN_HZ
MEDIAN_EVERY = HZ // MEDIAN_HZ


class DrowsyRule:
  """The pure rule. step() once per driverStateV2 (left driver data) with the speed; reads hold / how / open afterwards."""

  def __init__(self):
    self.win = collections.deque([0] * WINDOW_N, maxlen=WINDOW_N)
    self.count = 0            # closed-and-level frames in the window
    self.frames = 0
    self.run = 0              # closed-and-level frames in a row
    self.open_n = 0           # frames in a row not closed
    self.slots = collections.deque([None] * MEDIAN_N, maxlen=MEDIAN_N)
    self.sorted = []          # the pitch samples in the slots, sorted
    self.median = math.nan    # pitch median, rad
    self.k = 0
    self.closed = False
    self.level = False
    self.down_deg = math.nan
    self.hold = False
    self.how = None           # "window" | "run" while hold
    self.sustained = False    # the window rule holds (80% of the last 10 s), apart from one closure of 2.5 s
    self.v = 0.0

  @property
  def share(self):
    return self.count / WINDOW_N

  @property
  def open(self):
    return self.open_n >= OPEN_N

  def step(self, ds, v, valid=True):
    """ds: driverStateV2.leftDriverData (any object with faceProb, leftBlinkProb, rightBlinkProb, sunglassesProb,
    faceOrientation). Returns hold."""
    self.v = v
    face = valid and ds.faceProb > FACE_PROB
    closed = face and (ds.leftBlinkProb + ds.rightBlinkProb) * 0.5 > BLINK and ds.sunglassesProb < SUNGLASSES_MAX
    pitch = ds.faceOrientation[0] if face else None
    # the head's usual pitch: a running median over the last 60 s, sampled at 2 Hz, face frames only
    self.k += 1
    if self.k >= MEDIAN_EVERY:
      self.k = 0
      old = self.slots[0]
      self.slots.append(pitch)
      if old is not None:
        del self.sorted[bisect.bisect_left(self.sorted, old)]
      if pitch is not None:
        bisect.insort(self.sorted, pitch)
      n = len(self.sorted)
      if n >= MEDIAN_MIN:
        h = n // 2
        self.median = self.sorted[h] if n & 1 else (self.sorted[h - 1] + self.sorted[h]) * 0.5
      else:
        self.median = math.nan
    if face and self.median == self.median:
      self.down_deg = math.degrees(self.median - pitch)
      level = self.down_deg <= DOWN_DEG
    else:
      self.down_deg = math.nan
      level = False
    lvl = 1 if (closed and level) else 0
    self.count += lvl - self.win[0]
    self.win.append(lvl)
    self.frames += 1
    self.run = self.run + 1 if lvl else 0
    self.open_n = 0 if closed else self.open_n + 1
    self.closed, self.level = closed, level
    if v > MIN_SPEED:
      self.sustained = self.frames >= WINDOW_N and self.count >= WINDOW_MIN
      if self.sustained:
        self.hold, self.how = True, "window"
      elif self.run >= RUN_N:
        self.hold, self.how = True, "run"
      else:
        self.hold, self.how = False, None
    else:
      self.hold, self.how, self.sustained = False, None, False
    return self.hold

  def numbers(self):
    return {"share": round(self.share, 3), "run_s": round(self.run / HZ, 2), "down_deg": None if self.down_deg != self.down_deg else round(self.down_deg, 1),
            "how": self.how, "mph": round(self.v * 2.237)}


FIRE, REPEAT, END = "fire", "repeat", "end"


class DrowsyCue:
  """When to cue: on the rule's first hold (armed), again every REPEAT_S while it holds, the end when his eyes read open
  OPEN_END_S or the car stands still. A new cue needs the rule to let go once first."""

  def __init__(self):
    self.active = False
    self.armed = True
    self.text = TEXT_EYES
    self.fires = collections.deque()   # times of the fires in the last BREAK_WINDOW_S
    self.fire_t = 0.0
    self.last_cue_t = 0.0
    self.repeats = 0
    self.stage = None                  # EARLY | SUSTAINED | SOUND while active
    self.stage_t = 0.0                 # when the stage began
    self.sustained_seen = False        # the window rule has held at some point in this cue

  @property
  def sound(self):
    return self.active and self.stage == SOUND

  @property
  def slow(self):
    """The slow down may be asked: the cue is up and its sustained stage has been reached (stage b; with no haptic_ok the
    sound stage carries it once the window rule holds). Latched to the end of the cue, as the stage is."""
    return self.active and self.sustained_seen

  def buzz(self, now):
    """Is the wheel buzz on at now? EARLY: EARLY_BUZZ_S once; SUSTAINED and SOUND: BUZZ_ON_S on, BUZZ_OFF_S off from the
    sustained stage's start. Never in a cue that went straight to sound (no haptic_ok)."""
    if not self.active or self.stage is None:
      return False
    if self.stage == EARLY:
      return now - self.fire_t < EARLY_BUZZ_S
    if self.stage_t < 0:
      return False
    return (now - self.stage_t) % (BUZZ_ON_S + BUZZ_OFF_S) < BUZZ_ON_S

  def step(self, hold, eyes_open, standstill, now, sustained=False, quiet=False):
    """Returns FIRE, UPGRADE (early -> sustained), SOUND (the sound stage begins), REPEAT, END or None."""
    if not self.active:
      if hold and self.armed:
        self.active, self.armed = True, False
        while self.fires and now - self.fires[0] > BREAK_WINDOW_S:
          self.fires.popleft()
        self.fires.append(now)
        self.text = TEXT_BREAK if len(self.fires) >= 2 else TEXT_EYES
        self.fire_t = self.last_cue_t = now
        self.repeats = 0
        self.sustained_seen = bool(sustained)
        if not quiet:
          self.stage, self.stage_t = SOUND, -1.0    # as SPEC.md: the sound at once, no buzz
        elif sustained:
          self.stage, self.stage_t = SUSTAINED, now
        else:
          self.stage, self.stage_t = EARLY, now
        return FIRE
      if not hold:
        self.armed = True
      return None
    if eyes_open or standstill:
      self.active = False
      return END
    if sustained:
      self.sustained_seen = True
    if self.stage != SOUND:
      if not quiet:
        # the buzz went off or was never proved while the cue is up: the sound now, and no buzz pattern
        self.stage, self.stage_t, self.last_cue_t = SOUND, -1.0, now
        return SOUND
      if self.stage == EARLY and sustained:
        self.stage, self.stage_t, self.last_cue_t = SUSTAINED, now, now
        return UPGRADE
      if self.stage == SUSTAINED and now - self.stage_t >= SOUND_AFTER_S:
        self.stage, self.last_cue_t = SOUND, now    # stage_t stays: the buzz pattern goes on under the sound
        return SOUND
    if now - self.last_cue_t >= REPEAT_S:
      self.last_cue_t = now
      self.repeats += 1
      return REPEAT
    return None


def write_live(path, obj):
  """The cue file for plannerd (CueReader) and the UI. Never raises."""
  try:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
      json.dump(obj, f, separators=(",", ":"))
    os.replace(tmp, path)
  except OSError:
    pass


class DrowsyHook:
  """The glue inside dmonitoringd. step() per driverStateV2; every file goes through the offload thread."""

  def __init__(self, offload=None, live_path=LIVE_PATH, log_path=LOG_PATH, off_path=OFF_PATH, shadow_path=SHADOW_PATH,
               post=None, clear=None, wall=time.time, clock=time.monotonic, gps=True,
               ok_path=None, haptic_off_path=None, haptic_path=None, slow_off_path=SLOW_OFF_PATH):
    from openpilot.sunnypilot.canopy.offload import Offload, append_line
    from openpilot.sunnypilot.canopy import haptic
    self.ok_path = haptic.OK_PATH if ok_path is None else ok_path
    self.haptic_off_path = haptic.OFF_PATH if haptic_off_path is None else haptic_off_path
    self.haptic_path = haptic.REQUEST_PATH if haptic_path is None else haptic_path
    self._request, self._clear_haptic = haptic.request, haptic.clear
    self.quiet = False          # haptic_ok and not haptic_off: the quiet stages are on
    self.slow_off_path = slow_off_path
    self.slow_off = False       # drowsy_slow_off: the live file never says slow
    self._slow_live = False     # what the live file last said about slow
    self._fire_wall = 0.0       # wall time of the cue's fire: the planner tells one cue from the next by it
    self._buzz = False
    self._renew_t = -1e18
    if post is None or clear is None:
      from openpilot.sunnypilot.canopy import banner
      post = banner.post if post is None else post
      clear = banner.clear if clear is None else clear
    self.rule = DrowsyRule()
    self.cue = DrowsyCue()
    self.live_path, self.log_path, self.off_path, self.shadow_path = live_path, log_path, off_path, shadow_path
    self._post, self._clear, self._append = post, clear, append_line
    self._wall, self._clock = wall, clock
    self.off = False
    self.shadow = False
    self.seq = 0
    self.place = None
    self._gps = gps
    self._gps_sm = None
    self.offload = offload if offload is not None else Offload().start()
    self.offload.every(FLAG_POLL_S, self._poll_flags)
    if gps:
      self.offload.every(1.0, self._poll_gps)
    self._poll_flags()
    self.offload.submit(write_live, self.live_path, self._live("off", None))   # primes plannerd's reader at start

  # --- the offload thread ----------------------------------------------------------------------------------------

  def _poll_flags(self):
    self.off = os.path.exists(self.off_path)
    self.shadow = os.path.exists(self.shadow_path)
    self.quiet = os.path.exists(self.ok_path) and not os.path.exists(self.haptic_off_path)
    self.slow_off = os.path.exists(self.slow_off_path)

  def _poll_gps(self):
    try:
      if self._gps_sm is None:
        import openpilot.cereal.messaging as messaging
        self._gps_sm = messaging.SubMaster(["gpsLocationExternal"])
      self._gps_sm.update(0)
      g = self._gps_sm["gpsLocationExternal"]
      if self._gps_sm.updated["gpsLocationExternal"] and g.hasFix:
        self.place = (round(g.latitude, 5), round(g.longitude, 5))
    except Exception:
      self._gps = False

  # --- the 20 Hz loop: memory only ---------------------------------------------------------------------------------

  def step(self, ds, v, valid=True):
    """Returns the cue event this frame (FIRE, UPGRADE, SOUND, REPEAT, END) or None."""
    if self.off:
      if self.cue.active:
        self._end("off")
      return None
    self.rule.step(ds, v, valid)
    now = self._clock()
    ev = self.cue.step(self.rule.hold, self.rule.open, v < STANDSTILL, now, sustained=self.rule.sustained, quiet=self.quiet)
    if ev == FIRE:
      self.seq += 1
      self._fire_wall = self._wall()
      rec = {"ev": FIRE, "text": self.cue.text, "shadow": self.shadow, "fires_10min": len(self.cue.fires), **self._stage()}
      self._log(rec)
      self._show()
    elif ev in (UPGRADE, SOUND):
      self.seq += 1
      self._log({"ev": ev, "after_s": round(now - self.cue.fire_t, 1), "shadow": self.shadow, **self._stage()})
      self._show()
    elif ev == REPEAT:
      self.seq += 1
      self._show()
    elif ev == END:
      self._end("standstill" if v < STANDSTILL else "eyes_open")
    elif self.cue.active and self._slow() != self._slow_live:
      # the window rule met inside a cue that is already at the sound (no haptic_ok): no stage event, but the planner
      # must hear that the slow down may begin (or that drowsy_slow_off was set)
      self._write_live()
    self._haptic(now)
    return ev

  def _slow(self):
    return self.cue.slow and not self.slow_off

  def _stage(self):
    return {"stage": self.cue.stage, "quiet": self.quiet, "slow_off": self.slow_off, **self.rule.numbers()}

  def _show(self):
    """The banner and the live file (the sound through cue "drowsy" only in the sound stage). Not in shadow."""
    if not self.shadow:
      self.offload.submit(self._post, BANNER_SOURCE, self.cue.text, "heads_up", LIVE_FRESH_S)
      self._write_live()

  def _write_live(self):
    if not self.shadow:
      self.offload.submit(write_live, self.live_path, self._live("on", self.cue.text))

  def _haptic(self, now):
    """The wheel buzz: the request renewed every HAPTIC_RENEW_S while the cue's pattern is on, cleared at its off edge."""
    on = self.cue.buzz(now) and not self.shadow
    if on and now - self._renew_t >= HAPTIC_RENEW_S:
      self._renew_t = now
      self.offload.submit(self._request, FEATURE, None, self.haptic_path, self._wall())
    elif self._buzz and not on:
      self.offload.submit(self._clear_haptic, self.haptic_path)
    self._buzz = on

  def _end(self, why):
    self.cue.active = False
    rec = {"ev": END, "why": why, "after_s": round(self._clock() - self.cue.fire_t, 1), "repeats": self.cue.repeats, "shadow": self.shadow,
           **self._stage()}
    self._log(rec)
    if not self.shadow:
      self.offload.submit(self._clear, BANNER_SOURCE)
      self.offload.submit(write_live, self.live_path, self._live("off", None))

  def _log(self, rec):
    rec = {"t": round(self._wall(), 2), "place": self.place, **rec}
    self.offload.submit(self._append, self.log_path, rec)

  def _live(self, state, text):
    now = self._wall()
    sound = self.cue.sound
    on = state == "on"
    self._slow_live = on and self._slow()
    return {"t": round(now, 2), "state": state, "cue": FEATURE if sound else CUE_QUIET, "text": text, "seq": self.seq, "ct": round(now, 2),
            "stage": self.cue.stage if on else None, "sound": sound, "slow": self._slow_live,
            "fire": round(self._fire_wall, 2) if on else None}


def hud_state(path=LIVE_PATH, wall=time.time):
  """The cue for hudd's /hud frame (Nav's second quiet channel: the phone's vibration and the Pip note): {state, stage,
  text, seq, sound, t} while the live file says on and is fresh, else None. Never raises."""
  try:
    st = os.stat(path)
    if wall() - st.st_mtime > LIVE_FRESH_S:
      return None
    with open(path) as f:
      d = json.load(f)
    if not isinstance(d, dict) or d.get("state") != "on" or wall() - float(d.get("t", 0.0)) > LIVE_FRESH_S:
      return None
    return {"state": "on", "stage": d.get("stage"), "text": d.get("text"), "seq": d.get("seq"), "sound": bool(d.get("sound")), "t": d.get("t")}
  except (OSError, ValueError, TypeError):
    return None


class DrowsyLive:
  """Is the cue up? For the UI's screen rate: a stat per check, the file read only when it changed. Stale files (the
  writer gone) count as down after LIVE_FRESH_S."""

  def __init__(self, path=LIVE_PATH, wall=time.time):
    self.path, self._wall = path, wall
    self.key = None
    self.data = None

  def up(self):
    try:
      st = os.stat(self.path)
    except OSError:
      self.data = None
      return False
    key = (st.st_ino, st.st_mtime_ns, st.st_size)
    if key != self.key:
      self.key = key
      try:
        with open(self.path) as f:
          d = json.load(f)
        self.data = d if isinstance(d, dict) else None
      except (OSError, ValueError):
        self.data = None
    d = self.data
    if d is None or d.get("state") != "on":
      return False
    try:
      return self._wall() - float(d.get("t", 0.0)) <= LIVE_FRESH_S
    except (TypeError, ValueError):
      return False


# --- slow down: the planner side (Mark, Dec 29 6:41 PM) ------------------------------------------------------------------

class SlowGuard:
  """The pure guard, one frame at a time: slow (the live file's flag), fire (the cue's fire time: a new cue re-arms),
  the car's speed, his set speed (carState.vCruise, which ICBM's own presses do not move), cruise on, gas, brake, all in
  m/s. Returns the set speed to ask for, or None. Asked once per cue: his set speed minus SLOW_DROP, never under
  SLOW_FLOOR, only with cruise on and the car above SLOW_MIN_V, and never at or above his set speed. Once asked it holds
  to the cue's end (the car slowing under SLOW_MIN_V is the point). Gas, brake, cruise going off or his own set speed
  moving lets go for this cue. event is this frame's record (slow, let_go, end) or None; last is the latest record."""

  def __init__(self):
    self.fire = None
    self.v = None           # the set speed asked for, m/s
    self.set0 = None        # his set speed when it was asked
    self.gone = None        # why this cue let go, while it lasts
    self.event = None
    self.last = None

  def _note(self, ev, **kw):
    self.event = self.last = {"ev": ev, **kw}

  def update(self, slow, fire, v_ego, v_cruise, cruise_on, gas, brake):
    self.event = None
    if not slow:
      if self.v is not None:
        self._note("end", set_mph=round(self.set0 / MS_PER_MPH), mph=round(v_ego / MS_PER_MPH))
      self.fire = self.v = self.set0 = self.gone = None
      return None
    if fire != self.fire:
      self.fire, self.v, self.set0, self.gone = fire, None, None, None
    if self.gone is not None:
      return None
    why = "gas" if gas else "brake" if brake else None
    if self.v is not None:
      if why is None and not cruise_on:
        why = "cruise_off"
      elif why is None and abs(v_cruise - self.set0) > SET_CHANGE:
        why = "set_speed"
      if why is None:
        return self.v
      self.gone, self.v = why, None
      self._note("let_go", why=why, mph=round(v_ego / MS_PER_MPH))
      return None
    if why is not None:
      self.gone = why
      self._note("let_go", why=why, mph=round(v_ego / MS_PER_MPH))
      return None
    if not cruise_on or v_ego <= SLOW_MIN_V or not 0. < v_cruise < V_CRUISE_UNSET_MS:
      return None
    target = max(v_cruise - SLOW_DROP, SLOW_FLOOR)
    if target >= v_cruise:
      return None
    self.v, self.set0 = target, v_cruise
    self._note("slow", set_mph=round(v_cruise / MS_PER_MPH), target_mph=round(target / MS_PER_MPH), mph=round(v_ego / MS_PER_MPH))
    return target


class DrowsySlow:
  """plannerd: the set speed target for the drowsy slow down this frame (m/s) or None, from the cue's live file (fresh and
  on with slow, the same file CueReader polls) through SlowGuard. Never raises."""

  def __init__(self, path=LIVE_PATH, wall=time.time):
    self.live = DrowsyLive(path, wall)
    self.guard = SlowGuard()

  def update(self, v_ego, v_cruise, CS):
    try:
      d = self.live.data if self.live.up() else None
      slow = d is not None and d.get("slow") is True
      fire = d.get("fire") if slow else None
      return self.guard.update(slow, fire, float(v_ego), float(v_cruise), bool(CS.cruiseState.enabled), bool(CS.gasPressed),
                               bool(CS.brakePressed))
    except Exception:
      self.guard.event = None
      return None
