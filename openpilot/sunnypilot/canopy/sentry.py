"""Canopy Sentry (Dec 7, Mark; clips Dec 21).

While the car is off and parked more than AWAY_M from home, the wide road camera watches for motion at WATCH_FPS. A
motion trigger sends three small frames to Forge (https://forge.mpvt.io/canopy/sentry/event), where a person and vehicle
detector decides whether something is really there, and opens a clip from the encoder ring (sentry_clip.py) that Forge's
answer keeps or drops. Kept clips go to Forge's /clip, which summarizes them and alerts Mark's phone. An accelerometer
jolt is a second trigger and always records, cabin camera included. The log-only week (Dec 9 to 14) tuned Forge's
confirm; its shots and log stay on Forge.

The 12 V. Mark: the Leaf reads 14.1 V with the climate on (the DC-DC charges the 12 V), and the phone already runs the
climate through Home Assistant's "Vehicle: Climate On". Below TOPUP_V, parked away, Sentry asks Forge to run it, then
expects the 12 V above TOPUP_RISE_V within TOPUP_WAIT_S. A request with no rise is tried once more; at most TOPUP_MAX per
parked stop, and TOPUP_GAP_S after one that worked. Below CUTOFF_V Sentry stops watching until the 12 V is back above
UNCUT_V. The comma's own low-voltage shutdown never fired in 10 days at 11.0 V (cause open), so this does not rely on it.
Dec 22 (the 12 V ran flat): the floor was 11.6 V, read under the comma's own ~0.25 A, which is a lead-acid battery near
15 % charged; Mark set CUTOFF_V, judged on the smoothed 12 V. Time counts too: Sentry watches at most WATCH_MAX_S per
parked stop, across reboots (STOP). Away from home, or when where is unknown, Sentry owns the comma: no schedule, no
low park. When it stops for the floor or the time it finishes and ships the open clip, has Forge tell Mark's phone
once, then sleeps; true_off.py keeps it off until the ignition.

At home the comma sleeps (DoShutdown) after schedule.home_idle_s parked unless a keep-awake lease holds it (awake.py:
a lease or an interactive ssh session; the 5-minute drive pull does not count). It boots again with the ignition.
Sentry never watches at home. If the comma still comes back with no drive (park_power.py), the low park state is the
home-only fallback.

The camera: camerad runs offroad only while WATCH_FLAG exists (system/manager/process_config.py, sentry_watch). A file,
not a param, because params_keys.h is compiled. Touch OFF_FLAG (/data/canopy/sentry_off) to stop Sentry and the top-ups;
home sleep still applies. Everything here runs at nice 15, behind openpilot.
"""
import base64
import json
import math
import os
import threading
import time
import urllib.request

import numpy as np

from openpilot.sunnypilot.canopy import awake
from openpilot.sunnypilot.canopy import park_power as pp
from openpilot.sunnypilot.canopy import schedule
from openpilot.sunnypilot.canopy import sentry_clip as sc

AWAY_M = 150                 # parked farther than this from home: Sentry may watch
ARM_DELAY_S = 120            # after the car turns off, so walking away from it is not an event
CUTOFF_V = 11.8              # Mark, Dec 22 (final; was 11.6, then 12.0 in a draft), judged on the smoothed 12 V
UNCUT_V = 12.4               # back on after a cut only once the 12 V has clearly recovered (a top-up, a drive)
TOPUP_V = 12.0               # a little above the floor, so a top-up is asked for before the cut
TOPUP_RISE_V = 13.5          # the DC-DC is charging: Mark saw 14.1 V with the climate on
TOPUP_WAIT_S = 180
TOPUP_GAP_S = 1200
TOPUP_MAX = 2                # per parked stop: a long stop cannot keep running the climate off the main pack
HOME_SLEEP_S = 1800          # Dec 22: at home off after 30 min parked; schedule.py may give longer when a drive is likely
MIN_UP_S = 300               # no sleep in the first 5 min after a boot
WATCH_MAX_S = 6 * 3600       # Dec 22: per parked stop; about 2 Ah at the 0.3 A a watching comma draws (estimate)
V_TAU_S = 60.0               # low pass on the 12 V, so the camera starting or a door opening is not a cut

WATCH_FPS = 2.0
SMALL_W = 160
WARMUP_FRAMES = 10
PIXEL_DELTA = 28             # luma steps that count as a changed pixel
MOTION_FRAC = 0.015          # share of changed pixels in a frame that counts as motion
GLOBAL_DELTA = 20.0          # a whole-scene brightness jump is light changing, not something moving
BG_ALPHA = 0.05
COOLDOWN_S = 30.0
SHOTS = 3
SHOT_GAP_S = 0.5
SHOT_W = 640

DIR = "/data/canopy/sentry"
WATCH_FLAG = DIR + "/watching"
OFF_FLAG = "/data/canopy/sentry_off"
LOG = DIR + "/log.jsonl"
OWN_FLAG = DIR + "/owns"      # hardwared does not shut down while this is fresh (power_monitoring.py)
STOP = DIR + "/stop.json"     # time parked so far this stop, so a reboot away resumes the same budget
FLUSH_S = 180                # before Sentry's last sleep: how long the outbox gets to reach Forge
FIX = DIR + "/last_fix.json"
HOME = "/data/canopy/garage.json"
FORGE = os.environ.get("CANOPY_SENTRY_URL", "https://forge.mpvt.io/canopy/sentry")
TOKEN_PATH = "/data/canopy/forge_token"
USER_AGENT = "canopy-sentry/1"   # Cloudflare refuses the default urllib agent


def dist_m(a, b):
  la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
  h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
  return 2 * 6371000.0 * math.asin(min(1.0, math.sqrt(h)))


class Decision:
  __slots__ = ("watch", "topup", "sleep", "reason", "notice")

  def __init__(self, watch=False, topup=False, sleep=False, reason="", notice=False):
    self.watch, self.topup, self.sleep, self.reason, self.notice = watch, topup, sleep, reason, notice


class Arm:
  """What Sentry should do this second. Pure: the caller supplies time, location, 12 V and whether anyone is busy.

  Away from home (or where is unknown) Sentry owns the comma: it watches until its own floor or time budget, then
  says so once (Decision.notice) and sleeps. A reboot away resumes the same stop: spent_s carries the time already
  parked (sentry.py saves it), so the budget is per parked stop, not per boot. At home the schedule decides the sleep
  (home_idle_s, schedule.py) and Sentry never watches. The low park state (park_power.py) is a home-only fallback.
  """

  def __init__(self, spent_s=0.0, born=None):
    self._new_stop(None)
    self.spent = float(spent_s or 0.0)
    self.born = born

  def _new_stop(self, now):
    self.since = now
    self.spent = 0.0
    self.requests = 0
    self.pending = None       # time of the top-up request still waiting for a rise
    self.last_good = None     # when a top-up last showed a rise
    self.cut = False
    self.told = False         # "Sentry is stopping" said for this stop

  def parked_s(self, now):
    return 0.0 if self.since is None else self.spent + now - self.since

  def tick(self, now, offroad, at_home, v, busy, off, low=False, home_idle_s=HOME_SLEEP_S):
    if self.born is None:
      self.born = now
    if not offroad:
      self._new_stop(None)
      return Decision(reason="driving")
    if self.since is None:
      self.since = now
    parked_s = self.parked_s(now)
    young = now - self.born < MIN_UP_S   # never shut down in the first minutes after a boot (it may be the ignition)
    if at_home:
      if low:
        return Decision(reason="low_park")   # fallback only: the comma did not stay off
      return Decision(sleep=parked_s >= home_idle_s and not busy and not young, reason="home")
    if off:
      return Decision(reason="off")
    topup = False
    if v is not None:
      if self.pending is not None:
        if v >= TOPUP_RISE_V:
          self.pending, self.last_good = None, now
        elif now - self.pending > TOPUP_WAIT_S:
          self.pending = None   # no rise: the phone or the car never got it
      if v < CUTOFF_V:
        self.cut = True
      elif self.cut and v >= UNCUT_V:
        self.cut = False
      if (v < TOPUP_V and self.pending is None and self.requests < TOPUP_MAX
          and (self.last_good is None or now - self.last_good >= TOPUP_GAP_S)):
        topup, self.pending = True, now
        self.requests += 1
    stop = "low_12v" if self.cut else ("budget" if parked_s >= WATCH_MAX_S else None)
    if stop:
      # a top-up still on its way gets its chance before the comma goes off for good
      waiting = self.pending is not None and now - self.pending <= TOPUP_WAIT_S
      notice = not self.told and not waiting
      self.told = self.told or notice
      return Decision(topup=topup, sleep=not busy and not young and not waiting and self.told, reason=stop, notice=notice)
    if parked_s < ARM_DELAY_S:
      return Decision(topup=topup, reason="arming")
    return Decision(watch=True, topup=topup, reason="watching")


class Motion:
  """Motion on a small luma frame: a slow background, two changed frames in a row, light changes ignored."""

  def __init__(self):
    self.bg = None
    self.n = 0
    self.streak = 0
    self.last_hit = -1e9

  def feed(self, y, now):
    """(score, triggered). score is the share of changed pixels."""
    f = y.astype(np.float32)
    if self.bg is None or self.bg.shape != f.shape:
      self.bg, self.n, self.streak = f, 1, 0
      return 0.0, False
    self.n += 1
    if abs(float(f.mean()) - float(self.bg.mean())) > GLOBAL_DELTA:
      self.bg, self.streak = f, 0   # the light changed: start the background again
      return 0.0, False
    score = float((np.abs(f - self.bg) > PIXEL_DELTA).mean())
    self.bg += BG_ALPHA * (f - self.bg)
    if self.n <= WARMUP_FRAMES:
      return score, False
    self.streak = self.streak + 1 if score >= MOTION_FRAC else 0
    if self.streak >= 2 and now - self.last_hit >= COOLDOWN_S:
      self.last_hit, self.streak = now, 0
      return score, True
    return score, False


def luma_small(buf, target_w=SMALL_W):
  """The camera's luma plane, decimated to about target_w wide, as uint8. None on a buffer it cannot read."""
  try:
    w, h, stride = int(buf.width), int(buf.height), int(buf.stride)
    data = getattr(buf, "data", None)
    raw = np.frombuffer(data if data is not None else buf.buf, dtype=np.uint8)
    if raw.size < stride * h:
      return None
    k = max(1, w // int(target_w))
    return np.ascontiguousarray(raw[:stride * h].reshape(h, stride)[::k, :w:k][:, :w // k])
  except Exception:
    return None


def _log(kind, **kw):
  try:
    os.makedirs(DIR, exist_ok=True)
    with open(LOG, "a") as f:
      f.write(json.dumps({"t": round(time.time(), 1), "kind": kind, **kw}) + "\n")
  except OSError:
    pass


def _token():
  try:
    with open(TOKEN_PATH) as f:
      return f.read().strip()
  except OSError:
    return ""


def _post(path, body, timeout=20):
  req = urllib.request.Request(FORGE + path, data=json.dumps(body).encode(), method="POST",
                               headers={"Content-Type": "application/json", "X-Canopy-Token": _token(), "User-Agent": USER_AGENT})
  with urllib.request.urlopen(req, timeout=timeout) as r:
    return json.loads(r.read() or b"{}")


def _send_event(shots, meta, on_verdict=None):
  try:
    res = _post("/event", {**meta, "jpegs": [base64.b64encode(j).decode() for j in shots]})
    _log("verdict", id=meta["id"], verdict=res.get("verdict"), detail=res.get("detail"))
    if on_verdict:
      on_verdict(meta["id"], res.get("verdict"))
  except Exception as e:
    _log("event_failed", id=meta["id"], error=type(e).__name__)


DISARMS = ("driving", "home", "off", "low_12v", "no_fix", "budget", "slept", "low_park")


def _send_state(reason, v):
  """Every disarm reason (and arming) goes to Forge's log too, so a quiet night can be told from a dead Sentry."""
  try:
    _post("/state", {"reason": reason, "v": v}, timeout=15)
  except Exception:
    pass


def _shipper():
  """Clips in the outbox go to Forge whenever it is reachable: parked on LTE, or later on the home Wi-Fi."""
  post = sc.http_post(FORGE + "/clip", _token, USER_AGENT)
  while True:
    try:
      sc.prune()
      sc.ship(post, log=_log)
    except Exception as e:
      _log("shipper_failed", error=type(e).__name__)
    time.sleep(sc.RETRY_S)


def _send_topup(meta):
  try:
    res = _post("/topup", meta, timeout=30)
    _log("topup_sent", ok=bool(res.get("ok")), detail=res.get("detail"))
  except Exception as e:
    _log("topup_failed", error=type(e).__name__)


def _home():
  try:
    with open(HOME) as f:
      g = json.load(f)
    return float(g["lat"]), float(g["lon"])
  except Exception:
    return None


def _load_fix():
  try:
    with open(FIX) as f:
      g = json.load(f)
    return float(g["lat"]), float(g["lon"])
  except Exception:
    return None


def _load_spent():
  try:
    with open(STOP) as f:
      return float(json.load(f)["parked_s"])
  except Exception:
    return 0.0


def _save_spent(parked_s):
  try:
    os.makedirs(DIR, exist_ok=True)
    if parked_s is None:
      if os.path.exists(STOP):
        os.remove(STOP)
      return
    with open(STOP + ".tmp", "w") as f:
      json.dump({"parked_s": round(parked_s)}, f)
    os.replace(STOP + ".tmp", STOP)
  except OSError:
    pass


def _write_v(v):
  try:
    os.makedirs(os.path.dirname(awake.V_FILE), exist_ok=True)
    with open(awake.V_FILE, "w") as f:
      f.write("%.2f" % v)
  except OSError:
    pass


def _flush_outbox(deadline_s=FLUSH_S):
  """The last clips go to Forge before the comma goes off (they would wait for the next drive otherwise)."""
  post = sc.http_post(FORGE + "/clip", _token, USER_AGENT)
  end = time.monotonic() + deadline_s
  while time.monotonic() < end:
    try:
      sc.ship(post, log=_log)
      if not sc.outbox_items():
        return True
    except Exception as e:
      _log("flush_failed", error=type(e).__name__)
    time.sleep(10)
  return False


def _touch(path):
  try:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a"):
      os.utime(path)
  except OSError:
    pass


def _rm_flag(path):
  try:
    os.remove(path)
  except OSError:
    pass


def _set_watch(on):
  try:
    if on:
      os.makedirs(DIR, exist_ok=True)
      open(WATCH_FLAG, "a").close()
    elif os.path.exists(WATCH_FLAG):
      os.remove(WATCH_FLAG)
  except OSError:
    pass


class Watcher:
  """The camera side: small frames for motion, three shots and a clip on a trigger. Only alive while Sentry watches."""

  def __init__(self):
    from msgq.visionipc import VisionIpcClient
    from openpilot.sunnypilot.canopy import parkcam
    self._pc = parkcam
    self._c = VisionIpcClient("camerad", parkcam.stream_of("cameraWideRoad"), True)
    self.motion = Motion()
    self.next_at = 0.0
    self.clips = sc.Clips(log=_log)
    self.rec = sc.Recorder(self.clips)

  def close(self, now):
    self.clips.tick(now, watching=False)
    self.rec.close()

  def _recv(self):
    try:
      if not self._c.is_connected() and not self._c.connect(False):
        return None
      return self._c.recv(200)
    except Exception:
      return None

  def step(self, now, where):
    b = self.rec.take_bump()
    if b is not None:
      eid = "%d" % int(time.time() * 1000)
      got = self.clips.trigger(eid, now, {"t": round(time.time(), 1), "where": where}, bump=True)
      _log("bump", id=eid, clip=got)
    self.clips.tick(now)
    if now < self.next_at:
      return
    self.next_at = now + 1.0 / WATCH_FPS
    buf = self._recv()
    if buf is None:
      return
    y = luma_small(buf)
    if y is None:
      return
    score, hit = self.motion.feed(y, now)
    if score >= MOTION_FRAC:
      self.clips.motion(now)
    if not hit:
      return
    eid = "%d" % int(time.time() * 1000)
    got = self.clips.trigger(eid, now, {"t": round(time.time(), 1), "where": where, "score": round(score, 4)})
    if got != "start":
      _log("motion", id=eid, score=round(score, 4), clip=got)   # the open clip or the gap after it covers this one
      return
    shots = []
    for i in range(SHOTS):
      b = buf if i == 0 else self._recv()
      enc = self._pc.encode(self._pc.rgb(b, SHOT_W), SHOT_W, 70) if b is not None else None
      if enc:
        shots.append(enc[0])
      if i < SHOTS - 1:
        time.sleep(SHOT_GAP_S)
    meta = {"id": eid, "score": round(score, 4), "where": where}
    _log("motion", id=eid, score=meta["score"], shots=len(shots), clip=got)
    if shots:
      threading.Thread(target=_send_event, args=(shots, meta, self.clips.verdict), daemon=True).start()


def main():
  try:
    os.nice(15)
  except OSError:
    pass
  from openpilot.cereal import messaging
  from openpilot.common.params import Params
  from openpilot.common.gps import get_gps_location_service
  params = Params()
  gps = get_gps_location_service(params)
  sm = messaging.SubMaster(["deviceState", "peripheralState", gps])
  arm, watcher = Arm(spent_s=_load_spent()), None
  park = pp.Park(pp.count_boot(True))   # a drive resets it within a second of starting
  last_report, last_offroad = -pp.REPORT_S, True
  v_lpf, v_t, amps = None, None, None
  fix, home = _load_fix(), _home()
  last_reason, last_fix_save, last_spent_save, prev_offroad, last_own = None, 0.0, 0.0, True, 0.0
  _set_watch(False)
  threading.Thread(target=_shipper, daemon=True).start()
  while True:
    sm.update(100)
    now = time.monotonic()
    offroad = not sm["deviceState"].started
    if sm.updated["peripheralState"]:
      v = sm["peripheralState"].voltage / 1000.0
      amps = sm["peripheralState"].current / 1000.0
      if 6.0 < v < 20.0:
        dt = 0.0 if v_t is None else now - v_t
        v_lpf = v if v_lpf is None else v_lpf + (v - v_lpf) * min(1.0, dt / V_TAU_S)
        v_t = now
    if sm.updated[gps]:
      g = sm[gps]
      if getattr(g, "hasFix", True) and abs(g.latitude) > 0.1:
        fix = (g.latitude, g.longitude)
        if now - last_fix_save > 5:   # the car does not move once it is off: the last fix is where it is parked
          last_fix_save = now
          try:
            os.makedirs(DIR, exist_ok=True)
            with open(FIX, "w") as f:
              json.dump({"lat": fix[0], "lon": fix[1]}, f)
          except OSError:
            pass
    at_home = None if (fix is None or home is None) else dist_m(fix, home) <= AWAY_M
    if not offroad and prev_offroad:
      schedule.log_drive(time.time())
      _save_spent(None)
    prev_offroad = offroad
    low = park.tick(offroad, at_home is True)
    busy = awake.status(v_lpf)["held"] if offroad else False
    idle_s = schedule.home_idle_s(time.time(), v_lpf) if at_home else HOME_SLEEP_S
    d = arm.tick(now, offroad, at_home, v_lpf, busy, os.path.exists(OFF_FLAG), low=low, home_idle_s=idle_s)
    if offroad and now - last_spent_save >= 60:
      last_spent_save = now
      _save_spent(arm.parked_s(now))
      if v_lpf is not None:
        _write_v(v_lpf)
    if v_lpf is not None and (now - last_report >= pp.REPORT_S or offroad != last_offroad):
      last_report, last_offroad = now, offroad   # and at once when a drive starts or ends, so Forge expects silence
      threading.Thread(target=pp.report, args=(_post, v_lpf, amps, at_home, park.boots, low),
                       kwargs={"driving": not offroad}, daemon=True).start()
    if d.reason != last_reason:
      _log("state", reason=d.reason, v=None if v_lpf is None else round(v_lpf, 2), home=at_home)
      if d.reason in DISARMS + ("watching",) and not (d.reason == "driving" and last_reason in (None, "driving")):
        threading.Thread(target=_send_state, args=(d.reason, None if v_lpf is None else round(v_lpf, 2)), daemon=True).start()
      last_reason = d.reason
    if d.topup:
      _log("topup_request", v=round(v_lpf, 2), n=arm.requests)
      threading.Thread(target=_send_topup, args=({"v": round(v_lpf, 2), "n": arm.requests},), daemon=True).start()
    owns = offroad and d.reason in ("watching", "arming")
    if owns and now - last_own >= 30:
      last_own = now
      _touch(OWN_FLAG)
    elif not owns and last_own:
      last_own = 0.0
      _rm_flag(OWN_FLAG)
    if d.notice:
      if watcher is not None:
        watcher.close(now)   # a clip still open is finished as it stands and shipped below
        watcher = None
      _set_watch(False)
      shipped = _flush_outbox()
      _log("stopping", reason=d.reason, v=None if v_lpf is None else round(v_lpf, 2), shipped=shipped)
      try:   # Forge tells Mark's phone once: "Sentry is stopping to save the car's battery", with the 12 V
        _post("/state", {"reason": d.reason, "v": None if v_lpf is None else round(v_lpf, 2), "stopping": True}, timeout=20)
      except Exception:
        pass
    if d.sleep:
      if watcher is not None:
        watcher.close(now)
        watcher = None
      _set_watch(False)
      _log("home_sleep" if at_home else "sleep", reason=d.reason, v=None if v_lpf is None else round(v_lpf, 2))
      pp.report(_post, v_lpf, amps, at_home, park.boots, low, sleeping=True)   # so Forge expects the silence
      params.put_bool("DoShutdown", True)
      time.sleep(60)
      continue
    _set_watch(d.watch)
    if d.watch:
      if watcher is None:
        try:
          watcher = Watcher()
        except Exception as e:
          _log("watch_failed", error=type(e).__name__)
          time.sleep(5)
          continue
      watcher.step(now, None if fix is None else [round(fix[0], 5), round(fix[1], 5)])
    elif watcher is not None:
      watcher.close(now)   # ignition, the 12 V floor, home: the open clip is finished as it stands
      watcher = None


if __name__ == "__main__":
  main()
