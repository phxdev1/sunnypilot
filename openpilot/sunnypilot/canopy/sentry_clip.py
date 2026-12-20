"""Canopy Sentry clips (Dec 21, Part C full phase): the encoder ring, one clip per event, the outbox to Forge.

While Sentry watches, stream_encoderd runs (process_config.py, sentry_watch) and this keeps the last RING_S of the wide
road camera's livestream packets, and the cabin camera's. A motion trigger opens a Recording at the last keyframe at or
before PRE_S earlier; Forge's confirm (the three shots sentry.py already sends) keeps or drops it. A kept clip runs until
POST_S after the last motion, capped at MAX_S; triggers while it runs extend it and for CLIP_GAP_S after it nothing new
opens, so one loiterer is one clip. A bump (accelerometer) always records, with the cabin camera too; motion never
records the cabin (privacy, Mark).

The clip is the encoder's own Annex B stream (HEVC by default, LivestreamCodec), no re-encode and no audio; Forge muxes
it to mp4. It waits in OUTBOX until Forge answers ok, under OUTBOX_MAX_BYTES, and is deleted after KEEP_DAYS whatever.
"""
import json
import os
import threading
import time
import urllib.request
from collections import deque

RING_S = 12.0                # PRE_S plus one livestream GOP (100 frames at 20 fps) plus slack
PRE_S = 5.0
POST_S = 5.0
MAX_S = 60.0
CLIP_GAP_S = 120.0
CONFIRM_WAIT_S = 30.0        # no answer from Forge (LTE down): keep the clip, Forge judges it from its frames later
KEYFRAME_FLAG = 0x8          # V4L2_BUF_FLAG_KEYFRAME, as livevideo.py
BUMP_MS2 = 2.5               # accelerometer jolt over the slow mean that counts as a bump on a parked car
BUMP_TAU_S = 5.0
KEEP_DAYS = 14
OUTBOX_MAX_BYTES = 400 * 1024 * 1024
RETRY_S = 60.0

OUTBOX = "/data/canopy/sentry/outbox"


class Ring:
  """The last keep_s of (t, key, data) packets."""

  def __init__(self, keep_s=RING_S):
    self.keep_s = keep_s
    self.p = deque()

  def add(self, t, key, data):
    self.p.append((t, key, data))
    while self.p and t - self.p[0][0] > self.keep_s:
      self.p.popleft()

  def from_key(self, t):
    """Packets from the newest keyframe at or before t (the oldest keyframe when none is that old)."""
    start = None
    for i, (pt, key, _) in enumerate(self.p):
      if key and (start is None or pt <= t):
        start = i
      if pt > t and start is not None:
        break
    return [] if start is None else list(self.p)[start:]


class Recording:
  """One clip on disk: pre-roll from the rings, then live packets until it is done."""

  def __init__(self, eid, now, road_pre, cabin_pre, bump, path_base, meta):
    self.eid, self.bump, self.meta = eid, bump, meta
    self.t_event = self.last_motion = now
    self.status = "keep" if bump else "pending"
    self.verdict = None
    self.base = path_base
    self.files = {"road": open(path_base + ".road.part", "wb")}
    if bump:
      self.files["cabin"] = open(path_base + ".cabin.part", "wb")
    self.t0 = {}
    for cam, pre in (("road", road_pre), ("cabin", cabin_pre)):
      for t, key, data in pre:
        self.add(cam, t, key, data)

  def add(self, cam, t, key, data):
    f = self.files.get(cam)
    if f is None:
      return
    if cam not in self.t0:
      if not key:
        return   # a clip starts on a keyframe so it plays from its first byte
      self.t0[cam] = t
    f.write(data)

  def motion(self, now):
    self.last_motion = now

  def start(self):
    return self.t0.get("road", self.t_event)

  def done(self, now):
    return now - self.last_motion >= POST_S or now - self.start() >= MAX_S

  def close(self, now, why):
    """Finish: drop it, or rename the parts and write the JSON the uploader ships. Returns the json path or None."""
    for f in self.files.values():
      f.close()
    if self.status == "drop" or "road" not in self.t0:
      for cam in self.files:
        _rm(self.base + ".%s.part" % cam)
      return None
    parts = []
    for cam in self.files:
      if cam in self.t0:
        os.replace(self.base + ".%s.part" % cam, self.base + "." + cam)
        parts.append({"cam": cam, "n": os.path.getsize(self.base + "." + cam)})
      else:
        _rm(self.base + ".%s.part" % cam)
    secs = round(min(now, self.start() + MAX_S) - self.start(), 1)
    meta = {**self.meta, "id": self.eid, "secs": secs, "pre_s": round(self.t_event - self.start(), 1), "end": why,
            "trigger": "bump" if self.bump else "motion", "verdict": self.verdict, "parts": parts}
    tmp = self.base + ".json.part"
    with open(tmp, "w") as f:
      json.dump(meta, f)
    os.replace(tmp, self.base + ".json")
    return self.base + ".json"


def _rm(p):
  try:
    os.remove(p)
  except OSError:
    pass


class Clips:
  """Triggers to recordings: one open at a time, extended by more motion, a gap after it. Pure apart from the files."""

  def __init__(self, outbox=OUTBOX, log=None):
    self.outbox = outbox
    self.road, self.cabin = Ring(), Ring()
    self.rec = None
    self.gap_until = -1e9
    self.log = log or (lambda kind, **kw: None)
    self._lock = threading.Lock()

  def packet(self, cam, t, key, data):
    with self._lock:
      (self.road if cam == "road" else self.cabin).add(t, key, data)
      if self.rec is not None:
        self.rec.add(cam, t, key, data)

  def trigger(self, eid, now, meta, bump=False):
    """"start" | "extend" | "gap". A bump during a motion clip turns that clip into a kept bump clip from here on."""
    with self._lock:
      if self.rec is not None:
        self.rec.motion(now)
        if bump and not self.rec.bump:
          self.rec.bump, self.rec.status = True, "keep"
          self.rec.files["cabin"] = open(self.rec.base + ".cabin.part", "wb")
          for t, key, data in self.cabin.from_key(now - PRE_S):
            self.rec.add("cabin", t, key, data)
        return "extend"
      if now < self.gap_until and not bump:
        return "gap"
      os.makedirs(self.outbox, exist_ok=True)
      t = now - PRE_S
      self.rec = Recording(eid, now, self.road.from_key(t), self.cabin.from_key(t) if bump else [], bump,
                           os.path.join(self.outbox, eid), meta)
      return "start"

  def motion(self, now):
    with self._lock:
      if self.rec is not None:
        self.rec.motion(now)

  def verdict(self, eid, v):
    """Forge's confirm for the event that opened the clip: person or vehicle keeps it, nothing drops it."""
    with self._lock:
      if self.rec is not None and self.rec.eid == eid and self.rec.status == "pending":
        self.rec.verdict = v
        self.rec.status = "keep" if v in ("person", "vehicle") else "drop" if v == "nothing" else "pending"

  def tick(self, now, watching=True):
    """Close the clip when it is done, dropped, unconfirmed too long kept, or Sentry stopped watching. Json path or None."""
    with self._lock:
      r = self.rec
      if r is None:
        return None
      if r.status == "pending" and now - r.t_event >= CONFIRM_WAIT_S:
        r.status = "keep"
      why = None
      if r.status == "drop":
        why = "dropped"
      elif not watching:
        why = "disarmed"
      elif r.status == "keep" and r.done(now):
        why = "max" if now - r.start() >= MAX_S else "quiet"
      elif r.status == "pending" and now - r.start() >= MAX_S:
        why = "max"
      if why is None:
        return None
      self.rec = None
      self.gap_until = now + CLIP_GAP_S if why != "dropped" else -1e9
      path = r.close(now, why)
      self.log("clip" if path else "clip_dropped", id=r.eid, end=why, verdict=r.verdict)
      return path


class Bump:
  """A jolt on the accelerometer over its slow mean."""

  def __init__(self):
    self.mean = None
    self.t = None

  def feed(self, a, now):
    if self.mean is None:
      self.mean, self.t = list(a), now
      return False
    k = min(1.0, (now - self.t) / BUMP_TAU_S)
    self.t = now
    d = sum((x - m) ** 2 for x, m in zip(a, self.mean)) ** 0.5
    self.mean = [m + (x - m) * k for x, m in zip(a, self.mean)]
    return d >= BUMP_MS2


def outbox_items(outbox=OUTBOX):
  """Finished clips waiting for Forge, oldest first: [(json path, meta)]."""
  try:
    names = sorted(n for n in os.listdir(outbox) if n.endswith(".json"))
  except OSError:
    return []
  out = []
  for n in names:
    p = os.path.join(outbox, n)
    try:
      with open(p) as f:
        out.append((p, json.load(f)))
    except (OSError, ValueError):
      _rm(p)
  return out


def _files_of(json_path, meta):
  base = json_path[:-len(".json")]
  return [base + "." + part["cam"] for part in meta.get("parts", [])]


def remove(json_path, meta):
  for p in _files_of(json_path, meta):
    _rm(p)
  _rm(json_path)


def prune(outbox=OUTBOX, now_wall=None, max_bytes=OUTBOX_MAX_BYTES, keep_days=KEEP_DAYS):
  """Expire clips older than keep_days, then the oldest until the outbox fits max_bytes. Returns how many went."""
  now_wall = time.time() if now_wall is None else now_wall
  items = outbox_items(outbox)
  gone = 0
  sizes = []
  for p, m in items:
    if now_wall - float(m.get("t", now_wall)) > keep_days * 86400:
      remove(p, m)
      gone += 1
    else:
      sizes.append((p, m, sum(os.path.getsize(f) for f in _files_of(p, m) if os.path.exists(f))))
  total = sum(s for _, _, s in sizes)
  for p, m, s in sizes:
    if total <= max_bytes:
      break
    remove(p, m)
    total -= s
    gone += 1
  try:
    for n in os.listdir(outbox):   # parts a crash left behind
      if n.endswith(".part") and now_wall - os.path.getmtime(os.path.join(outbox, n)) > 2 * MAX_S + CONFIRM_WAIT_S:
        _rm(os.path.join(outbox, n))
  except OSError:
    pass
  return gone


def ship(post, outbox=OUTBOX, log=None):
  """Send each finished clip; delete it once Forge answers ok. post(meta, body) -> dict. Returns how many went."""
  sent = 0
  for p, m in outbox_items(outbox):
    files = _files_of(p, m)
    if not all(os.path.exists(f) for f in files):
      remove(p, m)
      continue
    body = b"".join(open(f, "rb").read() for f in files)
    try:
      res = post(m, body)
    except Exception as e:
      if log:
        log("ship_failed", id=m.get("id"), error=type(e).__name__)
      return sent    # offline: try again later, oldest first
    if res.get("ok"):
      remove(p, m)
      sent += 1
      if log:
        log("shipped", id=m.get("id"), severity=res.get("severity"))
  return sent


def http_post(url, token, user_agent):
  def post(meta, body):
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/octet-stream", "X-Canopy-Token": token(),
                                          "X-Sentry-Meta": json.dumps(meta, separators=(",", ":")),
                                          "User-Agent": user_agent})
    with urllib.request.urlopen(req, timeout=120) as r:
      return json.loads(r.read() or b"{}")
  return post


class Recorder:
  """The live side: encoder sockets into Clips, the accelerometer into Bump. A thread; only alive while Sentry watches."""

  def __init__(self, clips):
    self.clips = clips
    self.bump = Bump()
    self.bumped = None
    self.closed = False
    self.hevc = False
    self._t = threading.Thread(target=self._run, daemon=True)
    self._t.start()

  def _run(self):
    from openpilot.cereal import messaging
    socks = {"road": messaging.sub_sock("livestreamWideRoadEncodeData", conflate=False, timeout=100),
             "cabin": messaging.sub_sock("livestreamCabinEncodeData", conflate=False, timeout=100)}
    accel = messaging.sub_sock("accelerometer", conflate=False, timeout=10)
    while not self.closed:
      for cam, sock in socks.items():
        for msg in messaging.drain_sock_raw(sock, wait_for_one=(cam == "road")):
          try:
            ev = messaging.log_from_bytes(msg)
            ed = getattr(ev, ev.which())
            key = bool(int(ed.idx.flags) & KEYFRAME_FLAG)
            if cam == "road":
              self.hevc = str(ed.idx.type) == "fullHEVC"
            self.clips.packet(cam, time.monotonic(), key, bytes(ed.header) + bytes(ed.data))
          except Exception:
            pass
      for msg in messaging.drain_sock_raw(accel):
        try:
          ev = messaging.log_from_bytes(msg)
          v = list(ev.accelerometer.acceleration.v)
          if len(v) == 3 and self.bump.feed(v, time.monotonic()):
            self.bumped = time.monotonic()
        except Exception:
          pass

  def take_bump(self):
    b, self.bumped = self.bumped, None
    return b

  def close(self):
    self.closed = True
