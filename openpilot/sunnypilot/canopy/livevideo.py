"""The road camera as live H.264 for the head unit (GET /video on hudd).

openpilot already has a hardware encoder for comma's own live view: stream_encoderd publishes
livestreamNarrowRoadEncodeData (H.264, 1280 x 720 here, a keyframe every 5 frames). This module turns it on while a
head unit watches, reads its frames on one thread and hands them to every reader. The JPEG feed (parkcam.py) stays as
the fallback.

Dec 10: the encoder is turned on by Canopy's own flag file (LIVE_FLAG, read by process_config.canopy_live, onroad
only), not by IsLiveStreaming. That param also starts webrtcd, and upstream webrtcd (commaai #39526) clears it 30 s
after it starts when no WebRTC peer has connected, which stopped stream_encoderd under a watching head unit.

The wire format is small and self-framed so the phone needs no H.264 parsing to find a frame:
  b"CVF1", then per frame: u32 length (big endian), u8 flags (1 = keyframe), u64 pts in microseconds, payload.
The payload is Annex B: a keyframe carries SPS and PPS in front (the encoder's header field).

A reader that falls behind never builds a queue: when it is more than LAG_FRAMES behind the newest frame it skips to
the next keyframe (asking the encoder for one), so the picture jumps forward instead of drifting seconds late.
"""
import os
import threading
import time

TOPIC = "livestreamNarrowRoadEncodeData"
KEYFRAME_FLAG = 0x8          # V4L2_BUF_FLAG_KEYFRAME on the encode index
RING = 90                    # frames kept for readers (4.5 s at 20 fps)
LAG_FRAMES = 8               # Dec 4: behind by more than this (400 ms): skip to the next keyframe. 3 (150 ms) tripped on ordinary hotspot jitter and the skips showed as stutter; the phone now paces playout itself
IDLE_S = 20.0                # the encoder stays on this long after the last reader
BITRATE = 2_000_000          # Dec 4: HEVC with a long GOP (Dec 2 was H.264, 3 Mbit/s); the UDP sender adapts it from the head unit's reports
MAGIC = b"CVF1"
LIVE_FLAG = "/data/canopy/live/watching"   # stream_encoderd runs onroad while this exists (process_config.canopy_live)


def wall_us(eof_ns, boot_now=None, wall_now=None):
  """Dec 2: a frame's capture time as wall-clock microseconds (the pts on the wire), from the encoder's end-of-frame time
  (nanoseconds since boot). The head unit subtracts it from its own clock to show how far behind the road it is."""
  boot_now = time.clock_gettime(time.CLOCK_BOOTTIME) if boot_now is None else boot_now
  wall_now = time.time() if wall_now is None else wall_now
  return int((wall_now - (boot_now - eof_ns / 1e9)) * 1e6)


class Frame:
  __slots__ = ("seq", "key", "pts_us", "data", "hevc")

  def __init__(self, seq, key, pts_us, data, hevc=False):
    self.seq, self.key, self.pts_us, self.data, self.hevc = seq, key, pts_us, data, hevc

  def flags(self):
    """bit 0 keyframe, bit 1 HEVC (Dec 4: LivestreamCodec; a head unit picks its decoder from the first keyframe)."""
    return (1 if self.key else 0) | (2 if self.hevc else 0)

  def packed(self):
    n = len(self.data)
    return n.to_bytes(4, "big") + bytes([self.flags()]) + int(self.pts_us).to_bytes(8, "big") + self.data


class Hub:
  """The newest frames, in order, for any number of readers."""

  def __init__(self, ring=RING, clock=time.monotonic):
    self._cv = threading.Condition()
    self._frames = []
    self._seq = 0
    self._ring = ring
    self._clock = clock
    self._touched = clock()

  def publish(self, key, pts_us, data, hevc=False):
    with self._cv:
      self._seq += 1
      self._frames.append(Frame(self._seq, bool(key), pts_us, bytes(data), bool(hevc)))
      if len(self._frames) > self._ring:
        del self._frames[:len(self._frames) - self._ring]
      self._cv.notify_all()

  def touch(self):
    self._touched = self._clock()

  def idle_s(self):
    return self._clock() - self._touched

  def newest_seq(self):
    with self._cv:
      return self._seq

  def last_key_seq(self):
    """The seq of the newest keyframe held, or 0."""
    with self._cv:
      for f in reversed(self._frames):
        if f.key:
          return f.seq
      return 0

  def after(self, last, timeout, need_key=False):
    """The next frame after seq last (the next keyframe when need_key), waiting up to timeout; None on timeout."""
    end = self._clock() + timeout
    with self._cv:
      while True:
        for f in self._frames:
          if f.seq > last and (f.key or not need_key):
            return f
        left = end - self._clock()
        if left <= 0:
          return None
        self._cv.wait(left)


class LiveVideo:
  """Turns the livestream encoder on while someone watches and pumps its frames into a Hub."""

  def __init__(self, params=None, sub_factory=None, clock=time.monotonic, idle_s=IDLE_S, flag=None):
    self.hub = Hub(clock=clock)
    self._flag = LIVE_FLAG if flag is None else flag
    self._params = params
    self._sub_factory = sub_factory
    self._clock = clock
    self._idle_s = idle_s
    self._lock = threading.Lock()
    self._thread = None
    self._we_started = False
    self.closed = False        # Dec 7: set by shutdown(); start() is a no-op from then on
    self.frames = 0
    self.err = None

  def _p(self):
    if self._params is None:
      from openpilot.common.params import Params
      self._params = Params()
    return self._params

  def request_keyframe(self):
    """Ask the encoder for one keyframe. encoderd reads the param before every frame and never clears it, so the pump
    clears it when the keyframe arrives: left set, every frame was an IDR (about 24 KB each, 4 Mbit/s for a picture a
    P-frame stream gives at a fraction of that)."""
    self._kf_wanted = True
    try:
      self._p().put_bool("LivestreamRequestKeyframe", True)
    except Exception:
      pass

  def want_hevc(self):
    """Dec 4: a head unit that decodes HEVC is watching: the live encoder uses HEVC from its next start (encoderd reads
    LivestreamCodec when it opens the encoder, at the start of a drive), so the change never cuts a stream in half."""
    try:
      p = self._p()
      if p.get("LivestreamCodec") != "hevc":   # a STRING param comes back as str
        p.put("LivestreamCodec", "hevc")
    except Exception:
      pass

  def set_bitrate(self, bps):
    """Dec 4: the UDP sender's adaptive bitrate. encoderd reads the param before every frame."""
    try:
      self._p().put("LivestreamEncoderBitrate", int(bps))
    except Exception:
      pass

  def _keyframe_seen(self):
    if getattr(self, "_kf_wanted", False):
      self._kf_wanted = False
      try:
        self._p().put_bool("LivestreamRequestKeyframe", False)
      except Exception:
        pass

  def start(self):
    if self.closed:
      return
    self.hub.touch()
    with self._lock:
      if self._thread is not None:
        return
      try:
        p = self._p()
        if not p.get_bool("IsLiveStreaming"):   # comma connect owns the bitrate while it watches
          p.put("LivestreamEncoderBitrate", BITRATE)   # read by encoderd before every frame
        os.makedirs(os.path.dirname(self._flag), exist_ok=True)
        with open(self._flag, "a"):
          pass
        self._we_started = True
      except Exception as e:
        self.err = type(e).__name__
      self._thread = threading.Thread(target=self._run, name="canopy-livevideo", daemon=True)
      self._thread.start()
    self.request_keyframe()

  def _sub(self):
    if self._sub_factory is not None:
      return self._sub_factory()
    from openpilot.cereal import messaging
    return messaging.sub_sock("livestreamNarrowRoadEncodeData", conflate=False, timeout=200)   # = TOPIC; a literal so the service-name test reads it

  def _run(self):
    try:
      sock = self._sub()
    except Exception as e:
      self.err = type(e).__name__
      self._stop()
      return
    try:
      while not self.closed and self.hub.idle_s() <= self._idle_s:
        msg = sock.receive(non_blocking=False) if hasattr(sock, "receive") else None
        if msg is None:
          continue
        try:
          from openpilot.cereal import messaging
          ev = messaging.log_from_bytes(msg)
          ed = getattr(ev, ev.which())
          key = bool(int(ed.idx.flags) & KEYFRAME_FLAG)
          if key:
            self._keyframe_seen()
          hevc = str(ed.idx.type) == "fullHEVC"
          self.hub.publish(key, wall_us(int(ed.idx.timestampEof)), bytes(ed.header) + bytes(ed.data), hevc)
          self.frames += 1
        except Exception as e:
          self.err = type(e).__name__
    finally:
      self._stop()

  def shutdown(self):
    """Dec 7: hudd is going away (the car turned off). The manager kills hudd before the idle timer can run, and what
    this class set kept the encoder running all night. Ends the pump, clears what this object set and refuses every
    later start, so a head unit's last keepalive cannot turn the encoder back on."""
    self.closed = True
    self._stop()

  def _stop(self):
    with self._lock:
      self._thread = None
      if self._we_started:
        try:
          os.remove(self._flag)
        except FileNotFoundError:
          pass
        except Exception:
          pass
        try:
          p = self._p()
          if not p.get_bool("IsLiveStreaming"):   # comma connect still watching: its encoder settings stay
            p.put_bool("LivestreamRequestKeyframe", False)
            p.remove("LivestreamEncoderBitrate")
        except Exception:
          pass
        self._we_started = False


def stream(live, write, stopped, lag_frames=LAG_FRAMES):
  """Write frames from live to write() until stopped() or the reader leaves (write raises). Starts on a keyframe and
  skips forward to the next keyframe whenever this reader is more than lag_frames behind, so it never lags."""
  live.start()
  write(MAGIC)
  k = live.hub.last_key_seq()   # start on the newest keyframe held (at most a GOP old) so a picture shows at once
  last, need_key = (k - 1 if k else live.hub.newest_seq()), True
  if not k:
    live.request_keyframe()
  while not stopped():
    live.hub.touch()
    f = live.hub.after(last, 0.25, need_key)
    if f is None:
      live.start()   # the pump ends itself when idle or on a failure; a reader still here brings it back
      continue
    if not need_key and live.hub.newest_seq() - f.seq > lag_frames:
      need_key = True   # this reader is behind: drop to the next keyframe
      live.request_keyframe()
      last = f.seq
      continue
    live.hub.touch()   # before a write that may block, so a slow reader never lets the encoder idle out
    write(f.packed())
    last, need_key = f.seq, False
