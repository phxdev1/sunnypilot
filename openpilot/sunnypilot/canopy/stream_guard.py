"""Dec 7: the live video encoder never outlives the drive.

canopy/livevideo.py set the param IsLiveStreaming while a head unit watched the road view, and camerad,
stream_encoderd and webrtcd all run while it is set. hudd is an onroad process: when the car turns off the manager
stops it, and a hudd that is killed cannot clear the param, so the camera ran all night on the 12 V battery.
Dec 10: livevideo now turns the encoder on with its own flag file (livevideo.LIVE_FLAG, onroad only), so a stale flag
is inert offroad; the guard still removes it, here and once when the manager starts, so it cannot carry into the next
drive and run the encoder with nobody watching.

The manager calls tick() once a loop. One loop after the car turns off (hudd has been told to stop) the param is
cleared, and once more RECHECK_S later, after the manager's kill deadline, in case a head unit's last keepalive reached
a hudd that was not dead yet. After that the guard is idle until the next drive, so a live view started on purpose
while parked (comma connect) is left alone. Sentry Mode owns the camera while SentryActive is set: nothing is cleared.
"""
import os
import time

from openpilot.sunnypilot.canopy.livevideo import LIVE_FLAG

RECHECK_S = 6.0   # the manager kills a process 5 s after asking it to stop
KEYS = ("LivestreamRequestKeyframe", "LivestreamEncoderBitrate")


class StreamGuard:
  def __init__(self, params, clock=time.monotonic, flag=None):
    self._p, self._clock, self._flag = params, clock, LIVE_FLAG if flag is None else flag
    self._remove_flag()      # the manager just started: no hudd is up, any flag is left from before
    self._prev = False
    self._state = "idle"     # idle, armed (clear on the next loop), recheck (clear once more at _at)
    self._at = 0.0

  def _bool(self, key):
    try:
      return bool(self._p.get_bool(key))
    except Exception:
      return False           # a param this openpilot does not have (SentryActive before Sentry Mode exists)

  def _remove_flag(self):
    try:
      os.remove(self._flag)
      return True
    except Exception:
      return False           # not there (the usual case), or unremovable: the gate is onroad only anyway

  def _clear(self):
    """True when the stream was on and is now off."""
    flag = self._remove_flag()
    if self._bool("SentryActive") or not self._bool("IsLiveStreaming"):
      return flag
    try:
      self._p.put_bool("IsLiveStreaming", False)
    except Exception:
      return False
    for k in KEYS:
      try:
        self._p.remove(k)
      except Exception:
        pass
    return True

  def tick(self, started):
    """Once per manager loop with deviceState.started. Returns True on a loop that turned the stream off."""
    started = bool(started)
    prev, self._prev = self._prev, started
    if started:
      self._state = "idle"
      return False
    if prev:                 # the car just turned off: the manager signals hudd on this same loop
      self._state = "armed"
      return False
    if self._state == "armed":
      self._state, self._at = "recheck", self._clock() + RECHECK_S
      return self._clear()
    if self._state == "recheck" and self._clock() >= self._at:
      self._state = "idle"
      return self._clear()
    return False
