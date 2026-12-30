"""How often the comma's screen is drawn while driving (Mark, Dec 29: "We can track eye gaze, why aren't we bumping it when I look and we
could nearly stop it when I'm not").

It drew 60 frames a second at 10.5 ms of CPU each, 73% of core 5, where plannerd and radard run, for a camera that makes 20. Now:
  looking at it          LOOK_HZ, all the camera has
  looking elsewhere      AWAY_HZ
  alert, blinker, touch  every frame, and for BUSY_S after
Parked and in the menus nothing changes.

Looking = his head points at the comma: the driver camera sits in it, so the face's own yaw is near 0. Measured: 88 taps on the screen on
7 drives, yaw 0.3 deg (5 to 95%: -7 to 3.5), all under LOOK_DEG; on the road it is 25.6 deg. 11% of driving counts as looking. It is the
head, not the eyes: the driver model gives no gaze direction. (It also takes his prescription glasses for sunglasses about 60% of the time.)
No face, or nothing from the driver camera, counts as looking.

While it waits it still checks every POLL_S for an alert, a blinker, a touch or a glance, so none of them waits for a slow frame.
Off: /data/canopy/calm_screen_off (read when the UI starts).
"""
import math
import os
import time

LOOK_HZ, AWAY_HZ = 20, 4
BUSY_S = 2.0
HOLD_S = 1.0             # still looking this long after his head turns back
POLL_S = 0.05
LOOK_DEG, PAST_DEG = 12.0, -20.0
FACE_PROB = 0.6
OFF_PATH = "/data/canopy/calm_screen_off"


def looking(face_prob: float, yaw_rad: float) -> bool:
  if not (face_prob > FACE_PROB and math.isfinite(yaw_rad)):
    return True
  return PAST_DEG < math.degrees(yaw_rad) < LOOK_DEG


class ScreenRate:
  def __init__(self, sm=None, touched=lambda: False, off_path: str = OFF_PATH, clock=time.monotonic, sleep=time.sleep, frame_s: float = 1 / 60,
               cue_up=None):
    self.sm, self.touched, self.clock, self.sleep, self.frame_s = sm, touched, clock, sleep, frame_s
    if cue_up is None:
      # Canopy drowsy cue (drowsy.py, Dec 29): while "Eyes closed" is up the screen draws every frame, like an alert
      from openpilot.sunnypilot.canopy.drowsy import DrowsyLive
      cue_up = DrowsyLive().up
    self.cue_up = cue_up
    self.off = os.path.exists(off_path)
    self.busy_until = self.look_until = 0.0
    self.started = False      # set by the UI every frame

  def hz(self) -> int | None:
    """Frames a second now, or None for every one the display takes."""
    now, sm = self.clock(), self.sm
    ss, cs = sm["selfdriveState"], sm["carState"]
    if (not self.started or not sm.alive["selfdriveState"] or ss.alertText1 or ss.alertText2 or cs.leftBlinker or cs.rightBlinker
        or self.touched() or self.cue_up()):
      self.busy_until = now + BUSY_S
    if now < self.busy_until:
      return None
    d = sm["driverStateV2"].leftDriverData
    if not sm.alive["driverStateV2"] or looking(d.faceProb, d.faceOrientation[1] if len(d.faceOrientation) > 1 else math.nan):
      self.look_until = now + HOLD_S
    return LOOK_HZ if now < self.look_until else AWAY_HZ

  def wait(self, frame_start: float) -> None:
    """After a frame: sleep until the next one is due. Never raises; on any doubt it does not wait."""
    try:
      while not self.off:
        self.sm.update(0)
        hz = self.hz()
        if hz is None:
          return
        # half a display frame early: the draw waits for the display, so this lands on a whole number of its frames
        left = frame_start + 1 / hz - self.frame_s / 2 - self.clock()
        if left <= 0:
          return
        self.sleep(min(left, POLL_S))
    except Exception:
      return
