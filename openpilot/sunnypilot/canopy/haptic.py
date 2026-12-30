"""Canopy haptic request: a steering wheel buzz any feature can ask for (Mark, Dec 29 2026: "Instead of the warning sound,
could we vibrate the steering wheel?" Ashley is often asleep in the passenger seat).

The Leaf's own lane departure warning is two flags in PROPILOT_HUD (0x2B1, 50 Hz), RIGHT_LANE_YELLOW_FLASH and
LEFT_LANE_YELLOW_FLASH, which the comma rewrites and sends every other frame already (nissancan.create_lkas_hud_msg maps
hudControl.leftLaneDepart / rightLaneDepart onto them). The stock camera set them on 31 stored drives; whether they make
the wheel buzz is NOT known yet: haptic_test.py is the parked test that answers it with Mark in the seat.

A request is a file in memory, /dev/shm/canopy/haptic.json {"t", "source", "tone"}, fresh for FRESH_S: the writer renews it
while it wants the buzz, and a writer that dies loses the buzz inside 0.5 s. card.py (100 Hz) reads it on its offload
thread, never in the loop, and while a request is fresh shape() hands the controller a CarControl with both flags set.
Nothing else in the message changes and the steering command is untouched (haptic_check.py runs the real controller
and proves sendcan byte-identical except those two bits).

The dash tone (AUDIBLE_TONE, 3 bits of byte 5, values 1 to 7, never seen non-zero from the car or the comma) is for the
parked test only: patch_tone() sets it in the sent PROPILOT_HUD, and only in Park at standstill.

Off: /data/canopy/haptic_off (read on the offload thread). /data/canopy/haptic_ok is not read here: it is the drowsy
cue's own switch (drowsy.py), written once Mark has felt the buzz.
"""
import json
import os
import time

REQUEST_PATH = "/dev/shm/canopy/haptic.json"
OFF_PATH = "/data/canopy/haptic_off"
OK_PATH = "/data/canopy/haptic_ok"

FRESH_S = 0.5            # a renewal takes up to 0.3 s to reach card (writer's step, its offload tick, card's poll): see test_haptic
POLL_S = 0.05            # the offload thread's own tick
FLAG_POLL_S = 2.0
STANDSTILL = 0.5         # m/s
TONE_MIN, TONE_MAX = 1, 7

HUD_ADDR = 0x2B1
FLASH_BYTE, FLASH_BITS = 1, 0x30          # LEFT 0x20, RIGHT 0x10 (opendbc nissan_x_trail_2017: PROPILOT_HUD)
TONE_BYTE, TONE_SHIFT, TONE_BITS = 5, 5, 0xE0


def request(source: str, tone=None, path: str = REQUEST_PATH, now=None) -> None:
  """Ask for the buzz now (renew inside FRESH_S to keep it). tone: 1 to 7 for the parked test only. Never raises."""
  try:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
      json.dump({"t": time.time() if now is None else now, "source": source, "tone": tone}, f, separators=(",", ":"))
    os.replace(tmp, path)
  except OSError:
    pass


def clear(path: str = REQUEST_PATH) -> None:
  """Take the request away at once (a buzz pattern's off edge). Never raises."""
  try:
    os.remove(path)
  except OSError:
    pass


class HapticRequest:
  """card's side. The files are read on the offload thread; the 100 Hz loop reads attributes only."""

  def __init__(self, offload=None, path=REQUEST_PATH, off_path=OFF_PATH, wall=time.time):
    self.path, self.off_path, self._wall = path, off_path, wall
    self.t = -1e18
    self.source = None
    self.tone = None
    self.off = False
    self._key = None
    self._poll_flags()
    self._poll()
    if offload is not None:
      offload.every(POLL_S, self._poll)
      offload.every(FLAG_POLL_S, self._poll_flags)

  # --- the offload thread ---

  def _poll_flags(self):
    self.off = os.path.exists(self.off_path)

  def _poll(self):
    try:
      st = os.stat(self.path)
    except OSError:
      self._key = None
      self.t = -1e18
      return
    key = (st.st_ino, st.st_mtime_ns, st.st_size)
    if key == self._key:
      return
    self._key = key
    try:
      with open(self.path) as f:
        d = json.load(f)
      t, tone = float(d["t"]), d.get("tone")
      self.tone = int(tone) if tone is not None else None
      self.source = d.get("source")
      self.t = t
    except (OSError, ValueError, TypeError, KeyError):
      self.t = -1e18
      self.tone = None

  # --- the loop: memory only ---

  def fresh(self, now=None) -> bool:
    if self.off:
      return False
    now = self._wall() if now is None else now
    return 0.0 <= now - self.t <= FRESH_S

  def shape(self, CC):
    """The CarControl for the controller this frame: CC itself without a fresh request or on any error, else a reader
    with both lane flash flags set and nothing else changed."""
    try:
      if not self.fresh():
        return CC
      b = CC.as_builder()
      b.hudControl.leftLaneDepart = True
      b.hudControl.rightLaneDepart = True
      return b.as_reader()
    except Exception:
      return CC

  def patch_tone(self, can_sends, CS):
    """The parked test's dash tone: AUDIBLE_TONE in every PROPILOT_HUD of this frame, only in Park at standstill with a
    fresh request carrying a tone of 1 to 7. The same list back otherwise or on any error."""
    try:
      tone = self.tone
      if tone is None or not (TONE_MIN <= tone <= TONE_MAX) or not self.fresh():
        return can_sends
      if str(CS.gearShifter) != "park" or float(CS.vEgo) >= STANDSTILL:
        return can_sends
      out = []
      for msg in can_sends:
        if msg[0] == HUD_ADDR and len(msg[1]) > TONE_BYTE:
          dat = bytearray(msg[1])
          dat[TONE_BYTE] = (dat[TONE_BYTE] & ~TONE_BITS) | ((tone << TONE_SHIFT) & TONE_BITS)
          if isinstance(msg, list):
            msg = [msg[0], bytes(dat), msg[2]]
          elif hasattr(msg, "_fields"):
            msg = type(msg)(msg[0], bytes(dat), msg[2])
          else:
            msg = (msg[0], bytes(dat), msg[2])
        out.append(msg)
      return out
    except Exception:
      return can_sends
