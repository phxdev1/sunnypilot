"""The parked haptic test, for one sitting with Mark in the seat (claude-chat runs it from Forge over ssh):

  python -m openpilot.sunnypilot.canopy.haptic_test flash       both lane flash flags for 2 s: does the wheel buzz?
  python -m openpilot.sunnypilot.canopy.haptic_test tone N      AUDIBLE_TONE = N (1 to 7) for 2 s: which dash tone is quietest, loudest?

Works only in Park at standstill (refuses otherwise, nothing is sent), renews the request every 0.1 s for HOLD_S, then
clears it and prints what sendcan carried: PROPILOT_HUD frames seen and how many had both flash bits (or the tone).
card.py does the sending (haptic.HapticRequest); the tone is also gated on Park at standstill there.
"""
import sys
import time

from openpilot.sunnypilot.canopy import haptic

HOLD_S = 2.0
RENEW_S = 0.1
SOURCE = "haptic_test"


def summary(frames, mode, tone):
  """Counts over (addr, dat) frames: PROPILOT_HUD frames and those carrying the flash bits or the tone."""
  hud = [dat for addr, dat in frames if addr == haptic.HUD_ADDR and len(dat) > haptic.TONE_BYTE]
  out = {"hud_frames": len(hud), "frames": len(frames)}
  if mode == "flash":
    out["flash_frames"] = sum(1 for d in hud if d[haptic.FLASH_BYTE] & haptic.FLASH_BITS == haptic.FLASH_BITS)
  else:
    out["tone_frames"] = sum(1 for d in hud if (d[haptic.TONE_BYTE] >> haptic.TONE_SHIFT) & 7 == tone)
  return out


class ParkedTest:
  """car_state() -> (gear as str, vEgo) or None; frames() -> the (addr, dat) sendcan frames since the last call."""

  def __init__(self, car_state, frames, wall=time.time, sleep=time.sleep, path=haptic.REQUEST_PATH, on_request=None, out=None):
    self.car_state, self.frames, self.wall, self.sleep, self.path = car_state, frames, wall, sleep, path
    self.on_request = on_request
    self.out = out or (lambda s: None)

  def check(self):
    cs = self.car_state()
    if cs is None:
      return "no carState: is the car on and openpilot running?"
    gear, v = cs
    if str(gear) != "park":
      return "refused: the car must be in Park (gear reads %s)" % gear
    if float(v) >= haptic.STANDSTILL:
      return "refused: the car must be at a standstill (%.1f m/s)" % float(v)
    return None

  def run(self, mode, tone=None):
    """(ok, text)."""
    if mode not in ("flash", "tone"):
      return False, "usage: haptic_test flash | tone N"
    if mode == "tone" and (tone is None or not (haptic.TONE_MIN <= int(tone) <= haptic.TONE_MAX)):
      return False, "tone must be 1 to 7"
    why = self.check()
    if why:
      return False, why
    tone = int(tone) if mode == "tone" else None
    self.frames()   # drop what came before
    t0 = self.wall()
    seen = []
    n = 0
    try:
      while self.wall() - t0 < HOLD_S:
        why = self.check()
        if why:
          return False, why + " (stopped after %.1f s)" % (self.wall() - t0)
        d = {"t": self.wall(), "source": SOURCE, "tone": tone}
        haptic.request(SOURCE, tone=tone, path=self.path, now=d["t"])
        if self.on_request:
          self.on_request(d)
        n += 1
        self.sleep(RENEW_S)
        seen.extend(self.frames())
    finally:
      haptic.clear(path=self.path)
    seen.extend(self.frames())
    s = summary(seen, mode, tone)
    if mode == "flash":
      text = ("sent: both lane flash bits (LEFT_LANE_YELLOW_FLASH, RIGHT_LANE_YELLOW_FLASH) for %.1f s, %d requests; sendcan carried "
              "%d PROPILOT_HUD frames, %d with both lane flash bits" % (HOLD_S, n, s["hud_frames"], s["flash_frames"]))
      ok = s["flash_frames"] > 0 or s["hud_frames"] == 0
    else:
      text = ("sent: AUDIBLE_TONE %d for %.1f s, %d requests; sendcan carried %d PROPILOT_HUD frames, %d with the tone"
              % (tone, HOLD_S, n, s["hud_frames"], s["tone_frames"]))
      ok = s["tone_frames"] > 0 or s["hud_frames"] == 0
    if s["hud_frames"] == 0:
      text += " (no sendcan seen from here: is card running? the car on?)"
    return ok, text


def _live():
  """The car's state and sendcan from the running comma."""
  import openpilot.cereal.messaging as messaging
  sm = messaging.SubMaster(["carState"])
  sock = messaging.sub_sock("sendcan", conflate=False, timeout=10)

  def car_state():
    sm.update(200)
    if not sm.alive["carState"]:
      return None
    cs = sm["carState"]
    return str(cs.gearShifter), float(cs.vEgo)

  def frames():
    out = []
    for msg in messaging.drain_sock(sock):
      for c in msg.sendcan:
        out.append((c.address, bytes(c.dat)))
    return out

  return car_state, frames


def main(argv):
  if len(argv) < 1 or argv[0] not in ("flash", "tone"):
    print(__doc__)
    return 2
  tone = int(argv[1]) if len(argv) > 1 else None
  car_state, frames = _live()
  ok, text = ParkedTest(car_state, frames).run(argv[0], tone)
  print(text)
  return 0 if ok else 1


if __name__ == "__main__":
  raise SystemExit(main(sys.argv[1:]))
