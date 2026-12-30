"""Run the real Nissan controller (CI.apply) with and without a fresh haptic request and compare what goes out.

Proves the promise in haptic.py: with the request, sendcan is byte-identical to the stock frames except the two lane
flash bits of PROPILOT_HUD (0x2B1 byte 1, 0x20 and 0x10); the LKAS steering command is the same bytes. Also proves the
parked test's tone patch leaves everything but AUDIBLE_TONE's three bits alone and does nothing out of Park. Imports are
inside run() so importing this module costs nothing; the canopy tests run it in an interpreter that has opendbc.
"""
import os
import tempfile
import types

FRAMES = 6


def _nissan_ci():
  from openpilot.sunnypilot.canopy.card_apply_check import _nissan_ci
  return _nissan_ci()


def _car_control(log, angle):
  from openpilot.sunnypilot.canopy.card_apply_check import _car_control
  return _car_control(log, angle)


def _frames(CI, CC, CC_SP, shape):
  out = []
  for i in range(FRAMES):
    _, sends = CI.apply(shape(CC), CC_SP, i * 10_000_000)
    out.append([(int(m[0]), bytes(m[1]), int(m[2])) for m in sends])
  return out


def run():
  """(ok, why)."""
  try:
    from opendbc.car import structs
    from openpilot.cereal import log
    from openpilot.sunnypilot.canopy import haptic
  except Exception as e:
    return False, "haptic check imports: %s: %s" % (type(e).__name__, e)
  try:
    CC = _car_control(log, 12.0)
    CC_SP = structs.CarControlSP()
    with tempfile.TemporaryDirectory() as d:
      path = os.path.join(d, "haptic.json")
      h = haptic.HapticRequest(path=path, off_path=os.path.join(d, "off"), wall=lambda: 100.0)
      stock = _frames(_nissan_ci(), CC, CC_SP, lambda c: c)
      haptic.request("check", path=path, now=100.0)
      h._poll()
      if not h.fresh():
        return False, "the request did not read as fresh"
      shaped = _frames(_nissan_ci(), CC, CC_SP, h.shape)
      hud = lkas = 0
      for a, b in zip(stock, shaped):
        if len(a) != len(b):
          return False, "a different number of messages: %d vs %d" % (len(a), len(b))
        for (addr, dat, bus), (addr2, dat2, bus2) in zip(a, b):
          if (addr, bus) != (addr2, bus2) or len(dat) != len(dat2):
            return False, "message order or length changed at 0x%X" % addr
          if addr == haptic.HUD_ADDR:
            diff = bytes(x ^ y for x, y in zip(dat, dat2))
            want = bytes([haptic.FLASH_BITS if i == haptic.FLASH_BYTE else 0 for i in range(len(dat))])
            if diff != want:
              return False, "PROPILOT_HUD differs beyond the two flash bits: %s vs %s" % (dat.hex(), dat2.hex())
            hud += 1
          else:
            if dat != dat2:
              return False, "0x%X changed with the request: %s vs %s" % (addr, dat.hex(), dat2.hex())
            if addr == 0x169:
              lkas += 1
      if hud == 0 or lkas == 0:
        return False, "no PROPILOT_HUD (%d) or LKAS (%d) frame seen" % (hud, lkas)
      # the parked test's tone: only AUDIBLE_TONE's bits, only in Park at standstill
      haptic.request("check", tone=5, path=path, now=100.0)
      h._poll()
      park = types.SimpleNamespace(gearShifter="park", vEgo=0.0)
      drive = types.SimpleNamespace(gearShifter="drive", vEgo=0.0)
      sends = _nissan_ci().apply(CC, CC_SP, 0)[1]
      if h.patch_tone(sends, drive) is not sends:
        return False, "the tone was patched out of Park"
      toned = h.patch_tone(sends, park)
      n = 0
      for m, m2 in zip(sends, toned):
        a, b = bytes(m[1]), bytes(m2[1])
        if int(m[0]) == haptic.HUD_ADDR:
          if (b[haptic.TONE_BYTE] >> haptic.TONE_SHIFT) & 7 != 5 or bytes(x ^ y for x, y in zip(a, b)) != bytes(
              [haptic.TONE_BITS & (a[haptic.TONE_BYTE] ^ b[haptic.TONE_BYTE]) if i == haptic.TONE_BYTE else 0 for i in range(len(a))]):
            return False, "AUDIBLE_TONE patch touched other bits: %s vs %s" % (a.hex(), b.hex())
          n += 1
        elif a != b:
          return False, "the tone patch changed 0x%X" % int(m[0])
      if n == 0:
        return False, "no PROPILOT_HUD in the tone frame"
    return True, ("real Nissan controller, %d frames: %d PROPILOT_HUD frames differ in the two flash bits only, %d LKAS frames "
                  "byte-identical, every other message byte-identical; tone 5 patched into AUDIBLE_TONE only, nothing out of Park" % (FRAMES, hud, lkas))
  except Exception as e:
    return False, "haptic check: %s: %s" % (type(e).__name__, e)


if __name__ == "__main__":
  ok, why = run()
  print(why)
  raise SystemExit(0 if ok else 1)
