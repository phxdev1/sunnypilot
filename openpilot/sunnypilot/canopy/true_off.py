"""Canopy true off (Dec 22, job truesleep): OFF means off.

Why the comma four came back after every parked shutdown (all December, 249 times, 30 to 100 s after poweroff):
the panda firmware (board/main.c) puts itself in power save 2 s after the SOM's heartbeat stops and, on the comma four
with the SOM down, into stop mode (board/sys/power_saving.h). Stop mode wakes on any CAN RX edge or SBU edge, and the
wake always ends in NVIC_SystemReset(). A fresh panda starts in BOOT_BOOTKICK (board/drivers/bootkick.h), which raises
the SOM's DC input: a cold boot, PMIC power-on reason "CBL (external power supply)". So every edge on the Leaf's
buses or harness lines after a shutdown was a new boot, and hardwared held each one up for MIN_ON_TIME_S (an hour).

Measured on the comma, parked, Dec 22: two plain `poweroff`s came back in about 30 s. A third, after hold_off() (silent
safety, heartbeat check off, power save off: the panda never enters stop mode, so it never resets), stayed off.

hold_off() runs from manager.py after every process has stopped (pandad included) and just before HARDWARE.shutdown().
The panda then stays awake in silent mode (it listens only, never acks or sends) and its bootkick fires only on an
ignition rising edge or a harness change, which is how the comma starts with the car. The next boot's pandad resets
the panda, so nothing carries over. Cost: the panda in run mode instead of stop mode (tens of mA, estimate, not
measured: the comma cannot read its own current while off).

STOCK_FLAG (a file) skips it, for a rollback without a deploy. Never raises: a failed hold-off is a stock shutdown.
"""
import json
import os
import time

DIR = "/data/canopy/power"
STOCK_FLAG = DIR + "/stock_off"
NOTE = DIR + "/last_shutdown.json"
SAFETY_SILENT = 0


def _note(rec):
  try:
    os.makedirs(DIR, exist_ok=True)
    with open(NOTE, "w") as f:
      json.dump(rec, f)
  except OSError:
    pass


def _internal_panda():
  from panda import Panda
  for serial in Panda.list():
    p = Panda(serial)
    if p.is_internal():
      return p
    p.close()
  return None


def hold_off(reason="", open_panda=_internal_panda, now=time.time):
  """Keep the panda out of stop mode so the comma stays off until the ignition. True if the panda took it."""
  rec = {"t": round(now(), 1), "reason": str(reason)[:120], "held": False}
  if os.path.exists(STOCK_FLAG):
    rec["skipped"] = "stock_off"
    _note(rec)
    return False
  p = None
  try:
    p = open_panda()
    if p is None:
      rec["error"] = "no panda"
    else:
      p.set_safety_mode(SAFETY_SILENT)
      p.set_heartbeat_disabled()
      p.set_power_save(0)
      try:
        p.set_fan_power(0)   # the heartbeat path that would stop the fan is now off
      except Exception:
        pass
      h = p.health()
      rec.update(held=(not h["power_save_enabled"]) and h["safety_mode"] == SAFETY_SILENT,
                 ign=bool(h["ignition_line"]), harness=h["car_harness_status"])
  except Exception as e:
    rec["error"] = f"{type(e).__name__}: {e}"
  finally:
    if p is not None:
      try:
        p.close()
      except Exception:
        pass
  _note(rec)
  return rec["held"]
