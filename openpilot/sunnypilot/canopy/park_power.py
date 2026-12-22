"""Canopy park power (Dec 22, after the 12 V ran flat).

What happened: from Dec 20 to 22 the comma booted every 61 minutes, day and night. Each boot it stayed up the hour
that hardwared's MIN_ON_TIME_S holds a fresh boot on, asked for a shutdown (the 12 V was already under 11.8 V), powered
off and was back within a minute (the comma four's panda kicks the SOM again; nothing in openpilot asks for a reboot).
Sentry's home sleep never fired: it waits 2 h from boot. Forge pulled a diag every hour: about 0.25 A, 24 h a day.

So a parked comma counts its boots. A boot with no drive since the last one means the shutdown before it did not hold.
After BOUNCE_MAX of those the comma stops asking for shutdowns (they only buy another boot) and parks in the lowest
state it has: NO_SLEEP_FLAG keeps hardwared from shutting down (power_monitoring.py), LOW_FLAG keeps the offroad
extras off (process_config.py: UI and screen, model warmup, updates, uploads, backups, map data, stats), Sentry does
not watch, and at home the LTE radio is off (the home Wi-Fi still carries the 12 V reports). The first drive clears it.

Every REPORT_S (marked driving on the road), and once before a shutdown, the 12 V goes to Forge (/canopy/sentry/battery), which alerts
Mark's phone when it runs low or when the comma goes quiet while it was falling. Files, not params: params_keys.h is
compiled.
"""
import os
import subprocess

DIR = "/data/canopy/power"
BOOTS = DIR + "/park_boots"     # boots since the last drive
LOW_FLAG = DIR + "/low_park"
NO_SLEEP_FLAG = DIR + "/no_sleep"
BOUNCE_MAX = 2                  # park boots after which a shutdown is no longer asked for
BOUNCE_SLEEP_S = 600            # after a park boot the car has been parked a while already: sleep again after this
REPORT_S = 300


def _read_int(path):
  try:
    with open(path) as f:
      return int(f.read().strip() or 0)
  except (OSError, ValueError):
    return 0


def _write(path, text):
  try:
    os.makedirs(DIR, exist_ok=True)
    with open(path, "w") as f:
      f.write(text)
  except OSError:
    pass


def _flag(path, on):
  try:
    if on:
      os.makedirs(DIR, exist_ok=True)
      open(path, "a").close()
    elif os.path.exists(path):
      os.remove(path)
  except OSError:
    pass


def count_boot(offroad):
  """Called once at startup. Returns the park boots so far, this one included (0 when the car is on)."""
  n = _read_int(BOOTS) + 1 if offroad else 0
  _write(BOOTS, str(n))
  return n


def low_wanted(park_boots):
  return park_boots >= BOUNCE_MAX


def _wwan(on):
  try:
    subprocess.run(["nmcli", "radio", "wwan", "on" if on else "off"], timeout=10, capture_output=True)
  except (OSError, subprocess.SubprocessError):
    pass


class Park:
  """Applies the low state and lifts it on the first drive. The caller ticks it with what it knows."""

  def __init__(self, park_boots):
    self.boots = park_boots
    self.low = None
    self.radio_off = False

  def tick(self, offroad, at_home):
    if not offroad:
      if self.boots:
        self.boots = 0
        _write(BOOTS, "0")
      low = False
    else:
      low = low_wanted(self.boots)
    if low != self.low:
      self.low = low
      _flag(LOW_FLAG, low)
      _flag(NO_SLEEP_FLAG, low)
    radio_off = low and bool(at_home)
    if radio_off != self.radio_off:
      self.radio_off = radio_off
      _wwan(not radio_off)
    return low


def report(post, v, amps, at_home, boots, low, sleeping=False, driving=False):
  """One 12 V reading to Forge. Never raises: a missing report is what Forge's silence timer is for."""
  try:
    post("/battery", {"v": None if v is None else round(v, 2), "a": None if amps is None else round(amps, 3),
                      "home": at_home, "boots": boots, "low": low, "sleeping": sleeping, "driving": driving}, timeout=15)
    return True
  except Exception:
    return False
