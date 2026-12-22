"""Canopy home sleep schedule (Dec 22, Mark: off when no drive is likely, ready when one is).

At home the comma goes off after IDLE_S parked, or after LIKELY_IDLE_S when a drive is likely within LOOKAHEAD_S
(learned from this car's own drive starts on the same kind of day), or after LOW_IDLE_S when the 12 V rests under
LOW_V. The ignition always starts it, schedule or not (true_off.py keeps the panda's ignition bootkick).

No preboot yet: the comma has no timer that can switch it on (rtc0 has no wake alarm and a stop-mode panda wakes only
on CAN or harness edges); a timed preboot needs panda firmware, prepared for Mark, not shipped.

The wall clock is Jul 28 after a boot until the network sets it: with no time sync, nothing is learned or predicted
and the plain IDLE_S applies. Local time is Arizona (MST, no daylight saving).
"""
import datetime
import json
import os

DRIVES = "/data/canopy/power/drives.jsonl"
SYNCED = "/run/systemd/timesync/synchronized"
IDLE_S = 30 * 60
LIKELY_IDLE_S = 60 * 60
LOW_IDLE_S = 10 * 60
LOW_V = 11.9
LOOKAHEAD_S = 60 * 60
DAYS = 21
MIN_DAYS = 2                # a pattern needs at least this many matching days
SHARE = 0.4                 # and this share of the same-kind days seen
MST = datetime.timezone(datetime.timedelta(hours=-7))
KEEP = 400


def clock_ok(synced=SYNCED):
  return os.path.exists(synced)


def log_drive(t_wall, path=DRIVES, ok=None):
  """One drive start. Only with a set clock; the file keeps the last KEEP."""
  if not (clock_ok() if ok is None else ok):
    return False
  try:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = starts(path)[-(KEEP - 1):] + [round(t_wall)]
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
      f.write("".join(json.dumps({"t": t}) + "\n" for t in rows))
    os.replace(tmp, path)
    return True
  except OSError:
    return False


def starts(path=DRIVES):
  out = []
  try:
    with open(path) as f:
      for line in f:
        try:
          out.append(float(json.loads(line)["t"]))
        except (ValueError, KeyError, TypeError):
          pass
  except OSError:
    pass
  return out


def _weekend(d):
  return d.weekday() >= 5


def likely_soon(now_wall, drive_starts, lookahead_s=LOOKAHEAD_S):
  """A drive started in [now, now + lookahead] (time of day) on enough recent days of the same kind."""
  now = datetime.datetime.fromtimestamp(now_wall, MST)
  kind = _weekend(now)
  sod = now.hour * 3600 + now.minute * 60 + now.second
  recent = [t for t in drive_starts if now_wall - DAYS * 86400 <= t < now_wall - 3600]
  if not recent:
    return False
  hit = set()
  for t in recent:
    d = datetime.datetime.fromtimestamp(t, MST)
    s = d.hour * 3600 + d.minute * 60 + d.second
    if _weekend(d) == kind and sod <= s <= sod + lookahead_s:
      hit.add(d.date())
  # every same-kind day since the log began counts, driven or not: a break with no morning drives lowers the share
  first = datetime.datetime.fromtimestamp(min(recent), MST).date()
  days = [first + datetime.timedelta(n) for n in range((now.date() - first).days)]
  seen = sum(1 for d in days if (d.weekday() >= 5) == kind)
  return len(hit) >= MIN_DAYS and len(hit) >= SHARE * max(1, seen)


def home_idle_s(now_wall, v_rest=None, drive_starts=None, ok=None):
  if v_rest is not None and v_rest < LOW_V:
    return LOW_IDLE_S
  if not (clock_ok() if ok is None else ok):
    return IDLE_S
  ds = starts() if drive_starts is None else drive_starts
  return LIKELY_IDLE_S if likely_soon(now_wall, ds) else IDLE_S
