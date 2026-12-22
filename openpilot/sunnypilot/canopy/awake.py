"""Canopy keep-awake lease (Dec 22, Mark: "We need a way to pause if we're still working").

One file, LEASE, checked before any parked sleep. Each holder is {who, why, until}; a lease always expires (DEFAULT_S,
at most MAX_S, renewable by holding again), so a crashed job or a forgotten session never keeps the comma up for days.
Several holders may overlap; the latest expiry counts. Times are CLOCK_BOOTTIME seconds with the boot id, because the
wall clock starts at Jul 28 after a boot until the network sets it; a lease from an earlier boot is void.

Real work only: a lease, or an interactive ssh session (a pty) with input in the last PTY_IDLE_S. Routine traffic
(the drive pull, the gate sync, diag polls) runs ssh without a pty and never holds the comma, unlike the old
"anyone connected over ssh" check, which those 5-minute connections kept true.

Battery wins: under HOLD_MIN_V (resting) no lease holds, except one marked writing (an install already writing).

CLI on the comma (Forge's comma-awake runs it over ssh):
  python3 -m openpilot.sunnypilot.canopy.awake hold WHO "reason" [minutes] [--writing]
  python3 -m openpilot.sunnypilot.canopy.awake release WHO
  python3 -m openpilot.sunnypilot.canopy.awake status
"""
import json
import os
import sys
import time

LEASE = "/data/canopy/awake.json"
DEFAULT_S = 30 * 60
MAX_S = 4 * 3600
HOLD_MIN_V = 11.9
PTY_IDLE_S = 10 * 60
V_FILE = "/data/canopy/power/v_rest"   # sentry.py writes the smoothed 12 V here


def _boottime():
  return time.clock_gettime(time.CLOCK_BOOTTIME)


def _boot_id():
  try:
    with open("/proc/sys/kernel/random/boot_id") as f:
      return f.read().strip()
  except OSError:
    return ""


def _load(path):
  try:
    with open(path) as f:
      d = json.load(f)
    return d if isinstance(d, dict) else {}
  except (OSError, ValueError):
    return {}


def _save(path, d):
  os.makedirs(os.path.dirname(path), exist_ok=True)
  tmp = path + ".tmp"
  with open(tmp, "w") as f:
    json.dump(d, f)
  os.replace(tmp, path)


def _live(d, boot, now):
  if d.get("boot") != boot:
    return {}
  return {w: h for w, h in (d.get("holders") or {}).items() if isinstance(h, dict) and h.get("until", 0) > now}


def hold(who, why, minutes=None, writing=False, path=LEASE, now=None, boot=None):
  """Take or renew a lease. Returns its length in seconds (clamped to MAX_S)."""
  now = _boottime() if now is None else now
  boot = _boot_id() if boot is None else boot
  s = DEFAULT_S if minutes is None else max(60, min(MAX_S, int(float(minutes) * 60)))
  holders = _live(_load(path), boot, now)
  holders[str(who)[:40]] = {"why": str(why)[:120], "until": now + s, "writing": bool(writing)}
  _save(path, {"boot": boot, "holders": holders})
  return s


def release(who, path=LEASE, now=None, boot=None):
  now = _boottime() if now is None else now
  boot = _boot_id() if boot is None else boot
  holders = _live(_load(path), boot, now)
  gone = holders.pop(str(who)[:40], None) is not None
  _save(path, {"boot": boot, "holders": holders})
  return gone


def pty_active(now_wall=None, pts_dir="/dev/pts", idle_s=PTY_IDLE_S):
  """An interactive session typed into within idle_s (a pty's atime moves on input). Pull scripts use no pty."""
  now_wall = time.time() if now_wall is None else now_wall
  try:
    names = os.listdir(pts_dir)
  except OSError:
    return False
  for n in names:
    if not n.isdigit():
      continue
    try:
      if now_wall - os.stat(os.path.join(pts_dir, n)).st_atime < idle_s:
        return True
    except OSError:
      pass
  return False


def status(v_rest=None, path=LEASE, now=None, boot=None, pty=None):
  """{held, left_s, holders, note}. held is what a sleep decision should obey."""
  now = _boottime() if now is None else now
  boot = _boot_id() if boot is None else boot
  holders = _live(_load(path), boot, now)
  left = max((h["until"] - now for h in holders.values()), default=0.0)
  pty = pty_active() if pty is None else pty
  low = v_rest is not None and v_rest < HOLD_MIN_V
  writing = any(h.get("writing") for h in holders.values())
  if low and not writing:
    held = False
    note = "not held: battery %.1f V" % v_rest if (holders or pty) else ""
  else:
    held = bool(holders) or pty
    note = ""
  return {"held": held, "left_s": round(left), "holders": {w: {"why": h["why"], "left_s": round(h["until"] - now)}
                                                           for w, h in holders.items()}, "pty": pty, "note": note}


def _v_rest():
  try:
    with open(V_FILE) as f:
      return float(f.read().strip())
  except (OSError, ValueError):
    return None


def main(argv):
  if len(argv) >= 3 and argv[0] == "hold":
    writing = "--writing" in argv
    args = [a for a in argv if a != "--writing"]
    s = hold(args[1], args[2], args[3] if len(args) > 3 else None, writing=writing)
    st = status(_v_rest())
    print(json.dumps({"held_for_s": s, **st}))
    return 0 if st["held"] else 3
  if len(argv) == 2 and argv[0] == "release":
    print(json.dumps({"released": release(argv[1]), **status(_v_rest())}))
    return 0
  if argv[:1] == ["status"]:
    print(json.dumps(status(_v_rest())))
    return 0
  print(__doc__.split("CLI on the comma")[1], file=sys.stderr)
  return 2


if __name__ == "__main__":
  sys.exit(main(sys.argv[1:]))
