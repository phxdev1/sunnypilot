"""Dec 19: onroad, the comma moves to Mark's phone hotspot when it can see it. Networking only, never steering.

Every time the car is turned off and on in the garage, NetworkManager brings wlan0 back up on the home Wi-Fi
("openpilot connection Daly WiFi Lompoc", priority 10) even though the phone hotspot is saved at priority 20: NM
never roams off an active connection to a higher-priority one. Nav's road view needs the comma on the hotspot, so it
read "Hotspot off" for the whole drive.

hudd (onroad only) runs this every POLL_S seconds:
  - offroad, the off flag, or the comma's own tethering on wlan0: nothing (uploads keep using home Wi-Fi when parked)
  - wlan0 already on the hotspot: nothing. A working hotspot link is never dropped for anything.
  - the hotspot SSID in the scan at MIN_SIGNAL or better: `nmcli connection up` on its saved connection,
    at most once per RETRY_S whatever the outcome.
Each attempt is logged to cloudlog and to LOG_FILE (one JSON line, kept short).
The SSID is HOTSPOT_SSID unless /data/canopy/hotspot_ssid names another. /data/canopy/hotspot_prefer_off turns it off.
"""
import json
import os
import subprocess
import time

HOTSPOT_SSID = "Mark's Phone"
SSID_FILE = "/data/canopy/hotspot_ssid"
OFF_FLAG = "/data/canopy/hotspot_prefer_off"
LOG_FILE = "/data/canopy/hotspot_prefer.log"
LOG_KEEP = 200
IFACE = "wlan0"
MIN_SIGNAL = 40      # nmcli's 0-100; the phone in the cup holder reads 90+, a neighbour's AP across the street 30-60
RETRY_S = 60.0
POLL_S = 10.0
NMCLI_TIMEOUT_S = 30.0


def split_terse(line):
  """One line of `nmcli -t` output: fields split on ':', with '\\:' and '\\\\' unescaped."""
  out, cur, esc = [], [], False
  for ch in line:
    if esc:
      cur.append(ch)
      esc = False
    elif ch == "\\":
      esc = True
    elif ch == ":":
      out.append("".join(cur))
      cur = []
    else:
      cur.append(ch)
  out.append("".join(cur))
  return out


class Nmcli:
  """The few nmcli calls this needs. run is subprocess.run, swapped out in tests."""

  def __init__(self, run=subprocess.run):
    self._run = run

  def _out(self, args, timeout=10.0):
    r = self._run(["nmcli", *args], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
      raise RuntimeError(f"nmcli {args[0]} {args[1] if len(args) > 1 else ''}: {(r.stderr or r.stdout).strip()[:160]}")
    return r.stdout

  def wifi_connections(self):
    """Saved Wi-Fi connections: [{name, uuid, device}], device '' when not active."""
    rows = []
    for line in self._out(["-t", "-f", "NAME,UUID,TYPE,DEVICE", "connection", "show"]).splitlines():
      f = split_terse(line)
      if len(f) >= 4 and f[2] == "802-11-wireless":
        rows.append({"name": f[0], "uuid": f[1], "device": f[3]})
    return rows

  def ssid_mode(self, uuid):
    """(ssid, mode) of a saved connection; mode is 'infrastructure' or 'ap' (the comma's own tethering)."""
    lines = self._out(["-g", "802-11-wireless.ssid,802-11-wireless.mode", "connection", "show", "uuid", uuid]).splitlines()
    lines += ["", ""]
    return split_terse(lines[0])[0], lines[1]

  def scan(self):
    """{ssid: best signal} from NM's scan list (NM rescans itself if the list is stale)."""
    seen = {}
    for line in self._out(["-t", "-f", "SSID,SIGNAL", "device", "wifi", "list", "ifname", IFACE, "--rescan", "auto"],
                          timeout=NMCLI_TIMEOUT_S).splitlines():
      f = split_terse(line)
      if len(f) >= 2 and f[0]:
        try:
          seen[f[0]] = max(seen.get(f[0], 0), int(f[1]))
        except ValueError:
          pass
    return seen

  def activate(self, uuid):
    self._out(["connection", "up", "uuid", uuid, "ifname", IFACE], timeout=NMCLI_TIMEOUT_S)


def hotspot_ssid(path=SSID_FILE):
  try:
    with open(path) as f:
      s = f.read().strip()
      if s:
        return s
  except OSError:
    pass
  return HOTSPOT_SSID


def decide(onroad, off, tethering, on_hotspot, have_conn, signal, since_try):
  """(act, why). signal is None when the SSID is not in the scan; since_try is None before the first attempt."""
  if not onroad:
    return False, "offroad"
  if off:
    return False, "off"
  if tethering:
    return False, "tethering"
  if on_hotspot:
    return False, "on_hotspot"
  if not have_conn:
    return False, "not_saved"
  if signal is None:
    return False, "not_seen"
  if signal < MIN_SIGNAL:
    return False, "weak"
  if since_try is not None and since_try < RETRY_S:
    return False, "debounce"
  return True, "switch"


class HotspotPrefer:
  def __init__(self, nm=None, onroad=lambda: True, clock=time.monotonic, ssid=hotspot_ssid,
               off=lambda: os.path.exists(OFF_FLAG), log_file=LOG_FILE, log=None):
    self._nm = nm or Nmcli()
    self._onroad, self._clock, self._ssid, self._off = onroad, clock, ssid, off
    self._log_file, self._log = log_file, log
    self._modes = {}         # uuid -> (ssid, mode); saved connections do not change mid-drive
    self._last_try = None
    self.state = {"why": None, "switches": 0, "last": None, "err": None}

  def _mode(self, uuid):
    if uuid not in self._modes:
      self._modes[uuid] = self._nm.ssid_mode(uuid)
    return self._modes[uuid]

  def step(self):
    """One look. Returns the logged event when it tried to switch, else None."""
    onroad, off = self._onroad(), self._off()
    if not onroad or off:
      self.state["why"] = decide(onroad, off, False, False, False, None, None)[1]
      return None
    ssid = self._ssid()
    conns = self._nm.wifi_connections()
    tethering = on_hotspot = False
    hotspot, current = None, None
    for c in conns:
      c_ssid, mode = self._mode(c["uuid"])
      if c["device"] == IFACE:
        current = c["name"]
        tethering = mode == "ap"
        on_hotspot = c_ssid == ssid and mode != "ap"
      if c_ssid == ssid and mode != "ap" and hotspot is None:
        hotspot = c
    signal = None
    if not (tethering or on_hotspot) and hotspot is not None:
      signal = self._nm.scan().get(ssid)
    now = self._clock()
    since = None if self._last_try is None else now - self._last_try
    act, why = decide(onroad, off, tethering, on_hotspot, hotspot is not None, signal, since)
    self.state["why"] = why
    if not act:
      return None
    self._last_try = now
    ev = {"t": round(time.time(), 1), "from": current, "to": hotspot["name"], "signal": signal, "ok": True}
    try:
      self._nm.activate(hotspot["uuid"])
    except Exception as e:
      ev["ok"], ev["err"] = False, str(e)[:200]
    self.state["last"] = ev
    if ev["ok"]:
      self.state["switches"] += 1
    self._write(ev)
    return ev

  def _write(self, ev):
    if self._log is not None:
      self._log(ev)
    else:
      try:
        from openpilot.common.swaglog import cloudlog
        cloudlog.event("canopy_hotspot_prefer", **ev)
      except Exception:
        pass
    if not self._log_file:
      return
    try:
      lines = []
      if os.path.exists(self._log_file):
        with open(self._log_file) as f:
          lines = f.read().splitlines()[-(LOG_KEEP - 1):]
      lines.append(json.dumps(ev, separators=(",", ":")))
      tmp = self._log_file + ".tmp"
      with open(tmp, "w") as f:
        f.write("\n".join(lines) + "\n")
      os.replace(tmp, self._log_file)
    except OSError:
      pass


def loop(hp, sleep=time.sleep):
  """hudd's thread body (through keepalive): a step every POLL_S."""
  while True:
    try:
      hp.step()
      hp.state["err"] = None
    except Exception as e:  # nmcli missing, NM restarting: keep looking
      hp.state["err"] = str(e)[:200]
    sleep(POLL_S)
