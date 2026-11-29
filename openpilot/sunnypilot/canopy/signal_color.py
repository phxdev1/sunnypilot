"""Canopy signal colour: the lamp read as an event, for whoever needs it.

Two channels, on purpose, because they answer different questions:

  on the car   /dev/shm/canopy/signal_color.json, written by whoever holds a lamp crop
               (light_colour.classify + a Vote) and read by red_light.py and signal_read.py
               while it is under MAX_AGE_S old. Same pattern as /dev/shm/canopy/nav_lanes.json,
               so it costs a stat() unless the event changed.
  off the car  topic "signal_color" on the canopy bus, key "ahead", edge-triggered by
               canopy_bus itself. This is telemetry: the bus posts to Forge over LTE and
               there is no local subscription, so it is never what the car reads.

The payload is deliberately the same shape as the plan read so the two can be compared
frame for frame in a log:

  {state: red|yellow|green|off|unknown, conf: 0..1, m: metres to the signal, lat, lon, src}

A read that is old, unconfident, or about a different light is not evidence about this one.
for_signal() applies all three tests in one place, so a consumer cannot forget one of them.
"""
import json
import os
import time

SHM_DIR = os.environ.get("CANOPY_BANNER_DIR", "/dev/shm/canopy")
PATH = os.path.join(SHM_DIR, "signal_color.json")
MAX_AGE_S = 1.5      # a lamp read is per frame; stale is worse than absent
MIN_CONF = 0.60      # below this the answer is unknown and the plan read keeps the cabin
MATCH_M = 25.0       # a signal node sits mid-intersection, so equal exact distance is wrong
COLOURS = ("red", "yellow", "green", "off", "unknown")

_cache = {"key": None, "data": None}


def _clean(state, conf, m, lat, lon):
  st = str(state or "unknown").lower()
  if st not in COLOURS:
    st = "unknown"
  try:
    c = max(0.0, min(1.0, float(conf)))
  except (TypeError, ValueError):
    c = 0.0
  try:
    dist = None if m is None else max(0.0, float(m))
  except (TypeError, ValueError):
    dist = None
  return {"v": 1, "state": st, "conf": round(c, 3),
          "m": None if dist is None else round(dist, 1),
          "lat": None if lat is None else round(float(lat), 5),
          "lon": None if lon is None else round(float(lon), 5),
          "src": "colour", "t": round(time.time(), 2)}


def write(state, conf, m=None, lat=None, lon=None, path=None, publish=True):
  """Write the event atomically, then put the same thing on the bus.

  Never raises: this runs on the car and a display read must not take anything down.
  """
  ev = _clean(state, conf, m, lat, lon)
  p = path or PATH
  try:
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
      json.dump(ev, f, separators=(",", ":"))
    os.replace(tmp, p)
  except OSError:
    pass
  if publish:
    try:
      from openpilot.sunnypilot.canopy import bus as canopy_bus
      canopy_bus.bus().publish("signal_color", ev, key="ahead")
    except Exception:
      pass  # the bus is telemetry; nothing on the car depends on it
  return ev


def read(path=None, max_age=MAX_AGE_S, now=None):
  """The event while it is fresh, else None. Cached by mtime, so a poll is a stat()."""
  p = path or PATH
  try:
    st = os.stat(p)
  except OSError:
    return None
  now = time.time() if now is None else now
  if now - st.st_mtime > max_age:
    return None
  key = (st.st_mtime_ns, st.st_size, st.st_ino, p)
  if key != _cache["key"]:
    _cache["key"] = key
    try:
      with open(p) as f:
        d = json.load(f)
      _cache["data"] = d if isinstance(d, dict) and d.get("state") in COLOURS else None
    except (OSError, ValueError):
      _cache["data"] = None
  return _cache["data"]


def for_signal(along, min_conf=MIN_CONF, path=None, max_age=MAX_AGE_S):
  """The colour read for a signal this many metres ahead, if it is evidence about it."""
  ev = read(path, max_age)
  if not ev:
    return None
  if ev["state"] not in ("red", "green"):
    return None
  if float(ev.get("conf") or 0.0) < min_conf:
    return None
  if ev.get("m") is None or abs(float(ev["m"]) - float(along)) > MATCH_M:
    return None
  return ev


def publish_from_crops(crops, m, lat=None, lon=None, min_conf=None, path=None, vote=None):
  """Classify lamp crops, vote them, and publish one event. The detector's side of this.

  crops: frames of the lamp being closed on, oldest first. Anything the model declines
  votes as unknown, so two confident frames are required before a colour is claimed.
  """
  from openpilot.sunnypilot.canopy import light_colour
  vote = vote or light_colour.Vote()
  best = ("unknown", 0.0)
  for crop in crops:
    state, conf = light_colour.classify(crop)
    vote.add(state)
    if conf > best[1]:
      best = (state, conf)
  state, conf = vote.state, best[1] if vote.state == best[0] else 0.0
  if min_conf is not None and conf < min_conf:
    state = "unknown"
  return write(state, conf, m, lat, lon, path=path)
