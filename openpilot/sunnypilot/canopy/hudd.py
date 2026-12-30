#!/usr/bin/env python3
"""Canopy head unit stream.

Serves what openpilot sees, in near real time, to the car screen (phone car app) and Zia.
Stdlib only, nothing to install. Binds 127.0.0.1 only: the comma's Tailscale runs in
userspace mode and hands tailnet connections to localhost, so the stream is reachable from
the tailnet and nowhere else (not from the LTE side, not from home Wi-Fi).

  GET /hud     Server-Sent Events while a client is connected: discrete changes at once, geometry at most
               5 frames/s and only past 0.1 m or 0.5 mph, and at least 2 frames/s (see hud_due).
  GET /events  Server-Sent Events, only when something happens (engage, lead, stop, intent).
  GET /health  one JSON line.
  GET /lookahead  the local Look Ahead answer from the last second (watch only, nothing in the planner
               reads it): view, age_s, n, err, off.
  /hud frame "v": 2 adds "lead.mph" (lead car speed over the ground) and "nav_lanes": the nav lane strip
               (lanes, current, target, confident) passed through from /dev/shm/canopy/nav_lanes.json while
               that file is under 2 s old, else null. The nav side writes it; hudd never guesses lanes.
  /hud frame "closure": the lane closure ahead on the route as closure_move sees it (id, phase, why, dist_ft,
               closed, move, age_s, veto, prompt, seq), from /dev/shm/canopy/closure_move.json while under 2 s
               old, else null (also null with no closure being worked).
  /hud frame "signal": the comma's own read of the mapped signal it is closing on (canopy/signal_read.py):
               {m, state: red|green|unknown, conf, lat, lon}, or null when none is ahead. A plan read,
               never a colour read. It also goes to Forge on the bus (topic "signal", key "ahead",
               on every state change and at most every 3 s) so a consumer off the car network can
               follow it; the head unit draws it over the top of its own prediction.
  /events also carries {"type": "signal", "state", "m", "conf"} when the read changes signal or state.
  GET /banner, POST /banner {"source","text","style":"info"|"heads_up","timeout_s"},
  DELETE /banner?source=NAME   the status banner on the comma screen (canopy/banner.py).
               Changes also go out on /events as {"type": "banner", "banner": {...} | null},
               so the car app can follow the same state.
   POST /heads/stage  one head json (8 KB at most) from canopy/heads.py: checks feature, base_sha, version, w and b, that the
                version matches its sha rule and that it is not in bad.json, then writes it to /data/canopy/heads/staged/.
                Answers {"ok", "head_id"}. Staging only: it never touches active/, so nothing live changes.
   GET /heads   the decision heads on disk: live, shadow, staged, last_good and bad ids (canopy/heads.py).
  GET /parking live Parking Mode state (also on /events as {"type": "parking", ...}), 2/s
               at most while parking, one final {"active": false, "reason"} at the end). It carries
               "where" ("home"|"lot"|"tap") and "why" (the detector) but never a coordinate inside.
  GET /garage, /lot  the same state, only while it is at the home spot or in a lot (older callers).
  POST /parking {"action":"tap"}  the head unit's Park button: starts Parking Mode (or ends it) on
               the comma, the same request the screen's own chip writes. Answers {"ok"}.
  GET /camera  the road camera as MJPEG (multipart/x-mixed-replace) while a client is connected
               (canopy/parkcam.py). Query args: w (80 to 1920, default 640), q (20 to 95, default
               70), fps (1 to 30, default 5), cam (vision channel, default cameraRoad). /data/canopy/
               hud_off and /data/canopy/parkcam_off stop it; it stops itself 20 s after the last client.
  GET /frame   one road camera frame as image/jpeg, for anything that wants a picture and not a
               stream (a curl, a tool, another service): the same bytes and X-Frame-W / X-Frame-H
               headers as one part of /camera, no multipart framing, no held connection, same query
               args. Answers 503 {"ok": false, "error": "off"|"no frame"} under the same two flags or
               when the camera has not delivered yet (it waits 4 s for one). Same hub as the stream, so
               a frame taken while a stream is open is the frame the stream just sent.
  /events also carries {"type": "parking_view", ...} five times a second while Parking Mode is on:
               the model's path, lane lines and road edges in normalized image coordinates of that
               camera (0..1, y down, a null breaks a line), for the head unit to draw over the
               frames. It is the same plan the comma's own screen shows, nothing extra. "objects"
               is the cars the model sees as [x0, y0, x1, y1] boxes in the same coordinates (a car's
               size at the model's own position for that lead, at most three, sure ones only), so
               a car in his way is outlined before he turns into it.
  /events also carries {"type": "cue", "slot", "sound": "custom"|"stock"|"silent", "played", "mph",
               "text", "lead_m"} each time a Canopy prompt fires, so Zia can speak only when the
               comma stayed silent and keep quiet right after a cue that already played.
  /hud "rear" (Dec 19): the cars the two rear corner radars track (canopy/rear_radar.py), null while the radar is silent,
               else {"tracks": [{"id", "side": "left"|"right"|"behind"|"ahead", "x", "y" (m, y + = left), "ft" (signed, + = ahead),
               "closing_mph" (+ = gap shrinking), "rel_mph", "lat_mph", "zone", "radar", "q"}], "blind_spot": {"left", "right"},
               "age_s"}, nearest first, at most 8. GET /rear answers {"rear": ...} and the bus carries it (topic "rear",
               key "around") at most 2/s. Display and logging only: the live blind spot still comes from leaf_bsm.py
               in card, and nothing that steers or changes lanes reads this. /data/canopy/rear_off stops it.
  /hud "drowsy" (Dec 30): the Canopy drowsy cue while it is up (canopy/drowsy.py): {"state": "on", "stage": early|sustained|sound,
               "text", "seq", "sound", "t"}, null otherwise. Nav buzzes the phone (and so the watch) on a new seq and shows the
               Pip note; the comma's sound plays only in the sound stage.
  /hud "gear" (Dec 22): "P", "R", "N" or "D" from carState.gearShifter (null when unknown); a change goes out at once.
  /hud "lanechange" (Dec 19): a lane change Canopy announces before it moves (canopy/lc_announce.py), from
               /dev/shm/canopy/lane_change.json while under 2 s old, else null: {"id", "phase": pause|blocked|go|cancel|chime,
               "side", "reason", "why", "left_s", "pause_s", "cue": announce|cancel|chime, "text", "seq", "ct"}. Nav says
               `text` once per `seq`. GET /lanechange answers {"lanechange": ...}; POST /lanechange/cancel (Nav's swipe,
               body {"id"} optional) cancels the pause, and Canopy says "Staying in lane".

/hud "lead" also carries "kind" (sedan, hatchback, suv, pickup, van, semi, motorcycle, bus, unknown),
               "kind_conf", "make", "model", "color" (null under the 0.8 bar) and "plate" (null unless read),
               from canopy/leadkind.py: one look-up per new lead track, only while a client is connected.
               The plate is for the live screen only: it is never on /events, never logged, and dropped when
               the lead changes. Draw a generic car when kind is "unknown" or missing.
  /events also carries {"type": "drive", ...} for the car app's drive view, thinned like /hud: path, lanes,
               edges, lead and the nav strip with y positive to the RIGHT, rounded to 0.1 m (see drive_event).
               It never carries the plate. Only for clients that want it (see wants_drive): ?drive=1 or ?drive=0,
               and python or curl clients like Zia don't get it by default.

Frame coordinates are the car frame in meters: x forward, y left-positive (model y is
flipped here so path, lanes, edges and the radar lead all agree).
Speeds in mph (Mark: the assistant always runs in MPH).

The comma's own LTE carries this on the road, so no phone hotspot step is needed.
Turn it off without a rebuild: touch /data/canopy/hud_off (checked every second).
The local Look Ahead thread stops on its own flag too, /data/canopy/lookahead_off, and offroad.
"""
import json
import math
import os
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from openpilot.cereal import messaging, custom
from openpilot.common.gps import get_gps_location_service
from openpilot.common.params import Params

from openpilot.sunnypilot.canopy import banner
from openpilot.sunnypilot.canopy import bus as canopy_bus
from openpilot.sunnypilot.canopy import cars as cars_map
from openpilot.sunnypilot.canopy import drowsy
from openpilot.sunnypilot.canopy import green_wave
from openpilot.sunnypilot.canopy import heads as canopy_heads
from openpilot.sunnypilot.canopy import hotspot_prefer
from openpilot.sunnypilot.canopy import keepalive
from openpilot.sunnypilot.canopy import lc_announce
from openpilot.sunnypilot.canopy import leadkind
from openpilot.sunnypilot.canopy import lookahead_local
from openpilot.sunnypilot.canopy import mark_line
from openpilot.sunnypilot.canopy import parking as canopy_parking
from openpilot.sunnypilot.canopy import parkcam
from openpilot.sunnypilot.canopy import livevideo
from openpilot.sunnypilot.canopy import locallink
from openpilot.sunnypilot.canopy import settings_api
from openpilot.sunnypilot.canopy import signal_read
from openpilot.sunnypilot.canopy import merge_plan
from openpilot.sunnypilot.canopy import sounds as canopy_sounds
from openpilot.sunnypilot.canopy import params_file
from openpilot.sunnypilot.canopy import rear_radar
from openpilot.sunnypilot.canopy import turn_path
from openpilot.sunnypilot.canopy import turn_phase

PORT = int(os.environ.get("CANOPY_HUD_PORT", "8870"))
OFF_FLAG = "/data/canopy/hud_off"
PARKCAM_OFF = "/data/canopy/parkcam_off"
MJPEG_BOUNDARY = "canopyframe"
FRAME_WAIT_S = 4.0   # GET /frame waits this long for the camera's first frame before saying none


CAMERAS = ("cameraRoad", "cameraWideRoad", "cameraDriver")
FRAME_FRESH_S = 1.0   # /frame serves the hub's newest only while it is this young; an older one is from before the grabber slept


def camera(qs: str):
  """The shared grabber for these query args, woken: started (a no-op while it runs) and marked as read.

  Readers pull its hub, and the hub alone never starts the capture loop, so every reader goes through here.
  """
  g = parkcam.grabber(*camera_args(qs))
  g.touched()
  g.start()
  return g


def camera_args(qs: str):
  """(cam, width, quality, fps) from a query string, clamped, defaults when missing or junk.

  `w` long side in px (80 to 1920), `q` JPEG quality (20 to 95), `fps` (1 to 30), `cam` the vision
  channel. No args keeps the parking defaults, so /camera and /frame behave as they always have.
  """
  q = dict(p.split("=", 1) for p in (qs or "").split("&") if "=" in p)

  def num(name, default, lo, hi):
    try:
      v = float(q.get(name, default))
    except (TypeError, ValueError):
      v = default
    return max(lo, min(hi, v))

  cam = q.get("cam") if q.get("cam") in CAMERAS else parkcam.CAM_CHANNEL   # only a camera the comma has, never a raw string into VisionIpc
  return cam, int(num("w", parkcam.CAM_WIDTH, 80, parkcam.MAX_W)), int(num("q", parkcam.CAM_QUALITY, 20, 95)), num("fps", parkcam.CAM_FPS, 1.0, parkcam.MAX_FPS)
HZ = 10
MS_TO_MPH = 2.23694
LA_OFF = "/data/canopy/lookahead_off"
LA_EVERY_S = 1.0
HEADS_MAX_BYTES = 8 * 1024  # one head json, anything bigger is not a head
_ASP = custom.SelfdriveStateSP.AudibleAlert
CUE_SLOTS = {getattr(_ASP, field): slot for slot, (field, _) in canopy_sounds.SLOTS.items()}
_params = Params()
_live = None
_local_tok = None


def _tok():
  global _local_tok
  if _local_tok is None:
    _local_tok = locallink.token()
  return _local_tok


def _gate(h):
  """Dec 2: hudd also listens on the hotspot (canopy/locallink.py): anyone but loopback (Tailscale arrives as
  loopback) needs the local token. /local hands the token out, to loopback only. False when the request is answered."""
  addr = (getattr(h, "client_address", None) or ("127.0.0.1", 0))[0]
  headers = getattr(h, "headers", None) or {}
  if not locallink.is_local(addr) and not locallink.allowed(addr, headers, _tok()):
    h._json(401, {"ok": False, "error": "token"})
    return False
  if getattr(h, "path", "").partition("?")[0] == "/local":
    if not locallink.is_local(addr):
      h._json(403, {"ok": False})
    else:
      h._json(200, {"ok": True, "token": _tok(), "id": locallink.token_id(_tok()), "port": PORT,
                    "beacon": locallink.BEACON_PORT})
    return False
  return True


def _live_video():
  """The one live video pump hudd shares between readers."""
  global _live
  if _live is None:
    _live = livevideo.LiveVideo()
  return _live
_GPS = get_gps_location_service(_params)
_lk = {"obj": None}
_la = {"view": None, "t": 0.0, "err": None, "n": 0}
_sig = {"obj": None, "state": None, "t": 0.0, "key": None}
_wave = {"last": None, "t": 0.0}
SIGNAL_BUS_S = 3.0  # the read goes to the bus on every state change and at most this often
CARS_HZ = 2.0       # the cars layer: often enough that they glide, rare enough to cost nothing on LTE
_cars = {"t": 0.0}
REAR_OFF = "/data/canopy/rear_off"
REAR_LOG = "/data/canopy/rear_radar.jsonl"
REAR_LOG_MAX = 10_000_000  # one rotation to .1: about a week of driving at a line a second
REAR_HZ = 10.0       # tracks rebuilt this often from the 20 Hz radar frames
REAR_BUS_HZ = 2.0
REAR_LOG_S = 1.0
REAR_FRESH_S = 1.0   # older than this and /hud says null: the radar or the thread went quiet
_rear = {"obj": None, "snap": None, "t": 0.0, "n": 0, "err": None, "bus_t": 0.0, "log_t": 0.0}
_rear_writer = merge_plan.RearWriter()   # Dec 29: the tracks for modeld's merge clear check (merge_plan.REAR_PATH), 10 Hz
_lamp = merge_plan.LampTracker()          # Dec 29: the turn signal lamp off 0x60D, for Nav's pulse (/hud "merge")
_LIGHT = {"on": False, "err": None, "reads": 0, "state": None, "lamp": None}
_hotspot = hotspot_prefer.HotspotPrefer(onroad=lambda: onroad_now())   # Dec 19: wlan0 onto the phone hotspot onroad

_params_cache = {"mtime": None, "data": None}


def params_snapshot():
  """The in-use params snapshot, read on each /events request and cached by mtime; {} if missing."""
  try:
    m = os.path.getmtime(params_file.IN_USE_PATH)
  except OSError:
    return {}
  if m == _params_cache["mtime"]:
    return _params_cache["data"]
  _params_cache["mtime"] = m
  try:
    with open(params_file.IN_USE_PATH) as f:
      d = json.load(f)
    _params_cache["data"] = d if isinstance(d, dict) else {}
  except (OSError, ValueError):
    _params_cache["data"] = {}
  return _params_cache["data"]


def lead_kind():
  if _lk["obj"] is None:
    _lk["obj"] = leadkind.LeadKind()
  return _lk["obj"]


def signal_reader():
  if _sig["obj"] is None:
    _sig["obj"] = signal_read.SignalRead()
  return _sig["obj"]


def speed_limit_mph(sm):
  """The posted limit the map reports, in mph, or None."""
  try:
    md = sm["liveMapDataSP"]
    if md.speedLimitValid and md.speedLimit > 0:
      return md.speedLimit * MS_TO_MPH
  except Exception:
    pass
  return None


def publish_wave(sm, view, now):
  """The green wave for this moment (canopy/green_wave.py): written for the controls and put on the bus
  so the head unit can draw the same wave. None when nothing is worth changing."""
  limit = speed_limit_mph(sm)
  wave = None
  if view is not None and limit:
    wave = green_wave.solve(green_wave.signals_from_view(view, limit, now), limit, now)
  _wave["last"] = wave
  if wave is None:
    return None
  green_wave.write(wave)
  canopy_bus.bus().publish("wave", wave, key="ahead")
  return wave


def publish_signal(sig, now):
  """The read on the bus: on a state change, else at most every SIGNAL_BUS_S. The bus drops an unchanged payload."""
  if sig is None:
    if _sig["state"] not in (None, "none"):
      _sig["state"], _sig["t"] = "none", now
      none = {"m": None, "state": "none", "conf": 0.0, "lat": None, "lon": None}
      canopy_bus.bus().publish("signal", none, key="ahead")
      _signal_to_car(none)
    return
  if sig["state"] == _sig["state"] and now - _sig["t"] < SIGNAL_BUS_S:
    return
  changed = sig["state"] != _sig["state"]
  _sig["state"], _sig["t"] = sig["state"], now
  canopy_bus.bus().publish("signal", sig, key="ahead")
  if changed:
    _signal_to_car(sig)


def _signal_to_car(sig):
  """Dec 2: the read straight to the head unit on /events as it changes, the moment the chime plays. Through Forge (bus, then
  the map's 2 s poll, only near a light on a route) it showed seconds late or not at all."""
  if not _clients_ev or os.path.exists(OFF_FLAG):
    return
  item = {"type": "signal", "t": round(time.time(), 2)}
  for k in ("state", "conf", "lat", "lon", "m"):
    v = sig.get(k) if isinstance(sig, dict) else None
    item[k] = round(v, 6) if isinstance(v, float) else v
  publish(_clients_ev, item)


def publish_cars(sm, now):
  """The cars the model can see, on the bus at CARS_HZ, for the head unit's map (zio draws them as boxes).

  Absolute positions from the car's own fix: nothing leaves the car except where traffic is. Display only,
  nothing drives from it, and a car is simply absent when the model loses it."""
  if now - _cars["t"] < 1.0 / CARS_HZ:
    return
  _cars["t"] = now
  try:
    g = sm[_GPS] if sm.recv_frame[_GPS] > 0 and sm[_GPS].hasFix else None
    if g is None:
      return
    leads = [(float(l.x[0]), float(l.y[0]), float(l.v[0]) if len(l.v) else 0.0)
             for l in sm["modelV2"].leadsV3 if float(l.prob) > 0.4]
    placed = cars_map.car_positions(leads, g.latitude, g.longitude, g.bearingDeg)
    # the lead's body type, when the classifier has one: that is what makes a van draw as a van
    try:
      lo = sm["radarState"].leadOne
      info = _lk["obj"].current() if _lk["obj"] is not None else None
      if lo.present and info:
        placed = cars_map.with_body(placed, leads, float(lo.dRel), float(lo.yRel),
                                    info.get("kind"), info.get("kind_conf"))
    except Exception:
      pass
    cars = placed
    canopy_bus.bus().publish("cars", {"cars": cars}, key="ahead")
  except Exception:
    pass  # display only


def rear_frame(now=None):
  """The latest rear tracks with their age, or None once they are older than REAR_FRESH_S."""
  now = time.monotonic() if now is None else now
  snap = _rear["snap"]
  if snap is None or now - _rear["t"] > REAR_FRESH_S:
    return None
  return dict(snap, age_s=_r(now - _rear["t"], 2))


def rear_step(frames, t_ns, now, mph=None, publish_bus=True):
  """One pass: frames (addr, dat, bus) in, _rear["snap"] out at REAR_HZ, the bus at REAR_BUS_HZ and the log at
  one line a second while a car is tracked. Display and logging only."""
  if _rear["obj"] is None:
    _rear["obj"] = rear_radar.RearTracks()
  rt = _rear["obj"]
  rt.update_many(t_ns, frames)
  if now - _rear["t"] < 1.0 / REAR_HZ:
    return None
  snap = rt.snapshot(t_ns)
  if not snap["tracks"] and all(v is None for v in snap["blind_spot"].values()):
    return None  # no radar frames at all (offroad, or a car without the radars)
  _rear["snap"], _rear["t"] = snap, now
  _rear["n"] += 1
  # the merge clear check's record: x, y in m (y + = left), v in m/s (+ = gaining on us), nearest first
  _rear_writer.publish([{"x": t["x"], "y": t["y"], "v": t["rel_mph"] / MS_TO_MPH, "side": t["side"]} for t in snap["tracks"]])
  if publish_bus and now - _rear["bus_t"] >= 1.0 / REAR_BUS_HZ:
    _rear["bus_t"] = now
    try:
      canopy_bus.bus().publish("rear", snap, key="around")
    except Exception:
      pass
  if snap["tracks"] and now - _rear["log_t"] >= REAR_LOG_S:
    _rear["log_t"] = now
    rear_log(dict(snap, t=_r(time.time(), 2), mph=mph))
  return snap


def rear_log(rec, path=None):
  path = path or REAR_LOG
  try:
    if os.path.exists(path) and os.path.getsize(path) > REAR_LOG_MAX:
      os.replace(path, path + ".1")
    with open(path, "a") as f:
      f.write(json.dumps(rec, separators=(",", ":")) + "\n")
  except OSError:
    pass  # a full or read-only /data never stops the display


def rear_loop(sleep=time.sleep):
  """The rear radar frames off the car bus, for the screens. Its own thread and socket so the 100 Hz can stream
  never waits on the display loop. Idle under hud_off or rear_off."""
  keepalive.keep_alive(lambda: _rear_frames(sleep), sleep, _rear)


def _rear_frames(sleep):
  can = messaging.sub_sock("can", timeout=100)
  cs = messaging.sub_sock("carState", conflate=True, timeout=0)
  _rear["err"] = None
  mph = None
  while True:
    if os.path.exists(OFF_FLAG) or os.path.exists(REAR_OFF):
      _rear["snap"] = None
      messaging.drain_sock_raw(can)
      sleep(1.0)
      continue
    msgs = messaging.drain_sock_raw(can, wait_for_one=True)
    c = messaging.recv_one_or_none(cs)
    if c is not None:
      mph = _r(c.carState.vEgo * MS_TO_MPH, 1)
    for raw in msgs:
      ev = messaging.log_from_bytes(raw)
      now = time.monotonic()
      for f in ev.can:
        if f.address == merge_plan.LAMP_ADDR and f.src == 0:
          _lamp.update(f.address, f.dat, now)
      frames = [(f.address, f.dat, f.src) for f in ev.can if f.address in rear_radar.ADDRS]
      rear_step(frames, ev.logMonoTime, now, mph)


def start_light_probe():
  """Read the lamps in the wide road camera and publish the colour (canopy/light_probe.py).

  This is the producer signal_color.py never had: without it the colour read is a module nobody feeds,
  which is why the map can only show a predicted light. Display only, and nothing acts on it: red_light
  keeps its green suppression off until the read earns it. /data/canopy/light_probe_off turns it off.
  A step that throws stays in _LIGHT["err"] (/health light_err) and is retried through keepalive.keep_alive,
  so a missing camera or a renamed service cannot end the colour read for the drive the way it did on Nov 26.
  """
  if _LIGHT["on"] or os.path.exists("/data/canopy/light_probe_off"):
    return
  _LIGHT["on"] = True
  threading.Thread(target=light_probe_loop, daemon=True, name="canopy-light-probe").start()


def light_probe_loop():
  """The colour read's thread body: the frame pass, retried through keep_alive with the error kept for /health."""
  keepalive.keep_alive(_light_probe_frames, state=_LIGHT)


def _light_probe_frames():
  """The lamp read, built fresh on each retry: vision client, probe and its vote state included."""
  # Dec 2: msgq's VisionIpc, as parkcam and leadkind read the camera (messaging.VisionIpcClient does not exist: this
  # thread died on its first line every drive since it was written, so the colour read never ran)
  from msgq.visionipc import VisionIpcClient
  from openpilot.sunnypilot.canopy import light_probe

  vipc = VisionIpcClient("camerad", parkcam.stream_of("cameraWideRoad"), True)
  probe = light_probe.Probe()
  _LIGHT["err"] = None
  while True:
    if not vipc.is_connected() and not vipc.connect(False):
      time.sleep(0.5)
      continue
    buf = vipc.recv(200)
    if buf is None:
      continue
    cur = _last.get("frame") or {}
    sig = cur.get("signal")
    if not probe.due(sig):   # the colour pass runs at LAMP_HZ near a mapped light only: skip the frame before converting it
      probe.idle(time.monotonic())
      continue
    img = light_probe.Nv12.of(buf)   # read where needed: a half-size pass for blobs, the lamp's crop at full size
    if img is None:
      continue
    ev = probe.feed(img, sig, cur.get("mph"))
    if ev is not None:
      _LIGHT["reads"] = probe.reads
      _LIGHT["state"] = ev["state"]
      _LIGHT["lamp"] = ev["m"]


def cue_sound(slot: str) -> str:
  """What the comma plays for this cue: custom, stock or silent (QuietMode silences prompts)."""
  try:
    if _params.get_bool("QuietMode"):
      return "silent"
  except Exception:
    pass
  if canopy_sounds.read_wav(os.path.join(canopy_sounds.SOUND_DIR, f"{slot}.wav")) is not None:
    return "custom"
  return "stock" if canopy_sounds.SLOTS[slot][1] else "silent"
# model plan points to send (index into the 33 point model plan, roughly 0 to 190 m)
IDX = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 23, 26]

_clients_hud: list[queue.Queue] = []
_clients_ev: list[queue.Queue] = []
_lock = threading.Lock()
_last = {"frame": None, "t": 0.0}
_pump = {"err": None, "n": 0}
_lead = {"state": False, "since": None}
_banner = {"mtime": None, "last": None}
_parking = {"mtime": None}
PARKING_LIVE = os.path.join(banner.BANNER_DIR, "parking_live.json")


def _live_state(path):
  try:
    with open(path) as f:
      return json.load(f)
  except (OSError, ValueError):
    return None


def parking_state():
  return _live_state(PARKING_LIVE)


def garage_state():
  """The same parking state, only while it started at the home spot."""
  st = parking_state()
  return st if st is not None and st.get("where") == "home" else None


def lot_state():
  """The same parking state, only while it started in a lot."""
  st = parking_state()
  return st if st is not None and st.get("where") == "lot" else None


def _live_event(path, box, kind):
  """One event each time a live parking state changes (at most 2 a second)."""
  try:
    m = os.path.getmtime(path)
  except OSError:
    return None
  if m == box["mtime"]:
    return None
  box["mtime"] = m
  st = _live_state(path)
  if st is None:
    return None
  return json.dumps(dict(st, type=kind, params=params_snapshot()), separators=(",", ":"))


def parking_event():
  return _live_event(PARKING_LIVE, _parking, "parking")


def banner_event():
  """One banner event when the banner file changed and what shows changed."""
  m = banner.mtime()
  if m == _banner["mtime"]:
    return None
  _banner["mtime"] = m
  cur = banner.current()
  key = None if cur is None else (cur["source"], cur["text"], cur["style"])
  if key == _banner["last"]:
    return None
  _banner["last"] = key
  b = None if cur is None else {k: cur[k] for k in ("source", "text", "style", "until")}
  return json.dumps({"type": "banner", "banner": b, "t": _r(time.time(), 2), "params": params_snapshot()}, separators=(",", ":"))


NAV_LANES = os.path.join(banner.BANNER_DIR, "nav_lanes.json")
NAV_MAX_AGE_S = 2.0
_nav = {"mtime": None, "data": None}


def nav_lanes():
  """The nav lane strip as the nav side wrote it, only while fresh. Checked by mtime, so a 10 Hz
  stream costs a stat() call, not a JSON parse, unless the file changed."""
  try:
    st = os.stat(NAV_LANES)
  except OSError:
    return None
  if time.time() - st.st_mtime > NAV_MAX_AGE_S:
    return None
  key = (st.st_mtime_ns, st.st_size, st.st_ino)
  if key != _nav["mtime"]:
    _nav["mtime"] = key
    try:
      with open(NAV_LANES) as f:
        d = json.load(f)
      lanes = d.get("lanes")
      _nav["data"] = {"lanes": int(lanes) if lanes is not None else None,
                      "current": d.get("current"), "target": d.get("target"),
                      "confident": bool(d.get("confident")),
                      "reason": str(d.get("reason") or "")[:48] or None} if isinstance(d, dict) else None
    except (OSError, ValueError, TypeError):
      _nav["data"] = None
  return _nav["data"]


CLOSURE = os.path.join(banner.BANNER_DIR, "closure_move.json")
_closure = {"mtime": None, "data": None}


def closure():
  """closure_move's state as modeld wrote it (canopy/closure_move.py), only while under NAV_MAX_AGE_S old."""
  try:
    st = os.stat(CLOSURE)
  except OSError:
    return None
  if time.time() - st.st_mtime > NAV_MAX_AGE_S:
    return None
  key = (st.st_mtime_ns, st.st_size, st.st_ino)
  if key != _closure["mtime"]:
    _closure["mtime"] = key
    try:
      with open(CLOSURE) as f:
        d = json.load(f)
      _closure["data"] = {k: d.get(k) for k in ("id", "phase", "why", "dist_ft", "closed", "move", "age_s", "veto",
                                                "prompt", "seq")} if isinstance(d, dict) and d.get("id") else None
    except (OSError, ValueError, TypeError):
      _closure["data"] = None
  return _closure["data"]


def _r(v, n=2):
  return round(float(v), n)


def _pick(xyz, idx):
  x, y = list(xyz.x), list(xyz.y)
  if len(x) < 2:
    return []
  return [[_r(x[i], 1), _r(-y[i])] for i in idx if i < len(x)]  # modelV2 y is right-positive


def _ys(xyz, idx):
  y = list(xyz.y)
  return [_r(-y[i]) for i in idx if i < len(y)]  # flip to left-positive


def _xs(xyz, idx):
  x = list(xyz.x)
  return [_r(x[i], 1) for i in idx if i < len(x)]


_lc = {"mtime": None, "data": None}


def lane_change():
  """lc_announce's state as modeld wrote it (canopy/lc_announce.py), only while under NAV_MAX_AGE_S old."""
  try:
    st = os.stat(lc_announce.LIVE_PATH)
  except OSError:
    return None
  if time.time() - st.st_mtime > NAV_MAX_AGE_S:
    return None
  key = (st.st_mtime_ns, st.st_size, st.st_ino)
  if key != _lc["mtime"]:
    _lc["mtime"] = key
    try:
      with open(lc_announce.LIVE_PATH) as f:
        d = json.load(f)
      _lc["data"] = {k: d.get(k) for k in ("id", "phase", "side", "reason", "why", "left_s", "pause_s", "cue", "text",
                                           "seq", "ct")} if isinstance(d, dict) and d.get("id") is not None else None
    except (OSError, ValueError, TypeError):
      _lc["data"] = None
  return _lc["data"]


def merge():
  """The merge state for Nav (/opt/leaf-sp/merge-v2/CONTRACT.md): modeld's record (canopy/merge_v2.py) with the lamp
  joined, null once the record is older than merge_plan.MERGE_STALE_S (2 s)."""
  try:
    return merge_plan.merge_view(lamp=_lamp)
  except Exception:
    return None


_GEAR = {"park": "P", "reverse": "R", "neutral": "N", "drive": "D", "low": "D", "brake": "D", "eco": "D", "sport": "D",
         "manumatic": "D"}


def gear_letter(g):
  """carState.gearShifter as P, R, N or D (null when unknown), so the phone can switch to the camera in reverse.
  Read only: the gear the car already reports."""
  try:
    return _GEAR.get(str(g))
  except Exception:
    return None


def build_frame(sm) -> dict:
  md = sm["modelV2"]
  cs = sm["carState"]
  ss = sm["selfdriveState"]
  rs = sm["radarState"]
  lead = rs.leadOne
  f = {
    "v": 2,
    "t": _r(time.time(), 2),
    "mph": _r(cs.vEgo * MS_TO_MPH, 1),
    "engaged": bool(ss.enabled),
    "steering": bool(sm["carControl"].latActive),
    "override": bool(cs.steeringPressed),
    "blinker": "left" if cs.leftBlinker else ("right" if cs.rightBlinker else None),
    "path": _pick(md.position, IDX),
    # lane lines and road edges share one x list: lanes far left, left, right, far right
    "lane_x": _xs(md.laneLines[0], IDX) if len(md.laneLines) else [],
    "lanes": [{"p": _r(p), "y": _ys(l, IDX)} for l, p in zip(md.laneLines, md.laneLineProbs)],  # far left first
    "edges": [_ys(e, IDX) for e in md.roadEdges],
    "lead": None,
    "should_stop": bool(md.action.shouldStop),
    "want_accel": _r(md.action.desiredAcceleration),
    "curvature": _r(md.action.desiredCurvature, 5),
    "lane_change": str(md.meta.laneChangeState),
    "lane_change_dir": str(md.meta.laneChangeDirection),
    "brake_soon": _r(max(md.meta.disengagePredictions.brake3MetersPerSecondSquaredProbs or [0])),
    "alert": ss.alertText1 or None,
    "sound": int(ss.alertSound.raw),
    "nav_lanes": nav_lanes(),
    "rear": rear_frame(),
    "closure": closure(),
    "lanechange": lane_change(),
    "merge": merge(),
    "gear": gear_letter(cs.gearShifter),
    # Dec 30: the drowsy cue (canopy/drowsy.py) for Nav's quiet channel: {state, stage: early|sustained|sound, text, seq,
    # sound, t} while it is up, else null; a stage change goes out at once (not in _HUD_SKIP)
    "drowsy": drowsy.hud_state(),
  }
  lk = None
  try:
    g = sm[_GPS] if sm.recv_frame[_GPS] > 0 and sm[_GPS].hasFix else None
  except Exception:
    g = None
  try:
    lk = lead_kind()
    rpy = list(sm["extrinsicsCalibration"].rpyCalib) or [0.0, 0.0, 0.0]
    lk.observe(lead, rpy, (g.latitude, g.longitude) if g is not None else None)
  except Exception as e:
    leadkind.note("hudd_" + type(e).__name__, str(e))
    lk = None  # display only
  if lead.present:
    f["lead"] = {"m": _r(lead.dRel, 1), "y": _r(lead.yRel, 2), "rel_mph": _r(lead.vRel * MS_TO_MPH, 1),
                 "mph": _r(max(lead.vLead, 0.0) * MS_TO_MPH, 1),
                 "from_radar": bool(lead.radar),
                 "kind": "unknown", "kind_conf": None, "make": None, "model": None, "color": None, "plate": None}
    info = lk.current() if lk else None
    if info:
      f["lead"].update({k: info.get(k) for k in ("kind", "kind_conf", "make", "model", "color", "plate")})
      f["lead"]["kind"] = f["lead"]["kind"] or "unknown"
  f["signal"] = None
  try:
    f["signal"] = signal_reader().update(
      g.latitude if g is not None else None, g.longitude if g is not None else None,
      g.bearingDeg if g is not None else None, cs.vEgo,
      list(md.position.x), list(md.velocity.x), lead.dRel if lead.present else None)
  except Exception:
    f["signal"] = None  # display only
  return f


def _rt(pts):
  """[[x, y_left]] to the car app's [[x, y_right]], 0.1 m."""
  return [[round(x, 1), round(-y, 1)] for x, y in pts]


def drive_event(cur, lead_p) -> dict:
  """The car app's calm drive view (car app 0.15.11 contract): y positive to the RIGHT, 0.1 m, ~10 Hz on /events.
  No plate here: /events may be logged by other listeners."""
  xs = cur["lane_x"]
  lead = cur["lead"]
  nav = cur["nav_lanes"]
  strip = None
  if nav and isinstance(nav.get("lanes"), int) and nav["lanes"] > 0:
    n = nav["lanes"]

    def idx(v):
      if isinstance(v, int):
        return v
      return {"rightmost": n - 1, "leftmost": 0}.get(v)
    strip = {"n": n, "cur": idx(nav.get("current")), "target": idx(nav.get("target")), "confident": nav["confident"]}
  return {
    "type": "drive", "t": cur["t"], "engaged": cur["steering"] or cur["engaged"], "mph": cur["mph"],
    "path": _rt(cur["path"]),
    "lanes": [{"pts": _rt(zip(xs, l["y"])), "p": l["p"]} for l in cur["lanes"]],
    "edges": [_rt(zip(xs, e)) for e in cur["edges"]],
    "lead": None if lead is None else {
      "d_m": round(lead["m"], 1), "y_m": round(-lead["y"], 1), "v_rel_mph": lead["rel_mph"], "p": lead_p,
      "cls": "other" if lead["kind"] in (None, "unknown") else lead["kind"],
      "cls_p": lead["kind_conf"] if lead["kind"] not in (None, "unknown") else 0.0,
      "make": lead["make"], "model": lead["model"], "color": lead["color"]},
    "strip": strip,
    "params": params_snapshot(),
  }


def no_plate(lead):
  """The plate goes to the live /hud screen only, never into /events (Zia and others may log those)."""
  return None if lead is None else {k: v for k, v in lead.items() if k != "plate"}


def events_from(prev, cur) -> list[dict]:
  ev = []
  if prev is None:
    return ev
  if prev["engaged"] != cur["engaged"]:
    ev.append({"type": "engaged" if cur["engaged"] else "disengaged"})
  if prev["should_stop"] != cur["should_stop"] and cur["mph"] > 5:
    ev.append({"type": "stop_ahead" if cur["should_stop"] else "stop_clear"})
  has = cur["lead"] is not None
  if has != _lead["state"]:
    if _lead["since"] is None:
      _lead["since"] = cur["t"]
    elif cur["t"] - _lead["since"] >= 1.0:  # 1 s stable, no flicker on the screen
      _lead["state"], _lead["since"] = has, None
      ev.append({"type": "lead_new" if has else "lead_gone", "lead": no_plate(cur["lead"])})
  else:
    _lead["since"] = None
  if prev["lane_change"] != cur["lane_change"]:
    ev.append({"type": "lane_change", "state": cur["lane_change"], "dir": cur["lane_change_dir"]})
  sig = cur.get("signal")
  ident = None if sig is None else (sig.get("state"), sig.get("lat"), sig.get("lon"))
  if ident != _sig["key"] and (ident is not None or _sig["key"] is not None):
    _sig["key"] = ident
    ev.append({"type": "signal", "state": (sig or {}).get("state", "unknown"), "m": (sig or {}).get("m"),
               "conf": (sig or {}).get("conf", 0.0)})
  if prev["alert"] != cur["alert"] and cur["alert"]:
    ev.append({"type": "alert", "text": cur["alert"]})
  if prev["sound"] != cur["sound"] and cur["sound"] in CUE_SLOTS:
    # a Canopy prompt fired: say which, and whether the comma made a sound, so Zia can speak only
    # into silence (garage, QuietMode) and stay quiet right after a cue that already played
    slot = CUE_SLOTS[cur["sound"]]
    snd = cue_sound(slot)
    ev.append({"type": "cue", "slot": slot, "sound": snd, "played": snd != "silent", "mph": cur["mph"],
               "text": cur["alert"], "lead_m": (cur["lead"] or {}).get("m")})
  for e in ev:
    e["t"] = cur["t"]
    e["params"] = params_snapshot()
  return ev


def publish(qs, item):
  with _lock:
    for q in list(qs):
      try:
        q.put_nowait(item)
      except queue.Full:
        pass  # slow client: drop frames rather than lag behind


def wants_drive(path: str, ua: str) -> bool:
  """The 10 Hz "drive" event is for car app 0.15.11 only (0.15.12 reads /hud). Clients ask with
  /events?drive=1 or turn it off with ?drive=0; with neither, scripts (python-httpx, curl: Zia on Forge)
  don't get it, so it doesn't spend the comma's LTE on clients that never draw it."""
  q = path.partition("?")[2]
  if "drive=1" in q:
    return True
  if "drive=0" in q:
    return False
  return not ua.lower().startswith(("python", "curl"))


HUD_MIN_S = 0.2    # /hud at most 5 frames/s for geometry changes (car app LTE, Nov 26)
HUD_KEEP_S = 0.5   # and at least 2/s, under the car app's 1 s stale mark
HUD_MOVE_M = 0.1   # path, lanes, edges or lead must move this much to count as changed
_hud_sent = {"frame": None, "t": 0.0}
_drive_sent = {"frame": None, "t": 0.0}  # the drive event on /events is thinned the same way
_HUD_SKIP = {"t", "path", "lanes", "edges", "lead", "mph", "rear", "merge"}   # merge: its lamp edge stamps change every flash


def _moved(a, b, tol) -> bool:
  if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
    return abs(a - b) > tol
  if isinstance(a, list) and isinstance(b, list):
    return len(a) != len(b) or any(_moved(x, y, tol) for x, y in zip(a, b))
  if isinstance(a, dict) and isinstance(b, dict):
    return a.keys() != b.keys() or any(_moved(a[k], b[k], tol) for k in a)
  return a != b


def hud_due(sent: dict, cur: dict, now: float) -> bool:
  """Whether a /hud frame goes out. Discrete changes (engage, override, blinker, lead kind, nav strip,
  a lead appearing or going) go out at once; geometry and speed changes at most every 0.2 s and only past
  0.1 m or 0.5 mph; and a frame at least every 0.5 s so the screen never reads stale. About half the data
  of a flat 10 Hz on a steady road."""
  prev = sent["frame"]
  if prev is None or now - sent["t"] >= HUD_KEEP_S:
    return True
  if any(prev.get(k) != cur.get(k) for k in cur.keys() | prev.keys() if k not in _HUD_SKIP):
    return True
  pl, cl = prev.get("lead"), cur.get("lead")
  if (pl is None) != (cl is None):
    return True
  if pl and cl and any(pl.get(k) != cl.get(k) for k in ("kind", "make", "model", "color", "plate")):
    return True
  if (prev.get("rear") is None) != (cur.get("rear") is None):
    return True
  pm, cm = prev.get("merge"), cur.get("merge")
  if (pm is None) != (cm is None) or (pm and cm and any(pm.get(k) != cm.get(k) for k in ("ready", "auto", "plan"))):
    return True   # a merge state change goes out at once; the lamp edges ride the 0.5 s frames and the 0.2 s moves
  if now - sent["t"] < HUD_MIN_S:
    return False
  if rear_radar.moved(prev.get("rear"), cur.get("rear")):
    return True
  return (_moved(prev.get("mph"), cur.get("mph"), 0.5) or
          any(_moved(prev.get(k), cur.get(k), HUD_MOVE_M) for k in ("path", "lanes", "edges", "lead")))


def publish_lossy(qs, item, keep_free=16):
  """10 Hz drive events: only to clients that want them, and skipped for a client that is falling behind,
  so cues and alerts always fit."""
  with _lock:
    for q in list(qs):
      if getattr(q, "drive", False) and q.maxsize - q.qsize() > keep_free:
        try:
          q.put_nowait(item)
        except queue.Full:
          pass


def onroad_now() -> bool:
  """openpilot has no IsOnroad param (it raised UnknownKeyName, so local Look Ahead never ran and /settings
  failed); IsOffroad is the one manager keeps. hudd itself only runs onroad, so an unreadable param reads as onroad."""
  try:
    return not _params.get_bool("IsOffroad")
  except Exception:
    return True


_car = {"gear": None, "t": 0.0}   # the gear as the pump last saw it, for the settings gate
CAR_FRESH_S = 2.0


def parked_now(now=None, onroad=None) -> bool:
  """True when a steering setting may change: offroad, or onroad with a fresh gear reading of Park."""
  if not (onroad_now() if onroad is None else onroad):
    return True
  now = time.monotonic() if now is None else now
  return _car["gear"] == "park" and now - _car["t"] <= CAR_FRESH_S


def lookahead_step(sm, la, onroad):
  """One second of the local Look Ahead, watch only: nothing in the planner reads it.
  Returns the view it wrote, or None when it skipped or something went wrong."""
  try:
    sm.update(0)
    if os.path.exists(LA_OFF) or not onroad():
      _la["view"] = None
      return None
    g = sm[_GPS]
    if sm.recv_frame[_GPS] == 0 or not getattr(g, "hasFix", True):
      return None
    mph = sm["carState"].vEgo * MS_TO_MPH
    v = la.view(g.latitude, g.longitude, g.bearingDeg, mph)
    la.write_shm(v)
    la.log(v, g.latitude, g.longitude, g.bearingDeg, mph)
    _la["view"], _la["t"] = v, time.monotonic()
    _la["n"] += 1
    _la["err"] = None
    try:
      publish_wave(sm, v, time.time())
    except Exception as e:  # the wave is an advisory: never take the stream down over it
      _la["err"] = ("wave: %s" % e)[:200]
    return v
  except Exception as e:  # watch only: never take anything down over it
    _la["err"] = str(e)[:200]
    return None


def lookahead_loop(sleep=time.sleep, sm=None, la=None, onroad=None):
  """Answers Look Ahead locally once a second for the whole drive. Its own thread, its own
  SubMaster and reader, and it runs at the process's nice level (main already lowered it)."""
  if sm is None:
    sm = messaging.SubMaster(["carState", "liveMapDataSP", _GPS])
  if la is None:
    la = lookahead_local.LookAhead()
  if onroad is None:
    onroad = onroad_now
  while True:
    try:
      lookahead_step(sm, la, onroad)
    except Exception as e:
      _la["err"] = str(e)[:200]
    sleep(LA_EVERY_S)


_mark_line = mark_line.MarkLineShadow(drive_fn=leadkind.route_name)


def _mark_line_step(sm):
  """Mark's median line next to Canopy's command at junctions he has turned by hand 3+ times. Logged only, it never
  steers (canopy/mark_line.py)."""
  g = sm[_GPS] if sm.recv_frame[_GPS] > 0 and sm[_GPS].hasFix else None
  cs, cc = sm["carState"], sm["carControl"]
  rec, _ = turn_phase.read()
  side = int(rec["side"]) if rec else (1 if cs.leftBlinker else -1 if cs.rightBlinker else 0)
  _mark_line.step(None if g is None else (g.latitude, g.longitude, g.bearingDeg), cs.vEgo, cc.latActive,
                  cc.actuators.steeringAngleDeg, cs.steeringAngleDeg, cs.steeringPressed, side)


def pump(sleep=time.sleep):
  """Builds its own SubMaster and turns frames into the hud, signal and cars events. Display only: an exception, a renamed service included, is kept
  in _pump["err"] (shown by /health as pump_err) and the loop retries with a fresh subscription after a short sleep, so the stream cannot end for
  the drive the way a dead daemon thread did when liveCalibration became extrinsicsCalibration (keepalive.keep_alive)."""
  keepalive.keep_alive(_pump_frames, sleep, _pump)


def _pump_frames():
  sm = messaging.SubMaster(["modelV2", "carState", "selfdriveState", "radarState", "carControl",
                              "extrinsicsCalibration", "deviceState", "narrowRoadCameraState", _GPS])
  _pump["err"] = None
  prev = None
  next_t = 0.0
  next_banner = 0.0
  while True:
    sm.update(100)
    if sm.updated["carState"]:
      try:
        _car["gear"], _car["t"] = str(sm["carState"].gearShifter), time.monotonic()
      except Exception:
        pass
    if time.monotonic() >= next_banner:
      next_banner = time.monotonic() + 0.5
      if _clients_ev and not os.path.exists(OFF_FLAG):
        try:
          for ev in (banner_event(), parking_event()):
            if ev:
              publish(_clients_ev, ev)
        except Exception:
          pass
    if not sm.updated["modelV2"]:
      continue
    now = time.monotonic()
    if now < next_t:
      continue
    next_t = now + 1.0 / HZ
    try:
      _mark_line_step(sm)
    except Exception:
      pass  # a shadow log: never stops the stream
    if os.path.exists(OFF_FLAG):
      prev = None
      continue
    try:
      cur = build_frame(sm)
    except Exception as e:  # never take anything down over a display stream
      cur = None
      publish(_clients_ev, json.dumps({"type": "hud_error", "msg": str(e)[:200], "params": params_snapshot()}))
    if cur is None:
      continue
    _last["frame"], _last["t"] = cur, now
    try:
      _shadow_turn_path(sm)
    except Exception:
      pass
    _pump["n"] += 1
    try:
      publish_signal(cur.get("signal"), now)  # the read goes to Forge whether or not anyone is watching locally
    except Exception:
      pass
    publish_cars(sm, now)
    if _clients_hud and hud_due(_hud_sent, cur, now):
      _hud_sent["frame"], _hud_sent["t"] = cur, now
      publish(_clients_hud, json.dumps(cur, separators=(",", ":")))
    if any(getattr(q, "drive", False) for q in _clients_ev) and hud_due(_drive_sent, cur, now):
      _drive_sent["frame"], _drive_sent["t"] = cur, now
      try:
        lp = _r(sm["radarState"].leadOne.modelProb) if cur["lead"] else None
        publish_lossy(_clients_ev, json.dumps(drive_event(cur, lp), separators=(",", ":")))
      except Exception:
        pass
    for e in events_from(prev, cur):
      publish(_clients_ev, json.dumps(e, separators=(",", ":")))
    try:
      pv = parking_view(sm, now)
      if pv is not None:
        publish_lossy(_clients_ev, json.dumps(pv, separators=(",", ":")))
    except Exception:
      pass  # masks are a display extra: a bad frame must never stop the stream
    try:
      rv = road_view(sm, now)
      if rv is not None:
        publish_lossy(_clients_ev, json.dumps(rv, separators=(",", ":")))
    except Exception:
      pass  # the road view is a display extra too
    prev = cur


PARKVIEW_S = 0.2   # masks with the camera: 5 a second while Parking Mode is on


def _flat(pts):
  """[[x, y] | None] to the car app's [x, y, null, ...]: one flat list, a null breaking the line.

  The app's line reader (canopy/CanopyState.line) takes flat pairs; the projection hands back
  pairs, so this is where the two meet.
  """
  out = []
  for p in pts or ():
    if p is None:
      out.append(None)
    else:
      out.extend([p[0], p[1]])
  return out


def _flat_bay(b):
  """The bay outline in the same flat form, and still no coordinate of the car."""
  return {"id": b["id"], "dist_m": b["dist_m"], "stop": _flat(b["stop"]),
          "sides": [_flat(s) for s in b["sides"]]}


def parking_view(sm, now) -> dict | None:
  """The masks over the camera while Parking Mode is on (canopy/parkcam.py), or None.

  Normalized image coordinates of the road camera, so the head unit draws them over the frames at
  whatever size it shows. The same model plan the comma's own screen draws, nothing extra; no
  coordinate of the car, and nothing from the frames but the lines. With a learned bay at hand, its
  stop line and two sides ride along as "bay": where the space is, which is the point of the view.
  """
  st = parking_state()
  if not st or not st.get("active") or not any(getattr(q, "drive", False) for q in _clients_ev):
    return None
  if now - _view["t"] < PARKVIEW_S:
    return None
  calib = sm["extrinsicsCalibration"]
  if str(calib.calStatus) != "calibrated":
    return None
  _view["t"] = now
  conf = parkcam.camera_conf(sm["deviceState"].deviceType, sm["narrowRoadCameraState"].sensor)
  view = parkcam.projector(calib.rpyCalib)
  path_z = float(calib.height[0]) if len(calib.height) else 1.2
  m = parkcam.mask_lines(sm["modelV2"], conf, view, path_z=path_z)
  if m is None:
    return None
  m["path"] = _flat(m["path"])
  m["lanes"] = [_flat(ln) for ln in m["lanes"]]
  m["edges"] = [_flat(e) for e in m["edges"]]
  try:
    g = sm[_GPS] if sm.recv_frame[_GPS] > 0 and sm[_GPS].hasFix else None
  except Exception:
    g = None
  if g is not None:
    try:
      b = parkcam.bay_overlay(g.latitude, g.longitude, _bay_bearing(sm, g, now),
                              parkcam.bays(), conf, view, lift=path_z)
      if b is not None:
        m["bay"] = _flat_bay(b)
    except Exception:
      pass  # an outline is an extra: never a reason to drop the frame
  try:
    m["objects"] = parkcam.lead_boxes(sm["modelV2"].leadsV3, conf, view, lift=path_z)
  except Exception:
    m["objects"] = []   # the boxes are an extra too, and an empty list is what the head unit draws nothing for
  m["type"] = "parking_view"
  m["t"] = round(time.time(), 2)
  return m


_view = {"t": 0.0}
_rv = {"t": 0.0}
ROADVIEW_S = 0.1   # road-view masks: 10 a second (the frame pump's rate) while a drive client is connected; the head unit eases between them


def road_view(sm, now) -> dict | None:
  """The model's path, lanes, edges and the cars it sees, in the road camera's image, or None.

  Normalized image coordinates (0..1, y down, a null breaks a line), the same plan the comma's own
  screen draws, projected with the camera's intrinsics and the live calibration. It is published at
  the camera rate while a drive client is connected; the head unit draws it over GET /camera. Display
  only, and it carries no coordinate of the car.
  """
  if not any(getattr(q, "drive", False) for q in _clients_ev):
    return None
  if now - _rv["t"] < ROADVIEW_S:
    return None
  calib = sm["extrinsicsCalibration"]
  if str(calib.calStatus) != "calibrated":
    return None
  _rv["t"] = now
  conf = parkcam.camera_conf(sm["deviceState"].deviceType, sm["narrowRoadCameraState"].sensor)
  view = parkcam.projector(calib.rpyCalib)
  path_z = float(calib.height[0]) if len(calib.height) else 1.2
  m = parkcam.mask_lines(sm["modelV2"], conf, view, path_z=path_z)
  if m is None:
    return None
  m["path"] = _flat(m["path"])
  m["lanes"] = [_flat(ln) for ln in m["lanes"]]
  m["edges"] = [_flat(e) for e in m["edges"]]
  m["path"] = [round(v, 3) if v is not None else None for v in m["path"]]   # 3 dp is under a pixel on a 1280 wide frame, and it is less to send
  m["lanes"] = [[round(v, 3) if v is not None else None for v in ln] for ln in m["lanes"]]
  m["edges"] = [[round(v, 3) if v is not None else None for v in e] for e in m["edges"]]
  try:
    m["objects"] = parkcam.lead_boxes(sm["modelV2"].leadsV3, conf, view, lift=path_z)
  except Exception:
    m["objects"] = []
  try:
    m["engaged"] = bool(sm["selfdriveState"].enabled)
  except Exception:
    m["engaged"] = False
  try:
    m["mph"] = round(float(sm["carState"].vEgo) * 2.23694, 1)
  except Exception:
    m["mph"] = None
  try:   # Dec 2: the wheel as it is, and whether openpilot is the one turning it
    m["steer_deg"] = round(float(sm["carState"].steeringAngleDeg), 1)
    m["lat"] = bool(sm["carControl"].latActive)
  except Exception:
    m["steer_deg"], m["lat"] = None, False
  m["type"] = "road_view"
  m["t"] = round(time.time(), 2)
  return m
_bay_brg = {"deg": None, "t": 0.0}
BAY_BEARING_MPH = 1.5   # under this the GPS bearing is noise: it is the heading of a creeping car
BAY_BEARING_HOLD_S = 60.0


def _bay_bearing(sm, gps, now):
  """The heading for the bay outline: his, but only the part the GPS can actually tell.

  At a crawl the fix's bearing wanders by tens of degrees, and the outline is drawn from it, so the
  stall would swing across the picture or drop out on alignment. Hold the last bearing taken above
  BAY_BEARING_MPH (the same gate the home spot uses) and forget it after BAY_BEARING_HOLD_S, so a
  parking in another lot cannot inherit it.
  """
  try:
    mph = float(sm["carState"].vEgo) * 2.23694
  except Exception:
    mph = None          # no speed to judge by: take the bearing rather than invent a gate
  brg = getattr(gps, "bearingDeg", None)
  if brg is not None and (mph is None or mph >= BAY_BEARING_MPH) and float(brg) == float(brg):
    _bay_brg["deg"], _bay_brg["t"] = float(brg), now
  if _bay_brg["deg"] is None or now - _bay_brg["t"] > BAY_BEARING_HOLD_S:
    return None
  return _bay_brg["deg"]


class H(BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"

  def log_message(self, *a):
    pass

  def _sse(self, qs, drive=False):
    q: queue.Queue = queue.Queue(maxsize=5 if qs is _clients_hud else 20)
    q.drive = drive  # type: ignore[attr-defined]
    with _lock:
      qs.append(q)
    try:
      self.send_response(200)
      self.send_header("Content-Type", "text/event-stream")
      self.send_header("Cache-Control", "no-cache")
      self.send_header("Connection", "keep-alive")
      self.end_headers()
      while True:
        try:
          data = q.get(timeout=5)
          self.wfile.write(f"data: {data}\n\n".encode())
        except queue.Empty:
          self.wfile.write(b": keepalive\n\n")
        self.wfile.flush()
    except (BrokenPipeError, ConnectionResetError, OSError):
      pass
    finally:
      with _lock:
        if q in qs:
          qs.remove(q)

  def _json(self, code, obj):
    body = json.dumps(obj).encode()
    self.send_response(code)
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)

  def _mjpeg(self):
    """The road camera as multipart JPEG (canopy/parkcam.py), at the grabber's own rate.

    Query args choose the feed: w, q, fps, cam (see camera_args). The grabber starts on the first
    reader and stops itself 20 s after the last one, so nothing is encoded while nobody watches.
    /data/canopy/hud_off or parkcam_off ends a stream already open. This handler only pulls the hub,
    so a slow reader is handed the newest frame and never holds up the camera.
    """
    g = camera(self.path.partition("?")[2])
    hub = g.hub
    self.close_connection = True
    self.send_response(200)
    self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={MJPEG_BOUNDARY}")
    self.send_header("Cache-Control", "no-store")
    self.end_headers()
    last = 0
    try:
      while not os.path.exists(OFF_FLAG) and not os.path.exists(PARKCAM_OFF):
        fr = hub.next(last, 0.2)   # waits on this thread only; also keeps the camera awake
        if fr is None:
          g.start()   # the loop ends itself when the camera source fails or idles; a reader still here brings it back
          continue
        last = fr.seq
        self.wfile.write((f"--{MJPEG_BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(fr.jpeg)}\r\n"
                          f"X-Frame-W: {fr.w}\r\nX-Frame-H: {fr.h}\r\n\r\n").encode())
        self.wfile.write(fr.jpeg)
        self.wfile.write(b"\r\n")
    except (BrokenPipeError, ConnectionResetError, OSError):
      pass  # the reader left

  def _video(self):
    """Dec 2: the road camera as live H.264 (canopy/livevideo.py): openpilot's own livestream encoder, framed as
    CVF1 records. A reader that falls behind skips to the next keyframe, so the view never lags. The same off flags
    as /camera end it."""
    import socket
    self.close_connection = True
    self.send_response(200)
    self.send_header("Content-Type", "application/x-canopy-h264")
    self.send_header("Cache-Control", "no-store")
    self.end_headers()
    try:
      self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
      self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 256 * 1024)
      self.connection.settimeout(3.0)   # Dec 2: a reader that vanished without a reset (the hotspot dropped) must not hold a write for minutes
    except OSError:
      pass

    def write(b):
      self.wfile.write(b)
      self.wfile.flush()
    try:
      livevideo.stream(_live_video(), write, lambda: os.path.exists(OFF_FLAG) or os.path.exists(PARKCAM_OFF))
    except (BrokenPipeError, ConnectionResetError, OSError):
      pass  # the reader left

  def _webrtc(self, path):
    """Dec 19: Nav's road view over WebRTC on the hotspot (canopy/webrtc_proxy.py). POST /webrtc forwards the phone's
    offer to webrtcd bound to the address the phone reached us on; POST /webrtc/keep every 5 s keeps the encoder on.
    The same off flags as /video."""
    from openpilot.sunnypilot.canopy import webrtc_proxy
    addr = (getattr(self, "client_address", None) or ("127.0.0.1", 0))[0]
    off = os.path.exists(OFF_FLAG) or os.path.exists(PARKCAM_OFF)
    try:
      n = int(self.headers.get("Content-Length") or 0)
      if n > webrtc_proxy.MAX_BODY:
        return self._json(413, {"ok": False, "error": "too big"})
      raw = self.rfile.read(n) if n else b""
    except (ValueError, OSError) as e:
      return self._json(400, {"ok": False, "error": str(e)[:120]})
    try:
      if path == "/webrtc/keep":
        code, reply = webrtc_proxy.handle_keep(addr, _live_video(), off)
      else:
        code, reply = webrtc_proxy.handle_offer(addr, self.connection.getsockname(), raw, _params, _live_video(), off)
    except Exception as e:
      code, reply = 500, {"ok": False, "error": type(e).__name__}
    return self._json(code, reply)

  def _frame(self):
    """One frame, for a caller that wants a picture and not a stream (GET /frame).

    Query args choose the size and rate (see camera_args). The frame is the newest the shared hub
    holds, so it is the one a stream just sent. The same off flags as the stream end it, and a camera
    that has not delivered yet is a 503 rather than a wait that never ends.
    """
    if os.path.exists(OFF_FLAG) or os.path.exists(PARKCAM_OFF):
      return self._json(503, {"ok": False, "error": "off"})
    hub = camera(self.path.partition("?")[2]).hub
    fr = hub.latest()
    t = getattr(fr, "t", None)
    if fr is None or (t is not None and time.monotonic() - t > FRAME_FRESH_S):
      fr = hub.next(fr.seq if fr is not None else 0, FRAME_WAIT_S)
    if fr is None:
      return self._json(503, {"ok": False, "error": "no frame"})
    self.send_response(200)
    self.send_header("Content-Type", "image/jpeg")
    self.send_header("Cache-Control", "no-store")
    self.send_header("Content-Length", str(len(fr.jpeg)))
    self.send_header("X-Frame-W", str(fr.w))
    self.send_header("X-Frame-H", str(fr.h))
    self.end_headers()
    self.wfile.write(fr.jpeg)

  def do_POST(self):
    if not _gate(self):
      return
    path = self.path.split("?")[0]
    if path in ("/webrtc", "/webrtc/keep"):
      return self._webrtc(path)
    if path == "/settings":
      # the head unit's Comma switches (canopy/settings_api.py): steering settings only while parked
      try:
        n = int(self.headers.get("Content-Length") or 0)
        if n > 1024:
          return self._json(413, {"ok": False, "error": "too big"})
        d = json.loads(self.rfile.read(n) or b"{}")
      except (ValueError, OSError) as e:
        return self._json(400, {"ok": False, "error": str(e)[:120]})
      try:
        code, reply = settings_api.apply(d, parked_now())
      except Exception as e:
        code, reply = 500, {"ok": False, "error": type(e).__name__}
      return self._json(code, reply)
    if path == "/lanechange/cancel":
      # Nav's swipe on the lane change card: cancels the announced change while it pauses
      cid = None
      try:
        n = int(self.headers.get("Content-Length") or 0)
        if n:
          d = json.loads(self.rfile.read(min(n, 512)) or b"{}")
          cid = int(d["id"]) if isinstance(d, dict) and d.get("id") is not None else None
      except (ValueError, OSError, TypeError, KeyError):
        cid = None
      return self._json(200, {"ok": lc_announce.request_cancel(cid=cid)})
    if path == "/parking":
      # the head unit's Park button: the same one-shot request the comma's own chip writes
      try:
        n = int(self.headers.get("Content-Length") or 0)
        if n:
          self.rfile.read(min(n, 512))
      except (ValueError, OSError):
        pass
      return self._json(200, {"ok": canopy_parking.request_tap()})
    if path == "/heads/stage":
      try:
        n = int(self.headers.get("Content-Length") or 0)
        if n > HEADS_MAX_BYTES:
          return self._json(413, {"ok": False, "error": "too big"})
        d = json.loads(self.rfile.read(n) or b"{}")
      except (ValueError, OSError) as e:
        return self._json(400, {"ok": False, "error": str(e)[:120]})
      try:
        hid = canopy_heads.stage_head(d)
      except (ValueError, OSError) as e:
        return self._json(400, {"ok": False, "error": str(e)[:120]})
      return self._json(200, {"ok": True, "head_id": hid})
    if path != "/banner":
      return self._json(404, {"ok": False})
    try:
      n = int(self.headers.get("Content-Length") or 0)
      if n > 2048:
        return self._json(413, {"ok": False, "error": "too big"})
      d = json.loads(self.rfile.read(n) or b"{}")
      err = banner.post(d.get("source"), d.get("text"), d.get("style", "info"), d.get("timeout_s", 10))
    except (ValueError, OSError, AttributeError) as e:
      err = str(e)[:120]
    if err:
      return self._json(400, {"ok": False, "error": err})
    return self._json(200, {"ok": True, "banner": banner.current()})

  def do_DELETE(self):
    if not _gate(self):
      return
    path, _, q = self.path.partition("?")
    if path != "/banner":
      return self._json(404, {"ok": False})
    src = dict(p.split("=", 1) for p in q.split("&") if "=" in p).get("source", "")
    return self._json(200, {"ok": True, "cleared": banner.clear(src)})

  def do_GET(self):
    if not _gate(self):
      return
    path = self.path.split("?")[0]
    if path == "/banner":
      return self._json(200, {"banner": banner.current()})
    if path == "/settings":
      try:
        snap = settings_api.snapshot()
      except Exception as e:
        return self._json(500, {"ok": False, "error": type(e).__name__})
      snap["parked"] = parked_now()
      return self._json(200, snap)
    if path == "/parking":
      return self._json(200, {"parking": parking_state()})
    if path == "/lanechange":
      return self._json(200, {"lanechange": lane_change()})
    if path == "/merge":
      return self._json(200, {"merge": merge()})
    if path == "/garage":
      return self._json(200, {"garage": garage_state()})
    if path == "/lot":
      return self._json(200, {"lot": lot_state()})
    if path == "/video":
      return self._video()
    if path == "/camera":
      return self._mjpeg()
    if path == "/frame":
      return self._frame()
    if path == "/lookahead":
      return self._json(200, {"lookahead": _la["view"],
                              "age_s": round(time.monotonic() - _la["t"], 1) if _la["view"] else None,
                              "n": _la["n"], "err": _la["err"], "off": os.path.exists(LA_OFF)})
    if path == "/rear":
      return self._json(200, {"rear": rear_frame(), "n": _rear["n"], "err": _rear["err"],
                              "off": os.path.exists(REAR_OFF)})
    if path == "/heads":
      hs = canopy_heads.HeadSet()
      return self._json(200, {"ok": True, "base": hs.base_id,
                              "live": hs.live_ids(), "shadow": hs.shadow_ids(),
                              "staged": hs.staged_ids(), "last_good": hs.last_good_ids(),
                              "bad": hs.bad, "errors": hs.errors})
    if path == "/hud":
      return self._sse(_clients_hud)
    if path == "/events":
      return self._sse(_clients_ev, drive=wants_drive(self.path, self.headers.get("User-Agent") or ""))
    if path == "/health":
      body = json.dumps({"ok": True, "hud_clients": len(_clients_hud), "event_clients": len(_clients_ev),
                         "frame_age_s": _r(time.monotonic() - _last["t"], 1) if _last["frame"] else None,
                         "pump_n": _pump["n"], "pump_err": _pump["err"],
                         "lookahead_n": _la["n"], "rear_n": _rear["n"], "rear_err": _rear["err"],
                         "light_on": _LIGHT["on"], "light_reads": _LIGHT["reads"], "light_err": _LIGHT["err"],
                         "hotspot": _hotspot.state,
                         "off": os.path.exists(OFF_FLAG)}).encode()
      self.send_response(200)
      self.send_header("Content-Type", "application/json")
      self.send_header("Content-Length", str(len(body)))
      self.end_headers()
      self.wfile.write(body)
      return
    self.send_response(404)
    self.send_header("Content-Length", "0")
    self.end_headers()


def main():
  try:
    os.nice(10)  # display only: always behind openpilot's own processes
  except OSError:
    pass
  threading.Thread(target=pump, daemon=True).start()
  threading.Thread(target=lookahead_loop, daemon=True).start()
  threading.Thread(target=rear_loop, daemon=True, name="canopy-rear").start()
  start_light_probe()  # the colour read: wide camera in, signal_color event out
  locallink.start_beacon(PORT, _tok())   # Dec 2: the head unit finds hudd on the hotspot
  threading.Thread(target=hotspot_prefer.loop, args=(_hotspot,), daemon=True, name="canopy-hotspot").start()
  from openpilot.sunnypilot.canopy import udpvideo   # Dec 4: the same live video over UDP (low latency; GET /video stays the fallback)
  threading.Thread(target=udpvideo.serve, args=(_live_video(), _tok(), lambda: False),
                   kwargs={"paused": lambda: os.path.exists(OFF_FLAG) or os.path.exists(PARKCAM_OFF)},
                   daemon=True, name="canopy-udpvideo").start()
  srv = ThreadingHTTPServer(("0.0.0.0", PORT), H)   # every interface; _allowed() keeps non-loopback callers to the token
  srv.daemon_threads = True
  import signal

  def _term(*_):
    raise SystemExit(0)
  signal.signal(signal.SIGTERM, _term)   # Dec 7: the manager's SIGINT already unwinds; SIGTERM must too
  try:
    srv.serve_forever()
  finally:
    _live_video().shutdown()   # Dec 7: never leave IsLiveStreaming set behind a hudd that is gone


if __name__ == "__main__":
  main()
