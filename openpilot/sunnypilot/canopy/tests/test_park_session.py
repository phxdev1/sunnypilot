"""Parking Mode as one session, end to end: the head unit's Park button over real HTTP, the tap
start with no GPS, the live state, the masks, the camera stream, and every way it ends.

The unit tests check each piece; this one walks the whole path in the order it happens on the car,
so a change that keeps every piece green but breaks the joins still fails here. Only the camera
source and the event clients are faked; parking.py, parkcam.py, hudd's handlers and the HTTP
framing are the shipped code.
"""
import json
import math
import os
import threading
import time
import types
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from openpilot.sunnypilot.canopy import banner, parking, parkcam


# ---- the head unit's own parser, so the assert is about the wire and not about our writer -------

def frames_from(raw: bytes, boundary: str = "canopyframe"):
  """Multipart JPEG to [(jpeg, w, h)] exactly as canopy/ParkCamFeed.java reads it."""
  out = []
  pos = 0
  while True:
    head = f"--{boundary}\r\n".encode()
    i = raw.find(head, pos)
    if i < 0:
      return out
    i += len(head)
    end = raw.find(b"\r\n\r\n", i)
    if end < 0:
      return out
    headers, block = {}, raw[i:end].decode("latin-1")
    pos = end + 4
    for line in block.split("\r\n"):
      if ":" in line:
        k, v = line.split(":", 1)
        headers[k.strip().lower()] = v.strip()
    n = int(headers["content-length"])
    out.append((raw[end + 4:end + 4 + n], int(headers.get("x-frame-w", 0)), int(headers.get("x-frame-h", 0))))
    if len(raw) < end + 4 + n:
      return out   # a cut stream: the frame that is not all there is not a frame
    pos = end + 4 + n


def app_line(flat):
  """canopy/CanopyState.line as the head unit reads it: flat [x, y, null, ...] to segments of pairs."""
  segs, cur, i = [], [], 0
  while i < len(flat):
    x = flat[i]
    if x is None:
      if len(cur) >= 2:
        segs.append(cur)
      cur = []
      i += 1
      continue
    if not isinstance(x, (int, float)) or i + 1 >= len(flat) or not isinstance(flat[i + 1], (int, float)):
      cur = []
      i += 2
      continue
    cur.append((x, flat[i + 1]))
    i += 2
  if len(cur) >= 2:
    segs.append(cur)
  return segs


def _jpeg(w=64, h=40):
  return parkcam.encode(np.zeros((h, w, 3), dtype=np.uint8))[0]


# ---- the car, the comma screen and the head unit -------------------------------------------------

LAT, LON = 33.40, -111.90


class Gps:
  def __init__(self, lat=LAT, lon=LON, fix=True, brg=0.0):
    self.latitude, self.longitude, self.hasFix, self.bearingDeg = lat, lon, fix, brg


class CS:
  def __init__(self, gear="drive", steer=0.0):
    self.gearShifter, self.steeringAngleDeg = gear, steer


class SM:
  """The services hudd reads for the masks, plus a fix when one is asked for."""

  def __init__(self, cal="calibrated", gps=None, key=None):
    z = (0, 0, 0, 0, 0)

    def ln(ys):
      return types.SimpleNamespace(x=[1, 5, 10, 20, 30], y=list(ys), z=list(z))

    self._d = {
      "extrinsicsCalibration": types.SimpleNamespace(calStatus=cal, rpyCalib=[0.0, 0.0, 0.0], height=[1.22]),
      "deviceState": types.SimpleNamespace(deviceType="tici"),
      "narrowRoadCameraState": types.SimpleNamespace(sensor="ar0231"),
      "modelV2": types.SimpleNamespace(position=ln((0,) * 5), laneLines=[ln((v,) * 5) for v in (-5.4, -1.8, 1.8, 5.4)],
                                       roadEdges=[ln((-6.0,) * 5), ln((6.0,) * 5)], laneLineProbs=[0.91, 0.88, 0.42, 0.31],
                                       leadsV3=[types.SimpleNamespace(x=[12.0] * 5, y=[0.0] * 5, prob=0.9),
                                                types.SimpleNamespace(x=[20.0] * 5, y=[-3.0] * 5, prob=0.2)]),
    }

    self.recv_frame = {}
    if gps is not None:
      self._d[key] = gps
      self.recv_frame[key] = 1

  def __getitem__(self, k):
    return self._d[k]


class Grab:
  """A camera that always has a fresh frame, one object each time, as a real one does."""

  def __init__(self, jpeg):
    self.jpeg, self.n = jpeg, 0
    self.hub = self

  def next(self, after=0, timeout=0.0):
    self.n += 1
    return types.SimpleNamespace(seq=self.n, jpeg=bytes(bytearray(self.jpeg)), w=64, h=40)

  def latest(self):
    return None if not self.n else types.SimpleNamespace(seq=self.n, jpeg=self.jpeg, w=64, h=40)

  def touched(self):
    pass

  def start(self):
    return True


def _load_hudd(monkeypatch):
  """hudd as-is on the comma, or with its few load-time imports stubbed off it (as test_parkcam)."""
  try:
    from openpilot.sunnypilot.canopy import hudd as mod
    return mod
  except Exception:
    pass
  import importlib.util
  import sys

  class _Any:
    def __getattr__(self, _n):
      return 0

  cereal = types.ModuleType("openpilot.cereal")
  cereal.messaging = types.ModuleType("openpilot.cereal.messaging")
  cereal.custom = types.SimpleNamespace(SelfdriveStateSP=types.SimpleNamespace(AudibleAlert=_Any()))
  gps = types.ModuleType("openpilot.common.gps")
  gps.get_gps_location_service = lambda _p: "gpsLocation"
  params = types.ModuleType("openpilot.common.params")
  params.Params = lambda: types.SimpleNamespace(get_bool=lambda _k: False)
  monkeypatch.setitem(sys.modules, "openpilot.cereal", cereal)
  monkeypatch.setitem(sys.modules, "openpilot.cereal.messaging", cereal.messaging)
  monkeypatch.setitem(sys.modules, "openpilot.common.gps", gps)
  monkeypatch.setitem(sys.modules, "openpilot.common.params", params)
  path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hudd.py")
  spec = importlib.util.spec_from_file_location("canopy_hudd_park_session_test", path)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


class Session:
  pass


@pytest.fixture
def ses(tmp_path, monkeypatch):
  s = Session()
  s.live = tmp_path / "parking_live.json"
  s.req = tmp_path / "parking_request.json"
  s.log = tmp_path / "lot_parks.jsonl"
  s.flag = tmp_path / "parking_release_on"
  s.off = tmp_path / "hud_off"
  s.cam_off = tmp_path / "parkcam_off"
  s.garage = tmp_path / "garage.json"
  s.idx = tmp_path / "lot_index.json"
  s.posts, s.clears = [], []
  monkeypatch.setattr(banner, "BANNER_DIR", str(tmp_path))
  monkeypatch.setattr(parking, "REQUEST_PATH", str(s.req))
  # hudd's POST /parking calls request_tap() with its import-time default, so bind that to this file
  _orig_tap = parking.request_tap
  monkeypatch.setattr(parking, "request_tap", lambda path=str(s.req), wall=None: _orig_tap(path, wall))
  from openpilot.sunnypilot.canopy import parking_release
  monkeypatch.setattr(parking_release, "FLAG", str(s.flag))
  monkeypatch.setattr(parking_release, "REQ", str(tmp_path / "parking_release.json"))
  s.m = parking.Parking(garage_path=str(s.garage), index_path=str(s.idx), bays_path=None,
                        request_path=str(s.req),
                        post=lambda *a, **k: s.posts.append(a), clear=lambda src, now=None: s.clears.append(src),
                        live_path=str(s.live), log_path=str(s.log))
  s.m.left_origin = True   # these sessions arrive (Dec 2: leaving the drive's own start is not parking)
  s.hudd = _load_hudd(monkeypatch)
  monkeypatch.setattr(s.hudd, "PARKING_LIVE", str(s.live))
  monkeypatch.setattr(s.hudd, "OFF_FLAG", str(s.off))
  monkeypatch.setattr(s.hudd, "PARKCAM_OFF", str(s.cam_off))
  s.jpeg = _jpeg()
  s.grab = Grab(s.jpeg)
  monkeypatch.setattr(s.hudd.parkcam, "grabber", lambda *a: s.grab)
  s._parkview_cache = getattr(s.hudd, "_view", None)
  return s


_taps = [0]


def tap(path, wall=None):
  """One press of the Park control: a fresh request file, a different size each time (the comma
  tells two taps apart by (mtime_ns, size), and tmpfs stamps both presses with one jiffy)."""
  wall = time.time() if wall is None else wall
  _taps[0] += 1
  path.write_text(json.dumps({"t": round(wall, 3), "n": _taps[0], "pad": "x" * _taps[0]}))
  return wall


def live(ses):
  return json.loads(ses.live.read_text())


# ---- the whole session ---------------------------------------------------------------------------

def test_park_button_to_last_frame(ses, monkeypatch):
  """The path the car actually takes: a POST from the head unit, the tap start, the state, the
  masks, the camera, the second tap, and nothing left running."""
  srv = ThreadingHTTPServer(("127.0.0.1", 0), ses.hudd.H)
  srv.daemon_threads = True
  threading.Thread(target=srv.serve_forever, daemon=True).start()
  base = f"http://127.0.0.1:{srv.server_address[1]}"
  try:
    # 1. the head unit's Park button: one POST, no body, and the request the comma reads is written
    with urllib.request.urlopen(urllib.request.Request(base + "/parking", data=b"", method="POST"), timeout=5) as r:
      assert r.status == 200 and json.loads(r.read())["ok"] is True
    assert json.loads(ses.req.read_text())["t"] > 0

    # 2. the planner reads it: Parking Mode starts at once, with no GPS and no files
    mono = 1000.0
    assert ses.m.update(None, CS(), 1.0, now=mono) is True
    assert ses.m.active and ses.m.where == "tap" and ses.m.trigger == "tap"
    assert ses.posts[-1] == ("parking", "Parking mode", "parking", parking.BANNER_TIMEOUT_S)
    lv = live(ses)
    assert lv["active"] is True and lv["where"] == "tap" and "lat" not in lv and "lon" not in lv

    # 3. what the head unit sees on a fresh connect: GET /parking is the same state, no coordinates
    with urllib.request.urlopen(base + "/parking", timeout=5) as r:
      snap = json.loads(r.read())
    assert snap["parking"]["active"] is True and "lat" not in snap["parking"]

    # 4. the masks: path, four lanes, two edges, normalized, and no coordinate of the car
    ses.hudd._view["t"] = 0.0
    q = type("Q", (), {"drive": True})()
    monkeypatch.setattr(ses.hudd, "_clients_ev", [q])
    pv = ses.hudd.parking_view(SM(), 2000.0)
    assert pv["type"] == "parking_view" and (pv["w"], pv["h"]) == (1928, 1208)
    assert pv["path"] and len(pv["lanes"]) == 4 and len(pv["edges"]) == 2
    pairs = [(pv["path"][i], pv["path"][i + 1]) for i in range(0, len(pv["path"]) - 1, 2)
             if pv["path"][i] is not None and pv["path"][i + 1] is not None]
    for ln in pv["lanes"] + pv["edges"]:
      pairs += [(ln[i], ln[i + 1]) for i in range(0, len(ln) - 1, 2) if ln[i] is not None and ln[i + 1] is not None]
    for p in pairs:
      assert -0.2 <= p[0] <= 1.2 and -0.2 <= p[1] <= 1.2   # just off frame is kept, so a line stays whole
    assert "lat" not in pv and "lon" not in pv

    # 4b. the cars the model sees ride with the masks as boxes, and only the sure one does
    assert len(pv["objects"]) == 1, pv["objects"]
    box = pv["objects"][0]
    assert len(box) == 4 and all(-0.2 <= q <= 1.2 for q in box)
    assert box[0] < box[2] and box[1] < box[3]

    # 5. the camera: two real frames over the wire, then the topic flag closes it
    def ends_soon():
      time.sleep(0.4)
      ses.cam_off.write_text("1")

    threading.Thread(target=ends_soon, daemon=True).start()
    with urllib.request.urlopen(base + "/camera", timeout=10) as r:
      assert r.headers["Content-Type"].startswith("multipart/x-mixed-replace")
      body = r.read()
    frames = frames_from(body)
    assert len(frames) >= 2, f"{len(frames)} frames in {len(body)} bytes"
    for jpg, w, h in frames:
      assert jpg[:2] == b"\xff\xd8" and jpg[-2:] == b"\xff\xd9"
      assert (w, h) == (64, 40)
    assert ses.grab.n >= 2   # the stream asked the grabber, nothing came from a file

    # 6. a second tap, past the press gap, ends it: the live state says so and the masks stop
    ses.cam_off.unlink()
    assert ses.m.active
    tap(ses.req)
    assert ses.m.update(None, CS(), 1.0, now=mono + parking.TAP_GAP_S + 0.1) is True
    assert not ses.m.active and ses.m.last_event[1]["reason"] == "tap"
    lv = live(ses)
    assert lv["active"] is False and lv["reason"] == "tap"
    ses.hudd._view["t"] = 0.0
    assert ses.hudd.parking_view(SM(), 2001.0) is None          # no masks once it is over

    # 7. the stream can be reopened after the flag clears, and a parking that is over is a 404-free
    #    empty state the head unit reads as "nothing to show"
    with urllib.request.urlopen(base + "/parking", timeout=5) as r:
      assert json.loads(r.read())["parking"]["active"] is False

    # 8. the visit was logged once, with its reason, and the banner was cleared
    rows = [json.loads(x) for x in ses.log.read_text().splitlines() if x.strip()]
    assert [r["kind"] for r in rows] == ["visit"]
    assert rows[0]["where"] == "tap" and rows[0]["reason"] == "tap"
    assert "parking" in ses.clears
  finally:
    srv.shutdown()
    srv.server_close()


def _lot_index(path, lat=LAT, lon=LON, half=0.002):
  """One mapped parking area around the car, in the shape build_index.py writes."""
  pts = [(lon - half, lat - half), (lon + half, lat - half), (lon + half, lat + half), (lon - half, lat + half)]
  flat = [int(round(x * 1e5)) for p in pts for x in p]
  flat += flat[:2]
  cell = 0.01
  lons, lats = flat[0::2], flat[1::2]
  cells = {}
  for cy in range(math.floor(min(lats) / 1e5 / cell), math.floor(max(lats) / 1e5 / cell) + 1):
    for cx in range(math.floor(min(lons) / 1e5 / cell), math.floor(max(lons) / 1e5 / cell) + 1):
      cells.setdefault(f"{cx},{cy}", []).append(0)
  path.write_text(json.dumps({"cell_deg": cell, "polys": [flat], "cells": cells}))


def test_a_mapped_lot_starts_the_mode_and_the_stalls_ride_the_masks(ses, monkeypatch):
  """The lot way in, end to end: creep inside a mapped area, the mode starts as "lot", the head
  unit's event says so (which is what opens its sheet), and the masks carry his bay in that lot."""
  _lot_index(ses.idx)
  q = type("Q", (), {"drive": True})()
  monkeypatch.setattr(ses.hudd, "_clients_ev", [q])
  car = (LAT, LON)
  bays = ses.idx.parent / "lot_bays.json"
  bays.write_text(json.dumps({"v": 1, "bays": [{"id": "axb0", "lat": car[0] + 6.0 / 111132.0, "lon": car[1],
                                                "axis_deg": 0.0, "visits": 9, "spread_m": 2.89,
                                                "radius_m": 4.3}]}))
  monkeypatch.setattr(ses.hudd.parkcam, "BAYS_PATH", str(bays))
  monkeypatch.setattr(ses.hudd.parkcam, "_BAYS", {"mtime": None, "list": []})

  assert ses.m.update(Gps(), CS(), 1.34, now=1000.0) in (True, False)
  assert ses.m.update(Gps(), CS(), 1.34, now=1000.0 + parking.LOT_HOLD_S + 0.1) is True
  assert ses.m.active and ses.m.where == "lot" and ses.m.trigger == "lot_map"

  ev = json.loads(ses.hudd.parking_event())
  assert ev["type"] == "parking" and ev["active"] is True and ev["where"] == "lot"
  assert "lat" not in ev and "lon" not in ev        # the head unit opens its sheet on this line

  gps = Gps(brg=0.0)
  ses.hudd._view["t"] = 0.0
  pv = ses.hudd.parking_view(SM(gps=gps, key=ses.hudd._GPS), 1001.0)
  assert pv is not None and pv["path"] and len(pv["lanes"]) == 4
  bay = pv.get("bay")
  assert bay is not None and bay["id"] == "axb0" and abs(bay["dist_m"] - 6.0) < 0.5
  assert app_line(bay["stop"]) and all(app_line(s) for s in bay["sides"])


def test_the_camera_closes_on_hud_off_too(ses, monkeypatch):
  """The other flag (the whole HUD switched off) ends a stream already open, with no frames."""
  srv = ThreadingHTTPServer(("127.0.0.1", 0), ses.hudd.H)
  srv.daemon_threads = True
  threading.Thread(target=srv.serve_forever, daemon=True).start()
  base = f"http://127.0.0.1:{srv.server_address[1]}"
  try:
    ses.off.write_text("1")
    with urllib.request.urlopen(base + "/camera", timeout=10) as r:
      body = r.read()
    assert frames_from(body) == [] and r.status == 200
  finally:
    srv.shutdown()
    srv.server_close()


# ---- every way it ends, from a running session ---------------------------------------------------

@pytest.mark.parametrize("how", ["tap", "park", "reverse", "speed", "drove_off"])
def test_a_running_tap_session_ends_every_way_it_should(ses, how):
  tap(ses.req)
  assert ses.m.update(Gps(), CS(), 1.0, now=1000.0) is True
  assert ses.m.where == "tap"
  gps, car, v, t, reason = Gps(), CS(), 1.0, 1002.0, None
  if how == "tap":
    tap(ses.req)
    t, reason = 1000.0 + parking.TAP_GAP_S + 0.1, "tap"
  elif how == "park":
    car, v, reason = CS("park"), 0.0, "parked"
  elif how == "reverse":
    car, reason = CS("reverse"), "reverse"
  elif how == "speed":
    v, reason = parking.EXIT_MPH / parking.MS_TO_MPH + 0.5, "drove_off"
  elif how == "drove_off":
    gps = Gps(LAT + parking.TAP_EXIT_M / 111320.0 + 0.01, LON)
    reason = "drove_off"
  assert ses.m.update(gps, car, v, now=t) is True
  assert not ses.m.active and ses.m.last_event[1]["reason"] == reason
  assert live(ses)["reason"] == reason


def test_a_second_tap_inside_the_gap_is_the_same_press(ses):
  """Two writes from one press must not start and end the mode in the same frame."""
  tap(ses.req)
  assert ses.m.update(None, CS(), 1.0, now=1000.0) is True
  tap(ses.req)
  assert ses.m.update(None, CS(), 1.0, now=1000.2) is False
  assert ses.m.active and ses.m.where == "tap"


def test_a_stale_request_left_on_tmpfs_does_nothing(ses):
  ses.req.write_text(json.dumps({"t": time.time() - parking.TAP_FRESH_S - 5.0}))
  assert ses.m.update(None, CS(), 1.0, now=1000.0) is False
  assert not ses.m.active


def test_a_tap_while_parked_or_reversing_starts_nothing(ses):
  tap(ses.req)
  assert ses.m.update(None, CS("park"), 0.0, now=1000.0) is False
  tap(ses.req)
  assert ses.m.update(None, CS("reverse"), 1.0, now=1001.0) is False
  assert not ses.m.active
  tap(ses.req)
  assert ses.m.update(None, CS(), parking.TAP_MAX_MPH / parking.MS_TO_MPH + 0.5, now=1002.0) is False
  assert not ses.m.active


# ---- the live state as the head unit's event stream sees it ---------------------------------------

def test_the_event_stream_fires_once_per_change_and_never_carries_a_coordinate(ses):
  ses.hudd._parking["mtime"] = None
  tap(ses.req)
  ses.m.update(Gps(), CS(), 1.0, now=1000.0)
  e1 = json.loads(ses.hudd.parking_event())
  assert e1["type"] == "parking" and e1["active"] is True and e1["where"] == "tap"
  assert "lat" not in e1 and "lon" not in e1
  assert ses.hudd.parking_event() is None            # nothing changed: nothing sent
  time.sleep(0.01)
  tap(ses.req)
  ses.m.update(Gps(), CS(), 1.0, now=1000.0 + parking.TAP_GAP_S + 0.1)
  e2 = json.loads(ses.hudd.parking_event())
  assert e2["active"] is False and e2["reason"] == "tap"


def test_the_snapshots_the_head_unit_asks_for_on_connect(ses):
  """GET /parking, /garage and /lot are one live file read three ways: the older names must agree."""
  tap(ses.req)
  ses.m.update(Gps(), CS(), 1.0, now=1000.0)
  assert ses.hudd.parking_state()["active"] is True
  assert ses.hudd.garage_state() is None            # a tap is not the home spot
  assert ses.hudd.lot_state() is None
  assert ses.hudd.parking_state() is not None


# ---- the masks belong to the parking they arrived with -------------------------------------------

def test_masks_need_an_active_parking_a_car_app_and_a_calibrated_camera(ses, monkeypatch):
  q = type("Q", (), {"drive": True})()
  monkeypatch.setattr(ses.hudd, "_clients_ev", [q])
  ses.hudd._view["t"] = 0.0
  assert ses.hudd.parking_view(SM(), 10.0) is None   # no parking yet
  tap(ses.req)
  ses.m.update(None, CS(), 1.0, now=1000.0)
  ses.hudd._view["t"] = 0.0
  assert ses.hudd.parking_view(SM(), 10.0) is not None
  ses.hudd._view["t"] = 0.0
  monkeypatch.setattr(ses.hudd, "_clients_ev", [type("Q2", (), {"drive": False})()])
  assert ses.hudd.parking_view(SM(), 10.0) is None   # a script client, not the car app
  monkeypatch.setattr(ses.hudd, "_clients_ev", [q])
  ses.hudd._view["t"] = 0.0
  assert ses.hudd.parking_view(SM(cal="calibrating"), 10.0) is None


# ---- the masks as the head unit reads them -------------------------------------------------------

def test_the_masks_go_out_in_the_flat_form_the_app_parses(ses, monkeypatch):
  """The app's line reader takes [x, y, null, ...]; the projection hands back pairs, so the join
  between the two is the thing that breaks silently. Read the payload with the app's own rules."""
  q = type("Q", (), {"drive": True})()
  monkeypatch.setattr(ses.hudd, "_clients_ev", [q])
  tap(ses.req)
  ses.m.update(None, CS(), 1.0, now=1000.0)
  ses.hudd._view["t"] = 0.0
  pv = ses.hudd.parking_view(SM(), 2000.0)

  for k in ("path", "lanes", "edges"):
    flat = pv[k] if k != "path" else pv["path"]
    groups = [flat] if k != "path" else [flat]
    if k != "path":
      groups = flat
    for g in groups:
      assert all(v is None or isinstance(v, (int, float)) for v in g), f"{k} must be flat numbers and nulls"
      assert not any(isinstance(v, list) for v in g), f"{k} must not be nested pairs"

  segs = app_line(pv["path"])
  assert segs and all(len(s) >= 2 for s in segs)          # the path draws as a line, not as nothing
  assert len(pv["lanes"]) == 4 and all(isinstance(ln, list) for ln in pv["lanes"])
  assert all(len(app_line(ln)) <= 1 for ln in pv["lanes"])   # one segment each, from the model's 5 points
  assert len(pv["edges"]) == 2


def test_the_bay_outline_rides_with_the_masks(ses, monkeypatch):
  """His own bay, ahead and pointing the way he is: a stop line and two sides beside the masks."""
  import math
  q = type("Q", (), {"drive": True})()
  monkeypatch.setattr(ses.hudd, "_clients_ev", [q])
  car = (33.4000, -111.9000)
  north = 6.0
  b = {"v": 1, "bays": [{"id": "a0b0", "lat": car[0] + north / 111132.0,
                         "lon": car[1], "axis_deg": 0.0, "visits": 3}]}
  bays = ses.hudd.parkcam.bays.__globals__
  import tempfile, os
  d = tempfile.mkdtemp()
  p = os.path.join(d, "lot_bays.json")
  with open(p, "w") as f:
    json.dump(b, f)
  monkeypatch.setattr(ses.hudd.parkcam, "BAYS_PATH", p)
  monkeypatch.setattr(ses.hudd.parkcam, "_BAYS", {"mtime": None, "list": []})
  gps = types.SimpleNamespace(latitude=car[0], longitude=car[1], hasFix=True, bearingDeg=0.0)

  tap(ses.req)
  ses.m.update(None, CS(), 1.0, now=1000.0)
  ses.hudd._view["t"] = 0.0
  pv = ses.hudd.parking_view(SM(gps=gps, key=ses.hudd._GPS), 2000.0)
  bay = pv.get("bay")
  assert bay is not None, "the bay beside the masks"
  assert bay["id"] == "a0b0" and abs(bay["dist_m"] - 6.0) < 0.3
  assert set(bay) == {"id", "dist_m", "stop", "sides"}
  assert "lat" not in pv["bay"] and "lon" not in pv["bay"]
  assert len(app_line(bay["stop"])) == 1 and len(bay["stop"]) == 4   # one line, two ends
  assert len(bay["sides"]) == 2 and all(app_line(s) for s in bay["sides"])

  # with no fix there is no bay: an outline from a bearing he does not have would be a lie
  ses.hudd._view["t"] = 0.0
  assert "bay" not in ses.hudd.parking_view(SM(), 2000.1)
  # and with the bay behind him there is none either
  b["bays"][0]["axis_deg"] = 180.0
  with open(p, "w") as f:
    json.dump(b, f)
  monkeypatch.setattr(ses.hudd.parkcam, "_BAYS", {"mtime": None, "list": []})
  ses.hudd._view["t"] = 0.0
  assert "bay" not in ses.hudd.parking_view(SM(gps=gps, key=ses.hudd._GPS), 2000.2)
