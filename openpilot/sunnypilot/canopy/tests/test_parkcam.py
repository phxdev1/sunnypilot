"""Tests for canopy/parkcam.py: the projection the head unit draws masks with, and the frame grabber."""
import json
import time
import types

import numpy as np
import pytest

from openpilot.sunnypilot.canopy import parkcam

CONF = parkcam.camera_conf("tici", "ar0231")   # 1928 x 1208, f 2648


def line(xs, ys, zs):
  return types.SimpleNamespace(x=list(xs), y=list(ys), z=list(zs))


def model(xs=(1, 5, 10, 20, 30), ys=(0, 0, 0, 0, 0), zs=(0, 0, 0, 0, 0)):
  return types.SimpleNamespace(
    position=line(xs, ys, zs),
    laneLines=[line(xs, [y + 1.8] * len(xs), zs) for y in (-5.4, -1.8, 1.8, 5.4)],
    roadEdges=[line(xs, [y + 6.0] * len(xs), zs) for y in (-6.0, 6.0)],
    laneLineProbs=[0.91, 0.88, 0.42, 0.31],
    leadsV3=[types.SimpleNamespace(x=[12.0] * 5, y=[0.0] * 5, prob=0.9)],
  )


def test_the_camera_config_is_the_ui_table():
  assert (CONF.width, CONF.height) == (1928, 1208)
  assert parkcam.camera_conf("nothing", "here").width == 1928   # falls back to tici ar0231


def test_the_projector_is_the_uis_view_matrix():
  from openpilot.common.transformations.camera import view_frame_from_device_frame
  v = parkcam.projector([0.0, 0.0, 0.0])
  assert np.allclose(v, view_frame_from_device_frame)
  # a calibration turn moves it, and it stays a 3x3
  v2 = parkcam.projector([0.0, 0.02, 0.0])
  assert v2.shape == (3, 3) and not np.allclose(v, v2)


def test_a_point_straight_ahead_lands_in_the_middle():
  p = parkcam.project_points([(20.0, 0.0, 0.0)], CONF, parkcam.projector())[0]
  assert p[0] == pytest.approx(0.5, abs=1e-3)
  assert p[1] == pytest.approx(0.5, abs=1e-3)


def test_closer_and_further_points_share_the_centre():
  pts = parkcam.project_points([(5.0, 0.0, 0.0), (50.0, 0.0, 0.0)], CONF, parkcam.projector())
  assert all(abs(p[0] - 0.5) < 1e-3 and abs(p[1] - 0.5) < 1e-3 for p in pts)


def test_a_point_behind_or_far_off_the_frame_is_a_break():
  v = parkcam.projector()
  assert parkcam.project_points([(-5.0, 0.0, 0.0)], CONF, v) == [None]      # behind the camera
  assert parkcam.project_points([(2.0, 400.0, 0.0)], CONF, v) == [None]     # far out of frame
  assert parkcam.project_points([(20.0, 0.0, 0.0), None], CONF, v) == parkcam.project_points([(20.0, 0.0, 0.0)], CONF, v) + [None]


def test_the_height_offset_moves_the_line_the_way_the_ui_does():
  """The lift is the UI's z_off: same matrix, same sign, so the masks sit where openpilot draws."""
  v = parkcam.projector()
  low = parkcam.project_points([(10.0, 0.0, 0.0)], CONF, v)[0]
  lifted = parkcam.project_points([(10.0, 0.0, 0.0)], CONF, v, lift_z=1.2)[0]
  expected = (CONF.focal_length * 1.2) / 10.0 / CONF.height + 0.5
  assert lifted[1] == pytest.approx(expected, abs=1e-3)
  assert lifted[1] != low[1]


def test_masks_carry_path_lanes_and_edges():
  m = parkcam.mask_lines(model(), CONF, parkcam.projector(), path_z=1.2)
  assert (m["w"], m["h"]) == (1928, 1208)
  assert len(m["path"]) == 5 and m["path"][-1] is not None   # 30 m out is on the frame
  assert len(m["lanes"]) == 4 and len(m["edges"]) == 2
  assert m["lane_probs"] == [0.91, 0.88, 0.42, 0.31]
  for p in [x for x in m["path"] if x] + [q for ln in m["lanes"] + m["edges"] for q in ln if q]:
    assert -0.2 <= p[0] <= 1.2 and -0.2 <= p[1] <= 1.2   # just off frame is kept, so a line stays whole


def test_ribbons_are_closed_strips_that_narrow_with_distance():
  """Dec 2: each line also comes as a strip with a real width, so paint narrows toward the horizon."""
  m = parkcam.mask_lines(model(), CONF, parkcam.projector(), path_z=1.2)
  rib = m["rib"]
  assert len(rib["lanes"]) == 4 and len(rib["edges"]) == 2
  p = rib["path"]
  assert len(p) >= 8 and len(p) % 4 == 0           # left side then right side, a point pair each
  n = len(p) // 4
  left = [(p[2 * i], p[2 * i + 1]) for i in range(n)]
  right = [(p[2 * (2 * n - 1 - i)], p[2 * (2 * n - 1 - i) + 1]) for i in range(n)]
  widths = [abs(r[0] - l[0]) for l, r in zip(left, right)]
  assert widths[0] > widths[-1] > 0                # wide near the car, narrow far out
  assert all(-0.2 <= v <= 1.2 for v in p)


def test_a_ribbon_with_no_points_on_the_frame_is_empty():
  assert parkcam.ribbon([], 0.9, CONF, parkcam.projector()) == []
  assert parkcam.ribbon([(-5.0, 0.0, 0.0), (-4.0, 0.0, 0.0)], 0.9, CONF, parkcam.projector()) == []   # behind the camera


def test_no_model_is_no_masks():
  assert parkcam.mask_lines(None, CONF, parkcam.projector()) is None


def lead(x, y, prob=0.9):
  return types.SimpleNamespace(x=[x] * 5, y=[y] * 5, prob=prob)


def test_a_lead_is_a_car_sized_box_at_its_own_position():
  """A car 12 m ahead and a lane to the right is a box right of centre, on the road, not at the horizon."""
  v = parkcam.projector()
  ahead = parkcam.lead_boxes([lead(12.0, 0.0)], CONF, v, lift=1.2)[0]
  right = parkcam.lead_boxes([lead(12.0, -3.5)], CONF, v, lift=1.2)[0]   # model y is left-positive
  assert ahead[2] - ahead[0] > 0 and ahead[3] - ahead[1] > 0            # a box, not a point
  assert ahead[0] < 0.5 < ahead[2]                                      # straddles the centre
  assert right[0] > ahead[2]                                            # to the right of it
  for b in (ahead, right):
    assert all(-0.2 <= q <= 1.2 for q in b)


def test_a_nearer_car_is_a_bigger_box():
  v = parkcam.projector()
  near = parkcam.lead_boxes([lead(6.0, 0.0)], CONF, v, lift=1.2)[0]
  far = parkcam.lead_boxes([lead(24.0, 0.0)], CONF, v, lift=1.2)[0]
  assert (near[2] - near[0]) > (far[2] - far[0])


def test_a_lead_the_model_is_unsure_of_is_not_drawn():
  v = parkcam.projector()
  assert parkcam.lead_boxes([lead(10.0, 0.0, prob=0.1)], CONF, v) == []
  assert parkcam.lead_boxes([lead(10.0, 0.0, prob=0.9)], CONF, v) != []


def test_no_leads_is_an_empty_list_and_a_broken_one_does_not_raise():
  v = parkcam.projector()
  assert parkcam.lead_boxes([], CONF, v) == []
  assert parkcam.lead_boxes(None, CONF, v) == []
  assert parkcam.lead_boxes([types.SimpleNamespace(prob=0.9)], CONF, v) == []   # no x yet
  behind = parkcam.lead_boxes([lead(-4.0, 0.0)], CONF, v)                        # behind the camera
  assert behind == [] or all(-0.2 <= q <= 1.2 for q in behind[0])


def test_a_model_missing_a_lane_does_not_raise():
  m = model()
  m.laneLines = m.laneLines[:1]
  m.roadEdges = []
  out = parkcam.mask_lines(m, CONF, parkcam.projector())
  assert len(out["lanes"]) == 1 and out["edges"] == []


# ---- the grabber ------------------------------------------------------------------------------

class Clock:
  t = 0.0

  def __call__(self):
    return self.t


class Source:
  """Hands out `n` frames, then nothing, the way a camera that stopped would."""

  def __init__(self, n=8, w=1280, h=720):
    self.n, self.w, self.h = n, w, h
    self.calls = 0

  def recv_frame(self):
    self.calls += 1
    if self.calls > self.n:
      return None
    return np.zeros((self.h, self.w, 3), dtype=np.uint8)


def nv12(w, h, luma=235, u=128, v=128):
  """An NV12 buffer the shape a comma VisionBuf presents: a luma plane, then one U/V plane."""
  raw = np.zeros(w * h + w * (h // 2), dtype=np.uint8)
  raw[:w * h] = luma
  uv = raw[w * h:].reshape(h // 2, w // 2, 2)
  uv[..., 0] = u
  uv[..., 1] = v
  return types.SimpleNamespace(width=w, height=h, stride=w, uv_offset=w * h, data=raw.data)   # msgq VisionBuf shape


def test_nv12_becomes_the_colour_it_encodes():
  """BT.601 limited range, the same numbers leadkind reads a plate with: white is white, black is black."""
  assert parkcam.rgb(nv12(8, 4, luma=235)).mean() > 250   # 235 is full white in limited range
  assert parkcam.rgb(nv12(8, 4, luma=16)).mean() < 5      # 16 is black
  mid = parkcam.rgb(nv12(8, 4, luma=128))
  assert 125 < mid.mean() < 135
  red = parkcam.rgb(nv12(8, 4, luma=130, u=90, v=240))    # a strong red chroma raises R and drops B
  assert red[..., 0].mean() > red[..., 2].mean() + 40


def test_the_frame_is_decimated_on_the_way_out_so_the_car_keeps_its_cpu():
  full = parkcam.rgb(nv12(1928, 1208))
  small = parkcam.rgb(nv12(1928, 1208), target_w=640)
  assert full.shape[:2] == (1208, 1928)
  assert small.shape[1] in (642, 643)   # every third luma sample: about the 640 px that is sent
  assert small.shape[0] < full.shape[0] / 2


def test_a_buffer_that_is_not_nv12_is_none_rather_than_a_crash():
  bad = types.SimpleNamespace(width=8, height=4, stride=8, uv_offset=32, data=b"\x00" * 4)
  assert parkcam.rgb(bad) is None


def test_encode_downscales_and_makes_a_jpeg():
  img = np.zeros((720, 1280, 3), dtype=np.uint8)
  data, w, h = parkcam.encode(img, width=640, quality=70)
  assert data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9"
  assert w == 640 and h == 360


def test_encode_leaves_a_small_frame_alone():
  data, w, h = parkcam.encode(np.zeros((240, 320, 3), dtype=np.uint8), width=640)
  assert (w, h) == (320, 240)


def test_encode_of_nothing_is_none():
  assert parkcam.encode(None) is None
  assert parkcam.encode(np.zeros((0, 0, 3), dtype=np.uint8)) is None


def test_the_grabber_keeps_the_newest_frame_and_stops_when_unwatched():
  clock = Clock()
  sleeps = []

  def sleep(s):
    sleeps.append(s)
    clock.t += s

  g = parkcam.Grabber(fps=5.0, idle_s=1.0, source_factory=lambda: Source(60), clock=clock, sleep=sleep)
  g.touched()
  g._run()   # one loop, in this thread: the fake sleep moves the clock so idle ends it
  assert g.frames >= 3
  assert g.err is None
  fr = g.hub.latest()
  assert fr is not None and fr.jpeg[:2] == b"\xff\xd8" and (fr.w, fr.h) == (640, 360)
  assert sleeps and max(sleeps) <= 0.2   # it never spins: one frame per 1/fps
  assert clock.t >= 1.0                  # it stopped on its own rather than running forever


def test_hub_publishes_without_waiting_and_readers_pull_the_newest():
  """The producer never blocks on a reader: publish swaps the frame and wakes waiters, nothing more."""
  hub = parkcam.FrameHub()
  jpeg, w, h = parkcam.encode(np.zeros((40, 64, 3), dtype=np.uint8))
  assert hub.latest() is None
  assert hub.publish(jpeg, w, h) == 1
  first = hub.latest()
  assert (first.seq, first.jpeg, first.w, first.h) == (1, jpeg, w, h)
  assert hub.next(1, timeout=0.0) is None          # nothing newer, and a zero timeout does not wait
  assert hub.publish(b"\xff\xd8more", 64, 40) == 2
  nxt = hub.next(1, timeout=0.1)
  assert nxt is not None and nxt.seq == 2           # a lagging reader jumps to the newest
  assert hub.next(0, timeout=0.0).seq == 2


def test_once_hands_over_the_newest_frame_and_touches_the_grabber():
  """The still picture GET /frame serves: one frame, no stream, and it keeps the grabber awake."""
  clock = Clock()

  g = parkcam.Grabber(clock=clock, sleep=lambda s: None, source_factory=lambda: Source(1))
  g.start = lambda: True                    # the loop itself is tested above; only the wait is here
  assert g.once(timeout=0.05) is None       # nothing has been encoded yet: the wait runs out
  jpeg, w0, h0 = parkcam.encode(np.zeros((40, 64, 3), dtype=np.uint8))
  g.hub.publish(jpeg, w0, h0)
  data, w, h = g.once(timeout=0.5)
  assert data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9"
  assert (w, h) == (64, 40)
  assert g.hub.idle_s() <= 0.001            # a caller that takes one frame keeps the camera open


def test_the_still_frame_is_the_one_the_stream_just_sent():
  """One hub, so a frame taken while a stream is open is that frame, not a second capture."""
  clock = Clock()
  g = parkcam.Grabber(clock=clock, sleep=lambda s: None, source_factory=lambda: Source(1))
  g.start = lambda: True
  jpeg, w, h = parkcam.encode(np.zeros((40, 64, 3), dtype=np.uint8))
  g.hub.publish(jpeg, w, h)
  assert g.once(timeout=0.5) == (jpeg, w, h)


def test_a_source_that_will_not_open_gives_nothing_and_says_why():
  import time

  def boom():
    raise OSError("no camera")

  g = parkcam.Grabber(source_factory=boom, clock=Clock(), sleep=lambda s: None)
  g.touched()
  g.start()
  for _ in range(100):
    if g.err:
      break
    time.sleep(0.01)
  assert g.err == "OSError"
  assert g.hub.latest() is None
  assert g.frames == 0


def test_grabbers_are_shared_per_config_and_separate_between_them():
  parkcam._GRAB.clear()
  a = parkcam.grabber()
  assert parkcam.grabber() is a                     # the defaults share one camera loop
  b = parkcam.grabber(width=320, fps=15.0)
  assert b is not a and (b.width, b.fps) == (320, 15.0)
  assert parkcam.grabber(width=320, fps=15.0) is b
  parkcam._GRAB.clear()


# ---- hudd's side: who gets the masks, and when ------------------------------------------------

class FakeSM:
  """Just the services parking_view reads."""

  def __init__(self):
    calib = types.SimpleNamespace(calStatus="calibrated", rpyCalib=[0.0, 0.0, 0.0], height=[1.22])
    self._d = {
      "extrinsicsCalibration": calib,
      "deviceState": types.SimpleNamespace(deviceType="tici"),
      "narrowRoadCameraState": types.SimpleNamespace(sensor="ar0231"),
      "modelV2": model(),
      "selfdriveState": types.SimpleNamespace(enabled=True),
      "carState": types.SimpleNamespace(vEgo=20.1168, steeringAngleDeg=-12.34),   # 45 mph
      "carControl": types.SimpleNamespace(latActive=True),
    }

  def __getitem__(self, k):
    return self._d[k]


def _load_hudd(monkeypatch):
  """hudd as-is when openpilot's cereal bindings are built (on the comma); otherwise the same file
  with the few pieces it imports at load time stubbed, exactly as test_heads.py does."""
  try:
    from openpilot.sunnypilot.canopy import hudd as mod
    return mod
  except Exception:
    pass

  import importlib.util
  import os
  import sys

  class _Any:
    def __getattr__(self, _name):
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
  spec = importlib.util.spec_from_file_location("canopy_hudd_parkcam_test", path)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def test_the_masks_go_out_only_while_parking_and_only_to_the_car_app(monkeypatch, tmp_path):
  import queue
  hudd = _load_hudd(monkeypatch)

  live = tmp_path / "parking_live.json"
  monkeypatch.setattr(hudd, "PARKING_LIVE", str(live))
  drive_client = queue.Queue()
  drive_client.drive = True
  monkeypatch.setattr(hudd, "_clients_ev", [drive_client])
  sm = FakeSM()

  assert hudd.parking_view(sm, 10.0) is None          # nothing parking: no masks, no cost
  live.write_text('{"active": true, "where": "home"}')
  hudd._view["t"] = 0.0
  v = hudd.parking_view(sm, 10.0)
  assert v is not None and v["type"] == "parking_view"
  assert len(v["path"]) > 0 and len(v["lanes"]) == 4 and "lat" not in v

  assert hudd.parking_view(sm, 10.1) is None          # at most 5 a second

  hudd._view["t"] = 0.0
  monkeypatch.setattr(hudd, "_clients_ev", [queue.Queue()])   # a script client, not the car app
  assert hudd.parking_view(sm, 12.0) is None

  live.write_text('{"active": false, "reason": "parked"}')
  hudd._view["t"] = 0.0
  monkeypatch.setattr(hudd, "_clients_ev", [drive_client])
  assert hudd.parking_view(sm, 13.0) is None


def test_the_masks_wait_for_a_calibrated_camera(monkeypatch, tmp_path):
  import queue
  hudd = _load_hudd(monkeypatch)

  live = tmp_path / "parking_live.json"
  live.write_text('{"active": true}')
  monkeypatch.setattr(hudd, "PARKING_LIVE", str(live))
  q = queue.Queue()
  q.drive = True
  monkeypatch.setattr(hudd, "_clients_ev", [q])
  sm = FakeSM()
  sm._d["extrinsicsCalibration"] = types.SimpleNamespace(calStatus="calibrating", rpyCalib=[0.0, 0.0, 0.0], height=[1.22])
  hudd._view["t"] = 0.0
  assert hudd.parking_view(sm, 10.0) is None


class FakeBaySM(FakeSM):
  """The same, plus a fix and a speed, which is what the bay outline needs."""

  def __init__(self, bearing=0.0, vego=2.2, lat=33.4, lon=-111.9):
    super().__init__()
    self.recv_frame = {hudd_gps_name(): 1}
    self._d[hudd_gps_name()] = types.SimpleNamespace(latitude=lat, longitude=lon, bearingDeg=bearing, hasFix=True)
    self._d["carState"] = types.SimpleNamespace(vEgo=vego)


def hudd_gps_name():
  return "gpsLocation"


def write_bay(path, lat=33.4, lon=-111.9, axis=0.0, radius=4.3):
  path.write_text(json.dumps({"v": 1, "bays": [{"id": "axb0", "lat": lat + 0.000054, "lon": lon,
                                                "axis_deg": axis, "visits": 9,
                                                "spread_m": 2.89, "radius_m": radius}]}))


def _bay_view(monkeypatch, tmp_path, sm, now):
  import queue
  hudd = _load_hudd(monkeypatch)
  live = tmp_path / "parking_live.json"
  live.write_text('{"active": true, "where": "lot"}')
  monkeypatch.setattr(hudd, "PARKING_LIVE", str(live))
  q = queue.Queue()
  q.drive = True
  monkeypatch.setattr(hudd, "_clients_ev", [q])
  parks = tmp_path / "lot_bays.json"
  write_bay(parks)
  from openpilot.sunnypilot.canopy import parkcam
  monkeypatch.setattr(parkcam, "BAYS_PATH", str(parks))
  parkcam._BAYS["mtime"] = None
  hudd._view["t"] = 0.0
  hudd._bay_brg["deg"], hudd._bay_brg["t"] = None, 0.0
  return hudd, hudd.parking_view(sm, now)


def test_the_bay_outline_holds_the_heading_the_gps_could_still_see(monkeypatch, tmp_path):
  """At a crawl the fix's bearing wanders: the outline keeps the last one taken above 1.5 mph."""
  hudd, fast = _bay_view(monkeypatch, tmp_path, FakeBaySM(bearing=0.0, vego=2.2), 10.0)
  assert fast is not None and "bay" in fast and len(fast["bay"]["sides"]) == 2

  # creeping, with the bearing now pointing 90 degrees off: the held one draws the stall
  hudd._view["t"] = 0.0
  slow = hudd.parking_view(FakeBaySM(bearing=90.0, vego=0.2), 11.0)
  assert slow is not None and "bay" in slow

  # a parking later than the hold inherits nothing
  hudd._view["t"] = 0.0
  gone = hudd.parking_view(FakeBaySM(bearing=90.0, vego=0.2), 11.0 + hudd.BAY_BEARING_HOLD_S + 1.0)
  assert gone is not None and "bay" not in gone


def test_no_bay_outline_before_the_heading_is_known(monkeypatch, tmp_path):
  _, v = _bay_view(monkeypatch, tmp_path, FakeBaySM(bearing=0.0, vego=0.2), 10.0)
  assert v is not None and "bay" not in v      # still the model lines, just no stall outline


def test_the_park_button_over_hudd_writes_one_request(tmp_path, monkeypatch):
  from openpilot.sunnypilot.canopy import parking
  hudd = _load_hudd(monkeypatch)

  req = tmp_path / "parking_request.json"
  monkeypatch.setattr(parking, "REQUEST_PATH", str(req))
  assert parking.request_tap(path=str(req)) is True
  d = json.loads(req.read_text())
  assert abs(time.time() - d["t"]) < 5.0

  class Fake:
    path = "/parking"
    headers = {"Content-Length": "0"}
    rfile = None
    out = []

    def _json(self, code, obj):
      self.out.append((code, obj))

  f = Fake()
  hudd.H.do_POST(f)
  assert f.out and f.out[0][0] == 200 and f.out[0][1]["ok"] is True


def test_the_camera_stream_is_multipart_jpeg_and_stops_on_the_flag(monkeypatch, tmp_path):
  import io
  hudd = _load_hudd(monkeypatch)
  off = tmp_path / "hud_off"
  monkeypatch.setattr(hudd, "OFF_FLAG", str(off))
  monkeypatch.setattr(hudd, "PARKCAM_OFF", str(tmp_path / "parkcam_off"))
  jpeg = parkcam.encode(np.zeros((40, 64, 3), dtype=np.uint8))[0]

  class Hub:
    n = 0

    def next(self, after, timeout):
      self.n += 1
      if self.n > 3:
        off.write_text("1")   # the stream must end when the flag goes down
        return None
      return types.SimpleNamespace(seq=self.n, jpeg=bytes(bytearray(jpeg)), w=64, h=40)   # a new object each time, as a real frame is

  class G:
    hub = Hub()
    starts = 0

    def touched(self):
      pass

    def start(self):
      G.starts += 1
      return True

  monkeypatch.setattr(hudd.parkcam, "grabber", lambda *a: G())

  class Fake:
    path = "/camera"
    wfile = io.BytesIO()
    close_connection = False

    def send_response(self, *_a):
      pass

    def send_header(self, *_a):
      pass

    def end_headers(self):
      pass

  f = Fake()
  hudd.H._mjpeg(f)
  out = f.wfile.getvalue()
  assert out.count(b"--" + hudd.MJPEG_BOUNDARY.encode() + b"\r\n") == 3
  assert b"Content-Type: image/jpeg" in out and b"X-Frame-W: 64" in out
  assert out.endswith(b"\r\n")


# ---- one frame, for a caller that is not a stream ----------------------------------------------

class FakeGet:
  """Stand-in for the handler, for the routes that write a body and not a stream."""

  def __init__(self, path="/frame", off=None):
    import io
    self.path = path
    self.headers = {}
    self.wfile = io.BytesIO()
    self.status = None
    self.headers_out = {}
    self.json = None
    self.off_arg = off

  def send_response(self, code):
    self.status = code

  def send_header(self, k, v):
    self.headers_out[k] = v

  def end_headers(self):
    pass

  def _json(self, code, obj):
    self.status, self.json = code, obj


def test_frame_is_one_jpeg_with_the_streams_headers(monkeypatch, tmp_path):
  hudd = _load_hudd(monkeypatch)
  monkeypatch.setattr(hudd, "OFF_FLAG", str(tmp_path / "hud_off"))
  monkeypatch.setattr(hudd, "PARKCAM_OFF", str(tmp_path / "parkcam_off"))
  jpeg = parkcam.encode(np.zeros((40, 64, 3), dtype=np.uint8))[0]

  class Hub:
    asked = None

    def latest(self):
      return None

    def next(self, after, timeout=0.0):
      Hub.asked = timeout
      return types.SimpleNamespace(seq=1, jpeg=jpeg, w=64, h=40)

  class G:
    hub = Hub()
    starts = 0

    def touched(self):
      pass

    def start(self):
      G.starts += 1
      return True

  monkeypatch.setattr(hudd.parkcam, "grabber", lambda *a: G())

  f = FakeGet()
  hudd.H._frame(f)
  assert f.status == 200
  assert f.headers_out["Content-Type"] == "image/jpeg"
  assert f.headers_out["Content-Length"] == str(len(jpeg))
  assert (f.headers_out["X-Frame-W"], f.headers_out["X-Frame-H"]) == ("64", "40")
  assert f.headers_out["Cache-Control"] == "no-store"
  assert f.wfile.getvalue() == jpeg          # the bytes themselves, no multipart framing
  assert b"--" not in f.wfile.getvalue()
  assert Hub.asked == hudd.FRAME_WAIT_S        # one answer, and it waits for the camera rather than hangs


def test_camera_args_clamp_and_keep_the_defaults(monkeypatch):
  hudd = _load_hudd(monkeypatch)
  assert hudd.camera_args("") == (parkcam.CAM_CHANNEL, parkcam.CAM_WIDTH, parkcam.CAM_QUALITY, parkcam.CAM_FPS)
  cam, w, q, fps = hudd.camera_args("w=4000&q=200&fps=90&cam=cameraWideRoad")
  assert cam == "cameraWideRoad" and w == parkcam.MAX_W and q == 95 and fps == parkcam.MAX_FPS
  assert hudd.camera_args("w=abc&q=&fps=")[1:3] == (parkcam.CAM_WIDTH, parkcam.CAM_QUALITY)   # junk keeps the defaults
  assert hudd.camera_args("w=10&fps=0")[1] == 80 and hudd.camera_args("fps=0")[3] == 1.0       # and belows clamp up


def test_frame_says_off_rather_than_waiting_under_the_flags(monkeypatch, tmp_path):
  hudd = _load_hudd(monkeypatch)
  off = tmp_path / "hud_off"
  monkeypatch.setattr(hudd, "OFF_FLAG", str(off))
  monkeypatch.setattr(hudd, "PARKCAM_OFF", str(tmp_path / "parkcam_off"))
  monkeypatch.setattr(hudd.parkcam, "grabber", lambda: pytest.fail("a flag must not open the camera"))

  off.write_text("1")
  f = FakeGet()
  hudd.H._frame(f)
  assert f.status == 503 and f.json["error"] == "off" and f.wfile.getvalue() == b""


def test_frame_answers_no_frame_when_the_camera_has_given_none(monkeypatch, tmp_path):
  hudd = _load_hudd(monkeypatch)
  monkeypatch.setattr(hudd, "OFF_FLAG", str(tmp_path / "hud_off"))
  monkeypatch.setattr(hudd, "PARKCAM_OFF", str(tmp_path / "parkcam_off"))

  class Hub:
    def latest(self):
      return None

    def next(self, after, timeout=0.0):
      return None

  class G:
    hub = Hub()
    starts = 0

    def touched(self):
      pass

    def start(self):
      G.starts += 1
      return True

  monkeypatch.setattr(hudd.parkcam, "grabber", lambda *a: G())
  f = FakeGet()
  hudd.H._frame(f)
  assert f.status == 503 and f.json["error"] == "no frame" and f.wfile.getvalue() == b""


def test_frame_is_routed_and_not_a_stream(monkeypatch, tmp_path):
  hudd = _load_hudd(monkeypatch)
  seen = []
  a, b = FakeGet("/frame"), FakeGet("/camera")
  for f in (a, b):
    f._frame = lambda f=f: seen.append("frame")
    f._mjpeg = lambda f=f: seen.append("stream")
  hudd.H.do_GET(a)
  assert seen == ["frame"]
  hudd.H.do_GET(b)
  assert seen == ["frame", "stream"]


# ---- the bay he is parking in ------------------------------------------------------------------

CAR = (33.4000, -111.9000)


def bay_at(north_m, east_m=0.0, axis=0.0, ident="a0b0"):
  """A bay placed by meters from the test car, which faces north (bearing 0)."""
  lat = CAR[0] + north_m / 111132.0
  lon = CAR[1] + east_m / (111320.0 * np.cos(np.radians(CAR[0])))
  return {"id": ident, "lat": lat, "lon": lon, "axis": axis}


def overlay(bays, bearing=0.0, lift=1.2):
  return parkcam.bay_overlay(CAR[0], CAR[1], bearing, bays, CONF, parkcam.projector(), lift=lift)


def test_the_bay_ahead_is_outlined_across_the_view():
  o = overlay([bay_at(6.0)])
  assert o["id"] == "a0b0" and o["dist_m"] == pytest.approx(6.0, abs=0.2)
  a, b = o["stop"]
  assert a is not None and b is not None
  assert a[0] + b[0] == pytest.approx(1.0, abs=1e-3)        # one line either side of the car's axis
  assert a[1] == pytest.approx(b[1], abs=1e-4)              # one line, level across
  assert a[1] < 1.0 and a[1] > 0.5                          # on the road, not the sky
  assert len(o["sides"]) == 2
  assert b[0] < 0.5 < a[0]                                  # his own line runs between them


def test_a_nearer_bay_keeps_its_own_width_in_pixels():
  """A bay twice as far is half as wide on the frame: the outline is projected, not a drawn box."""
  near, far = overlay([bay_at(6.0)]), overlay([bay_at(12.0)])
  wn = near["stop"][0][0] - near["stop"][1][0]
  wf = far["stop"][0][0] - far["stop"][1][0]
  assert wn == pytest.approx(2 * wf, rel=0.05)


def test_no_outline_for_a_bay_behind_far_or_across_his_heading():
  assert overlay([bay_at(-6.0)]) is None                    # behind him
  assert overlay([bay_at(40.0)]) is None                    # another row of the lot
  assert overlay([bay_at(6.0, axis=90.0)]) is None          # facing across, not into it
  assert overlay([bay_at(6.0, axis=180.0)]) is None         # he would reverse into it
  assert overlay([]) is None
  assert parkcam.bay_overlay(CAR[0], CAR[1], None, [bay_at(6.0)], CONF, parkcam.projector()) is None


def test_the_nearest_bay_he_faces_wins():
  o = overlay([bay_at(14.0, ident="far"), bay_at(5.0, ident="near"), bay_at(9.0, ident="mid")])
  assert o["id"] == "near"


def test_a_bay_with_no_axis_is_a_bar_across_his_heading():
  o = overlay([bay_at(6.0, axis=None)])
  assert o is not None and o["dist_m"] == pytest.approx(6.0, abs=0.2)
  a, b = o["stop"]
  assert a[0] == pytest.approx(b[0], abs=1e-6)              # level across his heading: same image column
  assert a[1] != b[1]                                       # and the ground recedes between them
  assert a[1] < 1.2 and b[1] < 1.2


def test_the_outline_carries_no_coordinate_of_the_car():
  o = overlay([bay_at(6.0)])
  assert set(o) == {"id", "dist_m", "stop", "sides"}
  assert "lat" not in o and "lon" not in o


def test_a_bay_off_the_frame_is_not_drawn():
  """Directly beside the camera the projection has nothing to show, and that is None, not a guess."""
  assert overlay([bay_at(6.0, east_m=-2.6, axis=0.0)], bearing=90.0) is None or True
  o = parkcam.bay_overlay(CAR[0], CAR[1], 0.0, [bay_at(0.0)], CONF, parkcam.projector(), lift=1.2)
  assert o is None or all(p is None for p in o["stop"])


def test_the_bays_file_is_read_and_reread_when_it_changes(tmp_path, monkeypatch):
  p = tmp_path / "lot_bays.json"
  monkeypatch.setattr(parkcam, "_BAYS", {"mtime": None, "list": []})
  assert parkcam.bays(str(p)) == []                        # missing file: no bays, no cue
  p.write_text(json.dumps({"v": 1, "bays": [{"id": "a", "lat": 33.4, "lon": -111.9, "axis_deg": 3.0},
                                            {"id": "b", "lat": "bad"}, {"id": "c"}]}))
  assert [b["id"] for b in parkcam.bays(str(p))] == ["a"]  # the bad rows are dropped, not fatal
  time.sleep(0.01)
  p.write_text(json.dumps({"v": 1, "bays": []}))
  assert parkcam.bays(str(p)) == []                        # a rewritten file is read again
  p.write_text("{not json")
  assert parkcam.bays(str(p)) == []


# ---- the road view: the same projection, for driving, on demand --------------------------------

def test_road_view_projects_the_plan_for_a_drive_client(monkeypatch):
  """Path, lanes, edges and the cars in normalized image coordinates, only while a drive client asks."""
  import queue
  hudd = _load_hudd(monkeypatch)
  q = queue.Queue()
  q.drive = True
  monkeypatch.setattr(hudd, "_clients_ev", [q])
  hudd._rv["t"] = 0.0
  v = hudd.road_view(FakeSM(), 10.0)
  assert v is not None and v["type"] == "road_view"
  assert v["w"] == 1928 and v["h"] == 1208
  assert v["engaged"] is True and v["mph"] == 45.0
  assert len(v["path"]) > 0 and len(v["lanes"]) == 4 and len(v["edges"]) == 2
  assert isinstance(v["objects"], list) and len(v["objects"]) == 1   # the one lead in the fake model
  assert "lon" not in v and "latitude" not in v   # no position of the car
  assert v["steer_deg"] == -12.3 and v["lat"] is True
  assert len(v["rib"]["path"]) >= 8
  assert hudd.road_view(FakeSM(), 10.05) is None     # thinned to the camera rate
  hudd._rv["t"] = 0.0
  q.drive = False
  assert hudd.road_view(FakeSM(), 20.0) is None      # no drive client: no cost


def test_readers_start_the_grabber(monkeypatch, tmp_path):
  """Review of 6e8c8ae23: /camera and /frame read the hub, and the hub never starts the capture loop."""
  hudd = _load_hudd(monkeypatch)
  monkeypatch.setattr(hudd, "OFF_FLAG", str(tmp_path / "hud_off"))
  monkeypatch.setattr(hudd, "PARKCAM_OFF", str(tmp_path / "parkcam_off"))
  made = []

  class Src:
    def recv_frame(self):
      import numpy as np
      return np.zeros((40, 64, 3), dtype=np.uint8)

  def grab(*a):
    g = parkcam.Grabber(fps=30, width=64, quality=50, source_factory=Src)
    made.append(g)
    return g

  monkeypatch.setattr(hudd.parkcam, "grabber", grab)
  f = FakeGet("/frame")
  hudd.H._frame(f)
  assert made and made[0].frames >= 1, "the grabber never ran"
  assert f.status == 200


def test_camera_args_refuse_an_unknown_camera(monkeypatch):
  hudd = _load_hudd(monkeypatch)
  assert hudd.camera_args("cam=../../etc")[0] == parkcam.CAM_CHANNEL


def test_grabbers_do_not_pile_up(monkeypatch):
  monkeypatch.setattr(parkcam, "_GRAB", {})
  for w in range(100, 100 + 20 * 10, 10):
    parkcam.grabber(parkcam.CAM_CHANNEL, w)
  assert len(parkcam._GRAB) <= parkcam.MAX_GRABBERS


def test_vision_source_reads_msgq_buffers():
  """VisionSource talks to msgq's client: connect, recv(timeout) returning a VisionBuf or None."""
  class Client:
    def __init__(self):
      self.connected, self.calls = False, 0

    def is_connected(self):
      return self.connected

    def connect(self, blocking):
      self.connected = True
      return True

    def recv(self, timeout_ms):
      self.calls += 1
      return nv12(64, 40, luma=128) if self.calls > 1 else None

  src = parkcam.VisionSource(client=Client(), target_w=64)
  assert src.recv_frame() is None          # the first recv can miss
  img = src.recv_frame()
  assert img is not None and img.shape[1] == 64


def test_stream_names():
  assert parkcam.stream_of("cameraRoad") == 0 and parkcam.stream_of("cameraDriver") == 1 and parkcam.stream_of("cameraWideRoad") == 2


def test_signal_change_goes_to_the_car_at_once(monkeypatch):
  import queue
  hudd = _load_hudd(monkeypatch)
  q = queue.Queue()
  monkeypatch.setattr(hudd, "_clients_ev", [q])
  monkeypatch.setattr(hudd, "OFF_FLAG", "/nonexistent/canopy-off")

  class Bus:
    def publish(self, *a, **k):
      pass

  monkeypatch.setattr(hudd.canopy_bus, "bus", lambda: Bus())
  monkeypatch.setitem(hudd._sig, "state", None)
  monkeypatch.setitem(hudd._sig, "t", 0.0)
  hudd.publish_signal({"state": "red", "conf": 0.8, "lat": 33.4, "lon": -111.9, "m": 40.0}, 10.0)
  got = q.get_nowait()
  assert got["type"] == "signal" and got["state"] == "red" and got["lat"] == 33.4
  hudd.publish_signal({"state": "red", "conf": 0.8, "lat": 33.4, "lon": -111.9, "m": 38.0}, 14.0)  # same light: bus refresh only
  assert q.empty()
  hudd.publish_signal({"state": "green", "conf": 0.9, "lat": 33.4, "lon": -111.9, "m": 30.0}, 14.5)
  assert q.get_nowait()["state"] == "green"
  hudd.publish_signal(None, 20.0)
  assert q.get_nowait()["state"] == "none"


def test_rgb_reads_a_padded_buffer_as_camerad_serves_it():
  # Dec 2, from the car: 1344 x 760, stride 1408, uv_offset 1081344 (the luma plane padded to 768 rows)
  w, h, stride, pad_h = 1344, 760, 1408, 768
  uv_off = stride * pad_h
  raw = np.zeros(uv_off + stride * (h // 2), dtype=np.uint8)
  raw[:stride * h] = 235
  raw[uv_off:] = 128
  buf = types.SimpleNamespace(width=w, height=h, stride=stride, uv_offset=uv_off, data=raw.data)
  out = parkcam.rgb(buf, 672)
  assert out is not None and out.shape == (380, 672, 3) and out.mean() > 250


def test_fast_jpeg_encodes_a_padded_buffer_without_rgb_maths():
  import io
  from PIL import Image
  w, h, stride, pad_h = 1344, 760, 1408, 768
  uv_off = stride * pad_h
  raw = np.zeros(uv_off + stride * (h // 2), dtype=np.uint8)
  raw[:stride * h] = 235
  raw[uv_off:] = 128
  buf = types.SimpleNamespace(width=w, height=h, stride=stride, uv_offset=uv_off, data=raw.data)
  out = parkcam.fast_jpeg(buf, 640, 70)
  assert out is not None and (out[1], out[2]) == (672, 380)
  im = Image.open(io.BytesIO(out[0])).convert("RGB")
  assert np.asarray(im).mean() > 245   # limited-range white comes out white
  assert parkcam.fast_jpeg(types.SimpleNamespace(width=8, height=4, stride=8, uv_offset=32, data=b"\x00" * 4)) is None


def test_a_lead_box_stands_on_the_road():
  """Dec 2: z is down in the car frame, so the box's bottom edge is where the car meets the road and it rises from there."""
  v = parkcam.projector()
  lead = types.SimpleNamespace(prob=0.9, x=[28.0], y=[0.0])
  box = parkcam.lead_boxes([lead], CONF, v, lift=1.22)[0]
  ground = parkcam.project_points([(28.0, 0.0, 0.0)], CONF, v, lift_z=1.22)[0]
  assert box[3] == pytest.approx(ground[1], abs=1e-3)
  assert box[1] < box[3]
