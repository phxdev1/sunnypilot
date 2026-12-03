"""Parking camera: the road camera as JPEG frames for the head unit, and the model masks over them.

Mark, Nov 29: "if we click Park, the frames from the comma stream to the head unit so we can watch
it live. I want to see the masks rendered too."

Two pieces, both display only, neither in the driving loop:

  Grabber  The narrow road camera at CAM_FPS, downscaled to CAM_WIDTH and JPEG encoded, with only
           the newest frame kept in memory for hudd's GET /camera stream. It starts when a client
           asks for a frame and stops by itself after IDLE_S with none, so nothing is encoded while
           nobody is watching. hudd also stops it while /data/canopy/hud_off exists.

  masks    The model's path, lane lines and road edges projected into that frame as normalized
           image coordinates (0..1, y down, a null breaks the line), so the head unit draws them
           over the JPEG at whatever size it shows. The projection is the comma UI's own, with the
           same numbers its model_renderer draws with (intrinsic @ view_frame_from_device_frame @
           rot_from_euler(rpyCalib) on the model points), so the lines land where openpilot's do.
           Nothing here touches control: it is the same plan the screen already shows.
"""
import io
import json
import math
import os
import threading
import time

import numpy as np
from PIL import Image, ImageFilter

CAM_CHANNEL = "cameraRoad"
CAM_FPS = 12.0         # Dec 2: the live road view; the head unit reaches the comma over the phone's hotspot, and a frame costs about 10 ms (fast_jpeg)
CAM_WIDTH = 640        # long side before encoding: about 25 KB a frame at quality 70
CAM_QUALITY = 72       # Dec 2: with the cleanup a road frame is about 35 KB here, about 3 Mbit/s at 12 fps
MAX_W = 1920           # a caller may ask for the full frame, never more than it is
MAX_FPS = 30.0
MAX_GRABBERS = 8       # distinct size/rate combinations kept; idle ones go first
IDLE_S = 20.0          # with no client for this long, the grabber stops and encodes nothing

# The model's path points are dense near the car; the masks keep every other one past the first few.
MASK_IDX = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 23, 26, 29, 32]

# The bay he parks in (lotcam/bays.py): its learned stop point and the way he was facing there.
BAYS_PATH = "/data/canopy/lot_bays.json"
BAY_HALF_M = 1.3       # half a stall: the lines either side of the space
BAY_DEPTH_M = 5.5      # stop line back to the aisle
BAY_SHOW_M = 22.0      # only the bay he is at; further than this is somebody else's space
BAY_ALIGN_DEG = 60.0   # the bay he is heading into, not the one behind him

_GRAB = {}
_GRAB_LOCK = threading.Lock()
_BAYS = {"mtime": None, "list": []}


def rgb(buf, target_w=None):
  """A comma camera buffer as RGB, or None.

  The road camera is NV12: one full-resolution luma plane, then a single interleaved U/V plane at
  half resolution (BT.601 limited range, the numbers canopy/leadkind.py reads a plate with, so the
  two agree on colour). With target_w the frame is decimated on the way out, because the picture
  goes to the head unit 640 px wide and the colour maths on a full 1928 x 1208 frame is about
  130 ms of a CPU the car needs for driving. Display only, so a coarser sample costs nothing.
  """
  try:
    w, h, stride = int(buf.width), int(buf.height), int(buf.stride)
    data = getattr(buf, "data", None)   # msgq's VisionBuf is .data (this read .buf, which it has never had)
    raw = np.frombuffer(data if data is not None else buf.buf, dtype=np.uint8)
    uv_off = int(getattr(buf, "uv_offset", 0) or stride * h)   # camerad aligns the chroma plane; trust its offset
    if raw.size < uv_off + stride * (h // 2):
      return None
    k = 1 if not target_w else max(1, int(w // int(target_w)))
    # Dec 2: camerad pads the luma plane to an aligned height (uv_offset 1408 x 768 for a 760-row frame), so the luma is the
    # first stride * h bytes, not everything before uv_offset: reshape(h, stride) of the padded plane threw, and rgb() said None
    yp = raw[:stride * h].reshape(h, stride)[::k, :w][:, ::k].astype(np.float32)
    pairs = raw[uv_off:uv_off + stride * (h // 2)].reshape(h // 2, stride)[:, :(w // 2) * 2]
    uvp = pairs.reshape(h // 2, w // 2, 2)[::k, ::k]
    u = np.repeat(np.repeat(uvp[..., 0], 2, axis=0), 2, axis=1)
    v = np.repeat(np.repeat(uvp[..., 1], 2, axis=0), 2, axis=1)
    hh, ww = min(yp.shape[0], u.shape[0]), min(yp.shape[1], u.shape[1])
    u = u[:hh, :ww].astype(np.float32) - 128.0
    v = v[:hh, :ww].astype(np.float32) - 128.0
    yy = (yp[:hh, :ww] - 16.0) * 1.164
    out = np.stack([yy + 1.596 * v, yy - 0.392 * u - 0.813 * v, yy + 2.017 * u], -1)
    return np.clip(out, 0, 255).astype(np.uint8)
  except Exception:
    return None


def encode(img, width=CAM_WIDTH, quality=CAM_QUALITY):
  """One frame as (jpeg bytes, w, h), long side down to width. None on a frame it cannot encode."""
  if img is None or getattr(img, "size", 0) == 0:
    return None
  try:
    im = Image.fromarray(img)
    if im.width > width:
      im = im.resize((width, max(1, int(round(im.height * width / float(im.width))))))
    out = io.BytesIO()
    im.save(out, "JPEG", quality=int(quality))
    return out.getvalue(), int(im.width), int(im.height)
  except Exception:
    return None


def stream_of(channel):
  """The VisionIpc stream for a camera name. This openpilot's VisionStreamType says NARROW_ROAD and CABIN where
  upstream says ROAD and DRIVER; the numbers are the same (road 0, driver 1, wide road 2)."""
  try:
    from openpilot.cereal.visionipc import VisionStreamType as T
  except Exception:
    T = None

  def pick(*names, default):
    for n in names:
      v = getattr(T, n, None) if T is not None else None
      if v is not None:
        return v
    return default

  if channel == "cameraWideRoad":
    return pick("VISION_STREAM_WIDE_ROAD", default=2)
  if channel == "cameraDriver":
    return pick("VISION_STREAM_DRIVER", "VISION_STREAM_CABIN", default=1)
  return pick("VISION_STREAM_ROAD", "VISION_STREAM_NARROW_ROAD", default=0)


_Y_LUT = [min(255, max(0, round((i - 16) * 255 / 219))) for i in range(256)]     # BT.601 limited to full range: JPEG's YCbCr is full
_C_LUT = [min(255, max(0, round((i - 128) * 255 / 224 + 128))) for i in range(256)]


class Tone:
  """Dec 2: the live view's levels, eased frame to frame so it does not pump. The road camera's picture comes out flat
  and dim (a garage, a night street): the darkest and brightest 1 % of the luma are stretched to the full range, a
  gentle lift brightens the shadows, and the chroma gets a little more saturation."""

  def __init__(self, ease=0.15, sat=1.2):
    self.lo, self.hi, self.ease, self.sat = 16.0, 235.0, ease, sat

  def luts(self, y, uv=None):
    s = y[::4, ::4]
    lo, hi, med = (float(v) for v in np.percentile(s, (1, 99.5, 50)))
    hi = max(hi, lo + 48.0)   # a nearly flat frame (a wall) is not stretched into noise
    e = self.ease
    self.lo += (lo - self.lo) * e
    self.hi += (hi - self.hi) * e
    span = max(1.0, self.hi - self.lo)
    m = min(0.95, max(0.02, (med - self.lo) / span))
    g = min(1.0, max(0.5, float(np.log(0.42) / np.log(m))))   # the middle grey toward 42 %: lifts a dim scene, leaves a bright one
    self.g = getattr(self, "g", g) + (g - getattr(self, "g", g)) * e
    yl = [int(min(255, max(0, 255.0 * (max(0.0, i - self.lo) / span) ** self.g))) for i in range(256)]
    cu = cv = 128.0
    if uv is not None:   # half a grey-world correction: takes most of a garage bulb's yellow out, keeps the scene's own colour
      q = uv[::4, ::4]
      cu, cv = float(q[..., 0].mean()), float(q[..., 1].mean())
    self.cu = getattr(self, "cu", cu) + (cu - getattr(self, "cu", cu)) * e
    self.cv = getattr(self, "cv", cv) + (cv - getattr(self, "cv", cv)) * e
    du, dv = (self.cu - 128.0) * 0.5, (self.cv - 128.0) * 0.5
    ul = [int(min(255, max(0, round((i - 128 - du) * 255 / 224 * self.sat + 128)))) for i in range(256)]
    vl = [int(min(255, max(0, round((i - 128 - dv) * 255 / 224 * self.sat + 128)))) for i in range(256)]
    return yl, ul, vl


def fast_jpeg(buf, width=CAM_WIDTH, quality=CAM_QUALITY, tone=None):
  """Dec 2: an NV12 camera buffer straight to JPEG as (bytes, w, h), or None. JPEG is YCbCr itself, so the planes go to the
  encoder as they are (decimated by slicing, levels by a lookup in C) with no RGB maths in numpy: about 10 ms a frame
  against 60 for rgb() plus encode(), which held the live view near 3 fps."""
  try:
    w, h, stride = int(buf.width), int(buf.height), int(buf.stride)
    data = getattr(buf, "data", None)
    raw = np.frombuffer(data if data is not None else buf.buf, dtype=np.uint8)
    uv_off = int(getattr(buf, "uv_offset", 0) or stride * h)
    if raw.size < uv_off + stride * (h // 2):
      return None
    k = max(1, w // int(width)) if width else 1
    if k > 1 and k % 2:
      k -= 1   # an even step keeps luma and chroma the same size (chroma is already half)
    yfull = raw[:stride * h].reshape(h, stride)[:, :w]
    kc = max(1, k // 2)
    uv = raw[uv_off:uv_off + stride * (h // 2)].reshape(h // 2, stride)[:, :(w // 2) * 2].reshape(h // 2, w // 2, 2)
    yl, ul, vl = tone.luts(yfull, uv) if tone is not None else (_Y_LUT, _C_LUT, _C_LUT)
    Y = Image.fromarray(np.ascontiguousarray(yfull))
    if k > 1:
      Y = Y.reduce(k)   # a box average, not every k-th pixel: less noise and no shimmer
    Y = Y.point(yl)
    if tone is not None:
      Y = Y.filter(ImageFilter.UnsharpMask(radius=1.2, percent=60, threshold=2))
    U = Image.fromarray(np.ascontiguousarray(uv[..., 0]))
    V = Image.fromarray(np.ascontiguousarray(uv[..., 1]))
    if kc > 1:
      U, V = U.reduce(kc), V.reduce(kc)
    U, V = U.point(ul), V.point(vl)
    if U.size != Y.size:
      U, V = U.resize(Y.size), V.resize(Y.size)
    im = Image.merge("YCbCr", (Y, U, V))
    if im.width > int(width) * 1.2:
      im = im.resize((int(width), max(1, int(round(im.height * int(width) / float(im.width))))))
    out = io.BytesIO()
    im.save(out, "JPEG", quality=int(quality))
    return out.getvalue(), int(im.width), int(im.height)
  except Exception:
    return None


class VisionSource:
  """The road camera as frames, decimated toward the size they are sent at. recv_frame() is the whole interface."""

  def __init__(self, channel=CAM_CHANNEL, target_w=CAM_WIDTH, client=None):
    # The camera as msgq's VisionIpc serves it ("camerad" plus a stream), as canopy/leadkind.py reads it. This used
    # openpilot.cereal.messaging.VisionIpcClient, which does not exist: every grabber died on its first frame, so no
    # stream or still ever reached the head unit.
    if client is None:
      from msgq.visionipc import VisionIpcClient
      client = VisionIpcClient("camerad", stream_of(channel), True)
    self._c = client
    self.target_w = target_w

  def recv_frame(self):
    try:
      if not self._c.is_connected() and not self._c.connect(False):
        return None
      buf = self._c.recv(200)
    except Exception:
      return None
    if buf is None:
      return None
    return rgb(buf, self.target_w)

  def recv_jpeg(self, width, quality):
    """The next frame as (jpeg, w, h) by fast_jpeg, or None."""
    try:
      if not self._c.is_connected() and not self._c.connect(False):
        return None
      buf = self._c.recv(200)
    except Exception:
      return None
    if not hasattr(self, "_tone"):
      self._tone = Tone()
    return None if buf is None else fast_jpeg(buf, width, quality, self._tone)


class Frame:
  """One encoded frame and its number. Immutable: a reader may hold it while the camera moves on."""

  __slots__ = ("seq", "jpeg", "w", "h", "t")

  def __init__(self, seq, jpeg, w, h, t):
    self.seq, self.jpeg, self.w, self.h, self.t = seq, jpeg, w, h, t


class FrameHub:
  """The subscription side of the camera: the newest Frame, and readers that pull it.

  The producer publishes one immutable Frame and wakes the waiters. It never waits for a reader, so a
  slow stream drops to the newest frame instead of holding up the camera or the encode loop. Readers
  pull `latest()` (no wait) or `next(after)` (the caller waits on its own thread), and a reader that
  falls behind jumps straight to the newest frame rather than replaying a backlog. The only shared
  state is one reference and a sequence number swapped under a condition, never I/O or encode work.
  """

  def __init__(self, clock=time.monotonic):
    self._cond = threading.Condition()
    self._frame = None
    self._seq = 0
    self._clock = clock
    self._asked = clock()

  def touch(self):
    """A reader looked this moment: keep the camera awake."""
    with self._cond:
      self._asked = self._clock()

  def idle_s(self):
    with self._cond:
      return self._clock() - self._asked

  def publish(self, jpeg, w, h):
    """The camera's own thread: set the newest frame and wake readers. No I/O and no wait on them."""
    with self._cond:
      self._seq += 1
      self._frame = Frame(self._seq, jpeg, w, h, self._clock())
      self._cond.notify_all()
    return self._seq

  def latest(self):
    """The newest frame, or None. Never waits."""
    with self._cond:
      self._asked = self._clock()
      return self._frame

  def next(self, after=0, timeout=0.0):
    """The first frame newer than `after`, waiting up to timeout; None when none came.

    Only this caller waits. A caller that falls behind is handed the newest frame, never a queue."""
    end = time.monotonic() + max(0.0, timeout)
    with self._cond:
      self._asked = self._clock()
      while self._frame is None or self._frame.seq <= after:
        left = end - time.monotonic()
        if left <= 0:
          return None
        self._cond.wait(left)
      self._asked = self._clock()
      return self._frame


class Grabber:
  """The camera's own loop: encode the newest frame and publish it. Readers subscribe through `hub`.

  Starts on demand, stops itself after IDLE_S with no reader, never raises to a reader."""

  def __init__(self, fps=CAM_FPS, width=CAM_WIDTH, quality=CAM_QUALITY, idle_s=IDLE_S,
               channel=CAM_CHANNEL, source_factory=None, clock=time.monotonic, sleep=time.sleep):
    self.fps, self.width, self.quality, self.idle_s = fps, width, quality, idle_s
    self._source_factory = source_factory or (lambda: VisionSource(channel, width))
    self.clock, self.sleep = clock, sleep
    self.hub = FrameHub(clock)
    self._lock = threading.Lock()
    self._thread = None
    self.err = None
    self.frames = 0

  def start(self) -> bool:
    with self._lock:
      if self._thread is not None and self._thread.is_alive():
        return True
      self._thread = threading.Thread(target=self._run, daemon=True, name="canopy-parkcam")
      self._thread.start()
      return True

  def running(self) -> bool:
    with self._lock:
      return self._thread is not None and self._thread.is_alive()

  def touched(self) -> None:
    """A client read (or asked for) a frame this moment: keep the grabber awake."""
    self.hub.touch()

  def frame(self):
    """(jpeg bytes, w, h) of the newest frame, or None. Starts the grabber on first use."""
    self.hub.touch()
    self.start()
    fr = self.hub.latest()
    return None if fr is None else (fr.jpeg, fr.w, fr.h)

  def once(self, timeout=4.0):
    """One frame for a caller that is not streaming: starts the grabber if it is stopped and waits up
    to timeout for the newest (jpeg bytes, w, h), then None. This is the still picture hudd's GET
    /frame serves, and the call any other canopy code can make for a single look at the road."""
    self.hub.touch()
    self.start()
    fr = self.hub.latest() or self.hub.next(0, timeout)
    return None if fr is None else (fr.jpeg, fr.w, fr.h)

  def _run(self):
    try:
      source = self._source_factory()
    except Exception as e:
      self.err = type(e).__name__
      with self._lock:
        self._thread = None
      return
    try:
      fast = hasattr(source, "recv_jpeg")
      while self.hub.idle_s() <= self.idle_s:
        t0 = self.clock()
        if fast:
          out = source.recv_jpeg(self.width, self.quality)
        else:
          img = source.recv_frame()
          out = None if img is None else encode(img, self.width, self.quality)
        if out is None:
          self.sleep(0.02)
          continue
        self.hub.publish(out[0], out[1], out[2])
        self.frames += 1
        # one frame per 1/fps, however fast the camera runs; the time spent making this one counts toward it
        self.sleep(max(0.0, 1.0 / max(0.5, self.fps) - (self.clock() - t0)))
    finally:
      with self._lock:
        self._thread = None


def grabber(cam=CAM_CHANNEL, width=CAM_WIDTH, quality=CAM_QUALITY, fps=CAM_FPS) -> Grabber:
  """The one grabber per (camera, size, quality, rate) that hudd shares between clients.

  Callers with the defaults share the parking stream; a caller asking for another size or rate gets
  its own, so one consumer's settings never change another's. Each starts on demand and stops itself
  after IDLE_S with no reader.
  """
  key = (str(cam), int(width), int(quality), round(float(fps), 1))
  with _GRAB_LOCK:
    g = _GRAB.get(key)
    if g is None:
      if len(_GRAB) >= MAX_GRABBERS:   # every distinct query made one; forget the ones that are not running
        for k in [k for k, v in _GRAB.items() if not v.running()]:
          del _GRAB[k]
      g = Grabber(fps=fps, width=width, quality=quality, channel=cam)
      _GRAB[key] = g
    return g


# ---- the masks --------------------------------------------------------------------------------

def camera_conf(device_type=None, sensor=None):
  """The narrow road camera's config, from the same table the UI uses. Falls back to tici ar0231."""
  from openpilot.common.transformations.camera import DEVICE_CAMERAS
  conf = DEVICE_CAMERAS.get((str(device_type), str(sensor))) or DEVICE_CAMERAS[("tici", "ar0231")]
  return conf.narrow_road


def projector(rpy_calib=None):
  """The 3x3 the UI draws the model with: view_from_device @ device_from_calib."""
  from openpilot.common.transformations.camera import view_frame_from_device_frame
  from openpilot.common.transformations.orientation import rot_from_euler
  rpy = [0.0, 0.0, 0.0] if rpy_calib is None else [float(v) for v in rpy_calib]
  return view_frame_from_device_frame @ rot_from_euler(rpy)


def project_points(pts, conf, view, lift_z=0.0, keep_off=False):
  """Car-frame points (x forward, y, z) to normalized image points, None where one leaves the frame.

  keep_off keeps a point that is off the frame (a box round a car close enough that its roof is out
  of shot still has its near corners), while a point behind the camera is always None.
  """
  out = []
  k = conf.intrinsics
  for p in pts:
    try:
      q = view @ np.array([float(p[0]), float(p[1]), float(p[2]) + lift_z], dtype=np.float64)
      if abs(q[2]) < 1e-6:
        out.append(None)
        continue
      px, py, pz = k @ q
      if pz <= 1e-6:   # behind the camera: a mirrored streak, not a mask
        out.append(None)
        continue
      x, y = px / pz / conf.width, py / pz / conf.height
    except (TypeError, ValueError, IndexError):
      out.append(None)
      continue
    if not (np.isfinite(x) and np.isfinite(y)) or (not keep_off and (x < -0.2 or x > 1.2 or y < -0.2 or y > 1.2)):
      out.append(None)
      continue
    out.append([round(float(x), 4), round(float(y), 4)])
  return out


def _line(obj, idx):
  """One model line ({x, y, z} lists) to [(x, y, z)] at idx, or []."""
  try:
    xs, ys, zs = np.array(obj.x), np.array(obj.y), np.array(obj.z)
    n = min(len(xs), len(ys), len(zs))
    return [(float(xs[i]), float(ys[i]), float(zs[i])) for i in idx if i < n]
  except (AttributeError, TypeError, IndexError, ValueError):
    return []


def mask_lines(model, conf, view, path_z=0.0):
  """The masks for one "parking_view": path, lanes and edges in normalized image coordinates.

  `conf` is camera_conf(...), `view` is projector(rpyCalib), `path_z` the calibration height the UI
  lifts the path by so it lies on the road. Lane and edge centre lines are drawn as they are. The
  cars the model sees are lead_boxes below: the model gives each one an x and a y, so a box there
  stands where the car is (its size is the one assumption).
  """
  if model is None:
    return None
  return {
    "w": int(conf.width), "h": int(conf.height),
    "path": project_points(_line(model.position, MASK_IDX), conf, view, lift_z=path_z),
    "lanes": [project_points(_line(ln, MASK_IDX), conf, view) for ln in list(getattr(model, "laneLines", []))[:4]],
    "lane_probs": [round(float(p), 2) for p in getattr(model, "laneLineProbs", [])],
    "edges": [project_points(_line(e, MASK_IDX), conf, view) for e in list(getattr(model, "roadEdges", []))[:2]],
    # Dec 2: the same lines as strips with a real width on the road, so they narrow with distance the way
    # paint does: the path as wide as the car, lane lines and road edges a few centimetres
    "rib": {
      "path": ribbon(_line(model.position, MASK_IDX), PATH_HALF_M, conf, view, lift_z=path_z),
      "lanes": [ribbon(_line(ln, MASK_IDX), LANE_HALF_M, conf, view) for ln in list(getattr(model, "laneLines", []))[:4]],
      "edges": [ribbon(_line(e, MASK_IDX), EDGE_HALF_M, conf, view) for e in list(getattr(model, "roadEdges", []))[:2]],
    },
  }


PATH_HALF_M = 0.9    # the comma's own UI draws the plan this wide either side
LANE_HALF_M = 0.06
EDGE_HALF_M = 0.05


def ribbon(pts, half, conf, view, lift_z=0.0):
  """A line as a closed strip half metres either side, normalized image points [x, y, x, y, ...]: the left
  side near to far, then the right side far to near. Only the first unbroken run of points whose both
  sides land in the picture (the nearest model points sit under the camera), [] when under two."""
  left = project_points([(x, y - half, z) for x, y, z in pts], conf, view, lift_z=lift_z)
  right = project_points([(x, y + half, z) for x, y, z in pts], conf, view, lift_z=lift_z)
  run = []
  for a, b in zip(left, right):
    if a is None or b is None:
      if run:
        break
      continue
    run.append((a, b))
  if len(run) < 2:
    return []
  out = []
  for a, _ in run:
    out += [round(a[0], 3), round(a[1], 3)]
  for _, b in reversed(run):
    out += [round(b[0], 3), round(b[1], 3)]
  return out


# ---- the cars the model sees -------------------------------------------------------------------

LEAD_W_M = 1.9     # a car's width, and how tall it stands over the road: the box's one assumption
LEAD_H_M = 1.6
LEAD_PROB = 0.3    # under this the model is not claiming a car: no box


def lead_boxes(leads, conf, view, lift=0.0, prob_min=LEAD_PROB, max_n=3):
  """The model's leads as normalized boxes [x0, y0, x1, y1], nearest first, for the parking view.

  Each lead already carries its own x and y in the car frame, so the box is a projection of that
  position with a car's size around it, not a distance turned into a guess. Model y is
  left-positive and the camera's is right-positive, so it is negated, as the comma's own
  model_renderer does. A lead the model is not at least prob_min sure of is not drawn.
  """
  out = []
  for lead in list(leads or [])[:max_n]:
    try:
      if float(lead.prob) < prob_min:
        continue
      x, y = float(lead.x[0]), -float(lead.y[0])
      pts = [(x, y + dy, 0.0) for dy in (-LEAD_W_M / 2.0, LEAD_W_M / 2.0)]
      pts += [(x, y + dy, -LEAD_H_M) for dy in (-LEAD_W_M / 2.0, LEAD_W_M / 2.0)]   # Dec 2: z is down in this frame, so the roof is -h (it was +h: the box hung under the road)
      got = project_points(pts, conf, view, lift_z=lift, keep_off=True)
      if any(p is None for p in got):
        continue
      xs = [p[0] for p in got]
      ys = [p[1] for p in got]
      out.append([min(xs), min(ys), max(xs), max(ys)])
    except (TypeError, ValueError, IndexError, AttributeError):
      continue   # a lead with no position yet is simply not drawn
  return out


# ---- the bay he is parking in ------------------------------------------------------------------

def bays(path: str | None = None):
  """His own bays (lotcam/bays.py), re-read when the file changes. [] when there is none."""
  path = BAYS_PATH if path is None else path
  try:
    m = os.path.getmtime(path)
  except OSError:
    return []
  if m != _BAYS["mtime"]:
    out = []
    try:
      with open(path) as f:
        d = json.load(f)
      for b in (d.get("bays") or []) if isinstance(d, dict) else ():
        try:
          out.append({"id": str(b["id"]), "lat": float(b["lat"]), "lon": float(b["lon"]),
                      "axis": None if b.get("axis_deg") is None else float(b["axis_deg"])})
        except (KeyError, TypeError, ValueError):
          continue
    except (OSError, ValueError, TypeError, AttributeError):
      out = []
    _BAYS["mtime"], _BAYS["list"] = m, out
  return _BAYS["list"]


def _offsets(lat1: float, lon1: float, lat2: float, lon2: float):
  """East and north meters between two points. Flat ground, which is all a stall needs."""
  north = (lat2 - lat1) * 111132.0
  east = (lon2 - lon1) * 111320.0 * math.cos(math.radians(lat1))
  return east, north


def bay_overlay(lat, lon, bearing, bay_list, conf, view, lift=0.0, half=BAY_HALF_M,
                depth=BAY_DEPTH_M, show_m=BAY_SHOW_M, align_deg=BAY_ALIGN_DEG):
  """The bay he is heading into, as its stop line and two sides in normalized image coordinates.

  The nearest bay ahead within `show_m`, pointing within `align_deg` of his heading. Car frame is
  x forward and y left, as the projection takes it; the lines are lifted onto the road by `lift`,
  the same height the UI lifts the model path by. None when there is no bay, no fix, or the bay is
  behind him: a stall outline drawn from a bearing he no longer has would be a lie.
  """
  if not bay_list or bearing is None or lat is None or lon is None:
    return None
  try:
    b = math.radians(float(bearing))
    fx, fy = math.sin(b), math.cos(b)            # his heading in (east, north)
    lx, ly = -math.cos(b), math.sin(b)           # left of it
    best = None
    for bay in bay_list:
      east, north = _offsets(lat, lon, bay["lat"], bay["lon"])
      x, y = east * fx + north * fy, east * lx + north * ly
      d = math.hypot(east, north)
      if d > show_m or x <= 0.5 or (best is not None and d >= best[0]):
        continue
      if bay["axis"] is not None:
        da = (float(bay["axis"]) - float(bearing) + 180.0) % 360.0 - 180.0
        if abs(da) > align_deg:
          continue
        a = math.radians(da)
        ax, ay = math.cos(a), -math.sin(a)       # the bay's forward in his frame
        ux, uy = -ay, ax                         # its left
      else:
        ax, ay = fx, fy                          # no axis: a bar across his own heading
        ux, uy = lx, ly
      best = (d, bay, (x, y), (ax, ay), (ux, uy))
  except (TypeError, ValueError, KeyError):
    return None
  if best is None:
    return None
  d, bay, (x, y), (ax, ay), (ux, uy) = best
  half = half if bay["axis"] is not None else 1.2

  def at(f, s):
    return (x + f * ax + s * ux, y + f * ay + s * uy, 0.0)

  # the sides are sampled on the way back, so the part that is still on the frame draws even when
  # the near end runs under the bumper and out of view
  steps = [0.0, -depth / 3.0, -2.0 * depth / 3.0, -depth]
  stop = project_points([at(0.0, half), at(0.0, -half)], conf, view, lift_z=lift)
  sides = [project_points([at(f, half) for f in steps], conf, view, lift_z=lift),
           project_points([at(f, -half) for f in steps], conf, view, lift_z=lift)]
  if all(p is None for p in stop) and all(p is None for side in sides for p in side):
    return None
  return {"id": bay["id"], "dist_m": round(d, 1), "stop": stop, "sides": sides}

