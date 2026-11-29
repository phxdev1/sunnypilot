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
import threading
import time

import cv2
import numpy as np

CAM_CHANNEL = "cameraRoad"
CAM_FPS = 5.0          # parking is slow, and the head unit is on the car's LTE
CAM_WIDTH = 640        # long side before encoding: about 25 KB a frame at quality 70
CAM_QUALITY = 70
IDLE_S = 20.0          # with no client for this long, the grabber stops and encodes nothing

# The model's path points are dense near the car; the masks keep every other one past the first few.
MASK_IDX = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 23, 26, 29, 32]

_GRAB = {}
_GRAB_LOCK = threading.Lock()


def bgr(buf):
  """A vision buffer to BGR. The comma's camera buffers are NV12; anything else is left alone."""
  try:
    w, h, stride = int(buf.width), int(buf.height), int(buf.stride)
    raw = np.frombuffer(buf.buf, dtype=np.uint8)
    if raw.size < stride * h + stride * (h // 2):
      return None
    y = raw[:stride * h].reshape(h, stride)[:, :w]
    uv = raw[stride * h:stride * h + stride * (h // 2)].reshape(h // 2, stride)[:, :w]
    return cv2.cvtColor(np.vstack([y, uv]), cv2.COLOR_YUV2BGR_NV12)
  except Exception:
    return None


def encode(img, width=CAM_WIDTH, quality=CAM_QUALITY):
  """One frame as (jpeg bytes, w, h), long side down to width. None on a frame it cannot encode."""
  if img is None or getattr(img, "size", 0) == 0:
    return None
  h, w = img.shape[:2]
  if w > width:
    img = cv2.resize(img, (width, max(1, int(round(h * width / float(w))))), interpolation=cv2.INTER_AREA)
  ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
  if not ok:
    return None
  return buf.tobytes(), int(img.shape[1]), int(img.shape[0])


class VisionSource:
  """The road camera as frames. recv_frame() is the whole interface."""

  def __init__(self, channel=CAM_CHANNEL):
    from openpilot.cereal import messaging
    self._c = messaging.VisionIpcClient(channel, messaging.VisionIpcConfig.DEFAULT)
    self._buf = messaging.VisionBuf()

  def recv_frame(self):
    try:
      if not self._c.recv(buf=self._buf):
        return None
    except Exception:
      return None
    return bgr(self._buf)


class Grabber:
  """The newest road camera frame as JPEG. Starts on demand, stops itself, never raises to a reader."""

  def __init__(self, fps=CAM_FPS, width=CAM_WIDTH, quality=CAM_QUALITY, idle_s=IDLE_S,
               source_factory=VisionSource, clock=time.monotonic, sleep=time.sleep):
    self.fps, self.width, self.quality, self.idle_s = fps, width, quality, idle_s
    self._source_factory, self.clock, self.sleep = source_factory, clock, sleep
    self._lock = threading.Lock()
    self._jpeg = None
    self._size = None
    self._asked = 0.0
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

  def touched(self) -> None:
    """A client read (or asked for) a frame this moment: keep the grabber awake."""
    self._asked = self.clock()

  def frame(self):
    """(jpeg bytes, w, h) of the newest frame, or None. Starts the grabber on first use."""
    self.touched()
    self.start()
    with self._lock:
      return None if self._jpeg is None else (self._jpeg, self._size[0], self._size[1])

  def _run(self):
    try:
      source = self._source_factory()
    except Exception as e:
      self.err = type(e).__name__
      with self._lock:
        self._thread = None
      return
    try:
      while self.clock() - self._asked <= self.idle_s:
        img = source.recv_frame()
        if img is None:
          self.sleep(0.02)
          continue
        out = encode(img, self.width, self.quality)
        if out is None:
          continue
        with self._lock:
          self._jpeg, self._size = out[0], (out[1], out[2])
        self.frames += 1
        # one frame per 1/fps, however fast the camera runs
        self.sleep(max(0.0, 1.0 / max(0.5, self.fps) - 0.005))
    finally:
      with self._lock:
        self._thread = None


def grabber() -> Grabber:
  """The one grabber hudd shares between clients."""
  with _GRAB_LOCK:
    if "g" not in _GRAB:
      _GRAB["g"] = Grabber()
    return _GRAB["g"]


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


def project_points(pts, conf, view, lift_z=0.0):
  """Car-frame points (x forward, y, z) to normalized image points, None where one leaves the frame."""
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
    if not (np.isfinite(x) and np.isfinite(y)) or x < -0.2 or x > 1.2 or y < -0.2 or y > 1.2:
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
  lifts the path by so it lies on the road. Lane and edge centre lines are drawn as they are. Cars
  ahead are not: the model's lead is a distance, and a box round it would be a guess.
  """
  if model is None:
    return None
  return {
    "w": int(conf.width), "h": int(conf.height),
    "path": project_points(_line(model.position, MASK_IDX), conf, view, lift_z=path_z),
    "lanes": [project_points(_line(ln, MASK_IDX), conf, view) for ln in list(getattr(model, "laneLines", []))[:4]],
    "lane_probs": [round(float(p), 2) for p in getattr(model, "laneLineProbs", [])],
    "edges": [project_points(_line(e, MASK_IDX), conf, view) for e in list(getattr(model, "roadEdges", []))[:2]],
  }
