"""Traffic light colour from the road camera: find the lit lamp, read it, publish it.

This is the producer the colour read never had. signal_read.py can only infer red from what the plan
does at the line; light_colour.py can read a colour but had no frames. Here the two meet:

  wide road frame -> lit lamp blobs -> crop -> eleven-number model -> vote over frames
  -> signal_color.write (shm for the car, bus topic for Forge and the map)

No detector and no calibration. A lamp is found by its own light (bright, saturated pixels in a red,
amber or green band), which is what made the offline read correct on drive 3: choosing the biggest
detection instead read the back of a head facing away and said "off" through a whole approach.

Display only, and cheap: one blob pass per frame at LAMP_HZ, and it does nothing at all unless a
mapped signal is ahead. A confident wrong green is the dangerous direction, so the vote needs k of n
frames and a colour below MIN_CONF publishes unknown, which leaves the plan read in charge.
"""
import os
import time

try:
  import cv2
except ImportError:   # the comma has no OpenCV: the same calls in numpy and Pillow (cvlite.py)
  from openpilot.sunnypilot.canopy import cvlite as cv2
import numpy as np

from openpilot.sunnypilot.canopy import light_colour
from openpilot.sunnypilot.canopy import light_log
from openpilot.sunnypilot.canopy import signal_color

LAMP_HZ = 4.0           # 4 is plenty; a light does not change faster than a vote needs
if getattr(cv2, "__name__", "").endswith("cvlite"):
  LAMP_HZ = 2.0         # Dec 2: on the comma a read costs about 140 ms without OpenCV (hudd runs at nice 10): 2 a second
MAX_M = 120.0           # only the light we are approaching is worth a crop
TRACK_IDLE_S = 8.0      # no read for this long and the light is behind us: its track is closed and logged
MIN_BLOB_PX = 4         # narrower than this the colour has no room to survive
MIN_AREA_FRAC = 2.5e-5  # a lamp is a small part of a road frame, even up close
HUE_BANDS = ((0, 12), (160, 180), (12, 35), (35, 95))


def _bands(h, s, v):
    """The lit-pixel mask: saturated, bright, and in a red, amber or green band."""
    sat = (s >= 110) & (v >= 130)
    lamp = np.zeros_like(sat, dtype=bool)
    for lo, hi in HUE_BANDS:
        lamp |= (h >= lo) & (h < hi)
    return lamp & sat


def lamp_candidates(img_bgr, min_area_frac=MIN_AREA_FRAC):
    """Lamp-shaped blobs, biggest first: [{box, area, lit, w, h}]. One lamp, not a whole head."""
    if img_bgr is None or img_bgr.size == 0:
        return []
    H, W = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask = _bands(hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]).astype(np.uint8)
    if mask.sum() < MIN_BLOB_PX:
        return []
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _lab, stats, _c = cv2.connectedComponentsWithStats(mask, 8)
    area_min = max(MIN_BLOB_PX, int(min_area_frac * W * H))
    out = []
    for i in range(1, n):
        x, y, w, h, area = [int(t) for t in stats[i]]
        if area < area_min or w < MIN_BLOB_PX or h < MIN_BLOB_PX:
            continue
        aspect = w / float(h)
        if not (0.35 <= aspect <= 2.6):
            continue
        out.append({"box": (x, y, x + w, y + h), "area": area, "w": w, "h": h,
                    "lit": round(area / float(max(1, w * h)), 3),
                    "y_frac": round(y / float(H), 3),
                    "cx_frac": round((x + w / 2.0) / float(W), 3)})
    out.sort(key=lambda c: c["area"], reverse=True)
    return out


def _crop(img, box, pad=0.9):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    mx, my = int(w * pad), int(h * pad)
    H, W = img.shape[:2]
    x1, y1 = max(0, x1 - mx), max(0, y1 - my)
    x2, y2 = min(W, x2 + mx), min(H, y2 + my)
    return img[y1:y2, x1:x2]


def _pick(cands):
    """The lamp to read: the biggest lit blob in the upper half and near the middle of the frame.

    A light we are approaching sits above the horizon on the road ahead, so the upper half and the
    centre third are the only ones that can be it. Ties go to the bigger blob."""
    best, score = None, -1.0
    for c in cands:
        if c["y_frac"] > 0.62:
            continue
        central = 1.0 - min(1.0, abs(c["cx_frac"] - 0.5) / 0.34)
        s = central * c["area"] ** 0.5 * (0.4 + c["lit"])
        if s > score:
            score, best = s, c
    return best


ROI_X = (0.16, 0.84)    # where _pick can choose a lamp: the centre band...
ROI_Y = (0.0, 0.62)     # ...above y_frac 0.62
ROI_STEP = 2            # blobs are found at half size; the colour is read at full size


def lamp_mask(img_bgr):
    """The lit-pixel mask _bands gives, in integer maths and with the hue worked out only where a pixel is already
    bright and saturated enough (a few hundred pixels, not the frame): what made the car's pass 100x cheaper."""
    f = img_bgr.astype(np.int32)   # int32: (v - min) * 255 passes int16's range
    v = f.max(axis=-1)
    mn = f.min(axis=-1)
    cand = (v >= 130) & ((v - mn) * 255 >= 110 * v)
    ys, xs = np.nonzero(cand)
    if len(ys) == 0:
        return cand
    px = f[ys, xs].astype(np.float32)
    b, g, r = px[:, 0], px[:, 1], px[:, 2]
    vv = px.max(axis=1)
    d = np.maximum(vv - px.min(axis=1), 1e-6)
    h = np.where(vv == r, 60.0 * (g - b) / d, np.where(vv == g, 120.0 + 60.0 * (b - r) / d, 240.0 + 60.0 * (r - g) / d))
    h = np.rint(np.where(h < 0, h + 360.0, h) / 2.0) % 180
    keep = np.zeros(len(h), dtype=bool)
    for lo, hi in HUE_BANDS:
        keep |= (h >= lo) & (h < hi)
    out = np.zeros_like(cand)
    out[ys[keep], xs[keep]] = True
    return out


class Nv12:
    """Dec 2: one camera buffer, read only where it is needed. The full-frame NV12 to BGR to HSV pass took about 930 ms on
    the comma (no OpenCV there); finding blobs on a half-size region of interest and converting only the lamp's crop at
    full size brings a read to tens of ms."""

    def __init__(self, raw, w, h, stride, uv_off):
        self.raw, self.w, self.h, self.stride, self.uv_off = raw, w, h, stride, uv_off

    @classmethod
    def of(cls, buf):
        try:
            w, h, stride = int(buf.width), int(buf.height), int(buf.stride)
            data = getattr(buf, "data", None)
            raw = np.frombuffer(data if data is not None else buf.buf, dtype=np.uint8)
            uv_off = int(getattr(buf, "uv_offset", 0) or stride * h)
            if raw.size < uv_off + stride * (h // 2):
                return None
            return cls(raw, w, h, stride, uv_off)
        except Exception:
            return None

    def bgr(self, x0, y0, x1, y1, step=1):
        """BGR for the region [x0, x1) x [y0, y1), every step-th pixel (even coordinates keep the chroma aligned)."""
        x0, y0 = max(0, x0 - x0 % 2), max(0, y0 - y0 % 2)
        x1, y1 = min(self.w, x1), min(self.h, y1)
        if x1 <= x0 or y1 <= y0:
            return None
        Y = self.raw[:self.stride * self.h].reshape(self.h, self.stride)[y0:y1:step, x0:x1:step].astype(np.float32)
        UV = self.raw[self.uv_off:self.uv_off + self.stride * (self.h // 2)].reshape(self.h // 2, self.stride)
        uvr = UV[y0 // 2:(y1 + 1) // 2, x0 - x0 % 2:x1 + (x1 % 2)].reshape(-1, (x1 + (x1 % 2) - x0) // 2, 2)
        u = np.repeat(np.repeat(uvr[..., 0], 2, axis=0), 2, axis=1)[::step, ::step][:Y.shape[0], :Y.shape[1]].astype(np.float32) - 128.0
        v = np.repeat(np.repeat(uvr[..., 1], 2, axis=0), 2, axis=1)[::step, ::step][:Y.shape[0], :Y.shape[1]].astype(np.float32) - 128.0
        yy = (Y - 16.0) * 1.164
        return np.clip(np.rint(np.stack([yy + 2.018 * u, yy - 0.391 * u - 0.813 * v, yy + 1.596 * v], axis=-1)), 0, 255).astype(np.uint8)

    def candidates(self, min_area_frac=MIN_AREA_FRAC):
        """lamp_candidates' answer, in full-frame coordinates, from a half-size pass over the region _pick can choose from."""
        rx0, rx1 = int(ROI_X[0] * self.w), int(ROI_X[1] * self.w)
        ry0, ry1 = int(ROI_Y[0] * self.h), int(ROI_Y[1] * self.h)
        small = self.bgr(rx0, ry0, rx1, ry1, ROI_STEP)
        if small is None:
            return []
        rx0, ry0 = rx0 - rx0 % 2, ry0 - ry0 % 2
        mask = lamp_mask(small).astype(np.uint8)
        if mask.sum() < 2:
            return []
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, _lab, stats, _c = cv2.connectedComponentsWithStats(mask, 8)
        area_min = max(MIN_BLOB_PX, int(min_area_frac * self.w * self.h))
        out = []
        k = ROI_STEP
        for i in range(1, n):
            x, y, w, h, area = [int(t) for t in stats[i]]
            x, y, w, h, area = rx0 + x * k, ry0 + y * k, w * k, h * k, area * k * k
            if area < area_min or w < MIN_BLOB_PX or h < MIN_BLOB_PX:
                continue
            aspect = w / float(h)
            if not (0.35 <= aspect <= 2.6):
                continue
            out.append({"box": (x, y, x + w, y + h), "area": area, "w": w, "h": h,
                        "lit": round(area / float(max(1, w * h)), 3),
                        "y_frac": round(y / float(self.h), 3),
                        "cx_frac": round((x + w / 2.0) / float(self.w), 3)})
        out.sort(key=lambda c: c["area"], reverse=True)
        return out

    def crop_bgr(self, box, pad=0.9):
        x1, y1, x2, y2 = box
        mx, my = int((x2 - x1) * pad), int((y2 - y1) * pad)
        return self.bgr(x1 - mx, y1 - my, x2 + mx, y2 + my, 1)


class Probe:
    """Holds the vote and the throttle. feed() is the whole interface; nothing else has state."""

    def __init__(self, path=None, model=None, publish=True, hz=LAMP_HZ, clock=time.monotonic,
                 log_path=None):
        self.path = path      # the shm event file
        self.model = model    # the lamp weights; None means light_colour's default
        self.publish = publish
        self.dt = 1.0 / max(0.5, hz)
        self.clock = clock
        self.vote = light_colour.Vote()
        self.log = light_log.Tracker()
        self.log_path = log_path
        self.last = 0.0
        self.event = None
        self.seen = 0
        self.reads = 0

    def due(self, sig, now=None):
        """Whether a frame would be read now (a mapped light ahead within MAX_M, and LAMP_HZ allows it)."""
        now = self.clock() if now is None else now
        m = (sig or {}).get("m")
        return m is not None and m <= MAX_M and now - self.last >= self.dt

    def idle(self, now=None):
        """Dec 2: no light in reach: a track left open this long is over (the car went through or turned off), so it is
        closed and logged now instead of waiting for the next light."""
        now = self.clock() if now is None else now
        if self.log.rows and now - getattr(self, "_last_read", now) > TRACK_IDLE_S:
            self._log(self.log.close(now))
            self.log._reset(None)

    def _log(self, closed):
        if isinstance(closed, dict) and closed.get("rows"):
            light_log.append(light_log.label(closed), self.log_path)

    def feed(self, img_bgr, sig, mph=None, now=None):
        """One frame. `sig` is the read for the mapped signal ahead ({m, lat, lon}) or None.

        Returns the event it published, or None when this frame said nothing (no signal ahead, no
        lamp in view, or too soon after the last pass)."""
        now = self.clock() if now is None else now
        if sig is None:
            return None
        m = sig.get("m")
        if m is None or m > MAX_M:
            return None
        if now - self.last < self.dt:
            return None
        self.last = now
        self.seen += 1
        if isinstance(img_bgr, Nv12):   # Dec 2: the car's path: blobs found on a half-size ROI, the crop cut at full size
            lamp = _pick(img_bgr.candidates())
            if lamp is None:
                return None
            crop = img_bgr.crop_bgr(lamp["box"])
        else:
            lamp = _pick(lamp_candidates(img_bgr))
            if lamp is None:
                return None
            crop = _crop(img_bgr, lamp["box"])
        if crop is None or crop.size == 0:
            return None
        state, conf = light_colour.classify(crop, self.model)
        feats = light_colour.features(crop, self.model)
        self.reads += 1
        voted = self.vote.add(state)
        # publish the vote, not the frame: one confident frame is not a reading
        ev = {"state": voted, "conf": conf if voted == state else 0.0,
              "m": m, "lat": sig.get("lat"), "lon": sig.get("lon"),
              "box": lamp["box"], "src": "colour", "f": feats}
        if self.publish:
            signal_color.write(ev["state"], ev["conf"], ev["m"], ev["lat"], ev["lon"], path=self.path)
        self.event = ev
        # keep the settled read, and the ones before it, labelled later by what the car does at the light
        # Dec 2: add() returns the read row; a track it closed (the car moved on to the next light) is on self.log.first
        self.log.add(ev, mph, (sig or {}).get("state"), now)
        self._last_read = now
        closed = getattr(self.log, "first", None)
        self.log.first = None
        self._log(closed)
        return ev


def main(argv=None):  # pragma: no cover - runs on the car
    """The daemon: wide road camera in, one shm event out, forever. Stops cleanly on SIGTERM."""
    import argparse

    from openpilot.cereal import messaging
    from cereal import log

    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="cameraWideRoad")
    ap.add_argument("--once", action="store_true", help="one frame then exit (a smoke test)")
    a = ap.parse_args(argv)

    from openpilot.sunnypilot.canopy import signal_read

    sm = messaging.SubMaster(["wideRoadCameraState", "modelV2", "carState", "gpsLocationExternal", "extrinsicsCalibration"])
    probe = Probe()
    reader = signal_read.signal_reader()
    vipc = messaging.VisionIpcClient(a.channel, messaging.VisionIpcConfig.DEFAULT)
    buf = messaging.VisionBuf()
    while True:
        sm.update(100)
        if not sm.updated["wideRoadCameraState"]:
            continue
        if not vipc.recv(buf=buf):
            continue
        img = _bgr(buf)
        if img is None:
            continue
        g = sm["gpsLocationExternal"] if sm.recv_frame["gpsLocationExternal"] > 0 else None
        cs = sm["carState"]
        md = sm["modelV2"]
        sig = None
        if g is not None and g.hasFix:
            xs = list(md.position.x)[:19]
            sig = reader.update(g.latitude, g.longitude, g.bearingDeg, cs.vEgo, xs, list(md.position.z)[:19])
        probe.feed(img, sig)
        if a.once:
            return 0
    return 0


def _bgr(buf):  # pragma: no cover - device only
  """A vision buffer to BGR. The comma's camera buffers are NV12 with the luma padded to an aligned height (uv_offset),
  served by msgq as .data (Dec 2: this read .buf and the plane after stride * h, and got neither)."""
  try:
    w, h, stride = int(buf.width), int(buf.height), int(buf.stride)
    data = getattr(buf, "data", None)
    raw = np.frombuffer(data if data is not None else buf.buf, dtype=np.uint8)
    uv_off = int(getattr(buf, "uv_offset", 0) or stride * h)
    if raw.size < uv_off + stride * (h // 2):
      return None
    y = raw[:stride * h].reshape(h, stride)[:, :w]
    uv = raw[uv_off:uv_off + stride * (h // 2)].reshape(h // 2, stride)[:, :w]
    return cv2.cvtColor(np.ascontiguousarray(np.vstack([y, uv])), cv2.COLOR_YUV2BGR_NV12)
  except Exception:
    return None


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
