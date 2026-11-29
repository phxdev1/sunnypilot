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

import cv2
import numpy as np

from openpilot.sunnypilot.canopy import light_colour
from openpilot.sunnypilot.canopy import light_log
from openpilot.sunnypilot.canopy import signal_color

LAMP_HZ = 4.0           # 4 is plenty; a light does not change faster than a vote needs
MAX_M = 120.0           # only the light we are approaching is worth a crop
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
        lamp = _pick(lamp_candidates(img_bgr))
        if lamp is None:
            return None
        crop = _crop(img_bgr, lamp["box"])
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
        closed = self.log.add(ev, mph, (sig or {}).get("state"), now)
        if isinstance(closed, dict) and closed.get("rows"):
          light_log.append(light_log.label(closed), self.log_path)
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


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
