"""Read a traffic light's colour from one lamp crop.

signal_read.py infers colour from what the plan does at a mapped signal: strong for red,
and blind to green until the plan opens past the line. This fills that gap with eleven
numbers, a linear map and an argmax, so it needs no framework on the comma.

The weights are a json staged like a head (/data/canopy/light_model.json). If the file is
missing or unreadable this returns unknown and the plan read keeps the cabin, which is the
same behaviour as before the module existed.

Keep colour_features in step with alpr/src/light_read.py and train_lights.py. A changed
feature order here without retraining there is a silent wrong answer, so the model json
carries "prep" and this file validates the vector length against it.
"""
import json
import os

try:
  import cv2
except ImportError:   # the comma has no OpenCV: the same calls in numpy and Pillow (cvlite.py)
  from openpilot.sunnypilot.canopy import cvlite as cv2
import numpy as np

MODEL_PATH = os.environ.get("CANOPY_LIGHT_MODEL", "/data/canopy/light_model.json")
SIZE = 64
STATES = ("red", "yellow", "green", "off", "unclear")
_model = {"mtime": None, "data": None}


def _prep_blob(img, pad=0.6):
  hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
  mask = ((hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 120)).astype(np.uint8)
  if mask.sum() < 12:
    return img
  mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
  n, _lab, stats, _cent = cv2.connectedComponentsWithStats(mask, 8)
  if n <= 1:
    return img
  i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
  x, y, w, h = stats[i, :4]
  if w * h < 12:
    return img
  side = max(w, h) * (1.0 + 2.0 * pad)
  cx, cy = x + w / 2.0, y + h / 2.0
  x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
  x1, y1 = int(round(cx + side / 2)), int(round(cy + side / 2))
  crop = img[max(0, y0):min(img.shape[0], y1), max(0, x0):min(img.shape[1], x1)]
  if crop.size == 0:
    return img
  return cv2.resize(crop, (SIZE * 2, SIZE * 2), interpolation=cv2.INTER_CUBIC)


def _prep_sat(img, gain=1.7):
  hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
  hsv[:, :, 1] = np.clip(hsv[:, :, 1].astype(np.float32) * gain, 0, 255).astype(np.uint8)
  return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


PREPS = {"none": lambda im: im, "sat": _prep_sat, "blob": _prep_blob,
         "blob+sat": lambda im: _prep_sat(_prep_blob(im))}


def colour_features(img_bgr):
  """Eleven numbers: colour share, brightness, local peak, and the colour of the lit pixels."""
  hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
  h, s, v = hsv[:, :, 0].astype(np.int16), hsv[:, :, 1], hsv[:, :, 2]
  sat = s >= 60
  bright = v >= 60
  red = (((h <= 10) | (h >= 165)) & sat & bright).astype(np.float32)
  amber = ((h > 10) & (h <= 35) & sat & bright).astype(np.float32)
  green = ((h > 35) & (h <= 95) & sat & bright).astype(np.float32)

  def peak(mask):
    return float(cv2.resize(mask, (4, 4), interpolation=cv2.INTER_AREA).max())

  lit = (s >= 80) & (v >= 120)
  lit_n = float(lit.sum()) or 1.0
  return np.array([red.mean(), amber.mean(), green.mean(),
                   float(v.mean()) / 255.0, float(v.max()) / 255.0,
                   peak(red), peak(amber), peak(green),
                   float(red[lit].sum()) / lit_n,
                   float(amber[lit].sum()) / lit_n,
                   float(green[lit].sum()) / lit_n], np.float32)


def model(path=None):
  """The weights, cached by mtime so a staged update is picked up without a restart."""
  p = path or MODEL_PATH
  try:
    st = os.stat(p)
  except OSError:
    return None
  key = (st.st_mtime_ns, st.st_size)
  if key != _model["mtime"]:
    _model["mtime"] = key
    try:
      with open(p) as f:
        d = json.load(f)
      _model["data"] = d if isinstance(d, dict) and len(d.get("mu") or []) == 11 else None
    except (OSError, ValueError):
      _model["data"] = None
  return _model["data"]


def features(img_bgr, path=None):
  """The eleven numbers the model would see for this crop, in its own preprocessing. Logged with every
  published read (light_log.py) so a retrain needs no pixels, only the numbers and the outcome."""
  m = model(path)
  prep = PREPS.get((m or {}).get("prep") or "none", PREPS["none"])
  if img_bgr is None or getattr(img_bgr, "size", 0) == 0:
    return []
  return [float(x) for x in colour_features(prep(img_bgr))]


def classify(img_bgr, path=None):
  """(state, confidence). "unknown" whenever the model is absent or the crop is unusable."""
  m = model(path)
  if m is None or img_bgr is None or getattr(img_bgr, "size", 0) == 0:
    return "unknown", 0.0
  prep = PREPS.get(m.get("prep") or "none", PREPS["none"])
  x = colour_features(prep(img_bgr))
  z = np.append((x - np.array(m["mu"], np.float32)) / np.array(m["sd"], np.float32), 1.0)
  logits = np.array(m["W"], np.float32).T @ z
  logits = logits - logits.max()
  p = np.exp(logits) / np.exp(logits).sum()
  i = int(np.argmax(p))
  return m["states"][i], float(p[i])


class Vote:
  """A state must show up k times in the last n crops before it counts.

  One frame is not a reading. At 2 Hz on a stopped approach this costs a second, and it
  removes the single-frame flicker that would otherwise paint a green dot on a red light.
  """

  def __init__(self, n=3, k=2):
    self.n, self.k = n, k
    self.hist = []
    self.state = "unknown"

  def add(self, state):
    self.hist.append(state)
    self.hist = self.hist[-self.n:]
    counts = {}
    for s in self.hist:
      counts[s] = counts.get(s, 0) + 1
    best = max(counts, key=lambda s: (counts[s], s != "unknown"))
    if counts[best] >= self.k:
      self.state = best
    return self.state
