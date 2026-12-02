"""The few OpenCV calls canopy's lamp reader uses, in numpy and Pillow (Dec 2).

The comma's Python has no cv2 (neither /usr/bin/python3.12 nor the openpilot venv), so light_probe and light_colour
failed to import there and the lamp colour read never ran. Modules do `try: import cv2 / except ImportError: from
openpilot.sunnypilot.canopy import cvlite as cv2`, so Forge (which has OpenCV and trains the lamp model) and the car
compute the same numbers. tests/test_cvlite.py holds this against real OpenCV where it is installed.

Only what is used: cvtColor (BGR2HSV, HSV2BGR, YUV2BGR_NV12), morphologyEx (MORPH_CLOSE with a square kernel),
connectedComponentsWithStats (8-connected), resize (INTER_CUBIC, INTER_AREA, INTER_LINEAR).
"""
import numpy as np
from PIL import Image

COLOR_BGR2HSV = 40
COLOR_HSV2BGR = 54
COLOR_YUV2BGR_NV12 = 91
MORPH_CLOSE = 3
INTER_LINEAR = 1
INTER_CUBIC = 2
INTER_AREA = 3
CC_STAT_LEFT, CC_STAT_TOP, CC_STAT_WIDTH, CC_STAT_HEIGHT, CC_STAT_AREA = 0, 1, 2, 3, 4


def _bgr2hsv(img):
  """OpenCV's 8-bit BGR to HSV: H in 0..179 (degrees / 2), S and V in 0..255, rounded as OpenCV rounds."""
  f = img.astype(np.float32)
  b, g, r = f[..., 0], f[..., 1], f[..., 2]
  v = np.max(f, axis=-1)
  mn = np.min(f, axis=-1)
  d = v - mn
  s = np.where(v > 0, 255.0 * d / np.maximum(v, 1e-6), 0.0)
  dz = np.maximum(d, 1e-6)
  h = np.where(v == r, 60.0 * (g - b) / dz,
               np.where(v == g, 120.0 + 60.0 * (b - r) / dz, 240.0 + 60.0 * (r - g) / dz))
  h = np.where(d == 0, 0.0, h)
  h = np.where(h < 0, h + 360.0, h)
  out = np.empty(img.shape, dtype=np.uint8)
  out[..., 0] = np.clip(np.rint(h / 2.0), 0, 180).astype(np.uint8) % 180
  out[..., 1] = np.clip(np.rint(s), 0, 255).astype(np.uint8)
  out[..., 2] = v.astype(np.uint8)
  return out


def _hsv2bgr(hsv):
  h = hsv[..., 0].astype(np.float32) * 2.0
  s = hsv[..., 1].astype(np.float32) / 255.0
  v = hsv[..., 2].astype(np.float32)
  c = v * s
  hp = (h / 60.0) % 6.0
  x = c * (1 - np.abs(hp % 2 - 1))
  z = np.zeros_like(c)
  i = np.floor(hp).astype(np.int32)
  r = np.choose(i, [c, x, z, z, x, c], mode="clip")
  g = np.choose(i, [x, c, c, x, z, z], mode="clip")
  bl = np.choose(i, [z, z, x, c, c, x], mode="clip")
  m = v - c
  out = np.stack([bl + m, g + m, r + m], axis=-1)
  return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _nv12_to_bgr(nv12):
  """A (h * 3 / 2, w) NV12 plane stack to BGR (BT.601 limited range, as OpenCV's YUV2BGR_NV12)."""
  hh = nv12.shape[0] * 2 // 3
  w = nv12.shape[1]
  y = nv12[:hh].astype(np.float32)
  uv = nv12[hh:hh + hh // 2].reshape(hh // 2, w // 2, 2).astype(np.float32)
  u = np.repeat(np.repeat(uv[..., 0], 2, axis=0), 2, axis=1)[:hh, :w] - 128.0
  v = np.repeat(np.repeat(uv[..., 1], 2, axis=0), 2, axis=1)[:hh, :w] - 128.0
  yy = (y - 16.0) * 1.164
  bgr = np.stack([yy + 2.018 * u, yy - 0.391 * u - 0.813 * v, yy + 1.596 * v], axis=-1)
  return np.clip(np.rint(bgr), 0, 255).astype(np.uint8)


def cvtColor(img, code):
  if code == COLOR_BGR2HSV:
    return _bgr2hsv(img)
  if code == COLOR_HSV2BGR:
    return _hsv2bgr(img)
  if code == COLOR_YUV2BGR_NV12:
    return _nv12_to_bgr(img)
  raise ValueError("cvlite: unsupported colour code %r" % (code,))


def _shift_reduce(a, k, fn):
  """A k x k max (dilate) or min (erode) over a 2-D array, borders replicated."""
  r = k // 2
  p = np.pad(a, r, mode="edge")
  out = None
  for dy in range(k):
    for dx in range(k):
      win = p[dy:dy + a.shape[0], dx:dx + a.shape[1]]
      out = win.copy() if out is None else fn(out, win)
  return out


def morphologyEx(mask, op, kernel):
  if op != MORPH_CLOSE:
    raise ValueError("cvlite: only MORPH_CLOSE")
  k = int(np.asarray(kernel).shape[0])
  dil = _shift_reduce(mask, k, np.maximum)
  return _shift_reduce(dil, k, np.minimum)


def connectedComponentsWithStats(mask, connectivity=8):
  """(n, labels, stats, centroids) as OpenCV gives them, label 0 the background; 8-connected.

  Labels by union-find over the set pixels only (a lamp mask is sparse), numbered in raster order of each
  component's first pixel, as OpenCV numbers them."""
  m = np.asarray(mask) != 0
  H, W = m.shape
  ys, xs = np.nonzero(m)
  n = len(ys)
  labels = np.zeros((H, W), dtype=np.int32)
  if n == 0:
    return 1, labels, np.array([[0, 0, W, H, H * W]], dtype=np.int32), np.array([[W / 2.0, H / 2.0]])
  idx = -np.ones((H, W), dtype=np.int64)
  idx[ys, xs] = np.arange(n)
  parent = np.arange(n)

  def find(a):
    while parent[a] != a:
      parent[a] = parent[parent[a]]
      a = parent[a]
    return a

  # merge each pixel with its already-visited neighbours (left, up-left, up, up-right)
  for dy, dx in ((0, -1), (-1, -1), (-1, 0), (-1, 1)):
    ny, nx = ys + dy, xs + dx
    ok = (ny >= 0) & (nx >= 0) & (nx < W)
    a = np.nonzero(ok)[0]
    b = idx[ny[ok], nx[ok]]
    keep = b >= 0
    for i, j in zip(a[keep].tolist(), b[keep].tolist()):
      ri, rj = find(i), find(j)
      if ri != rj:
        if ri < rj:
          parent[rj] = ri
        else:
          parent[ri] = rj
  roots = np.array([find(i) for i in range(n)])
  order = {}
  for r in roots.tolist():   # raster order: pixels are already sorted by (y, x)
    if r not in order:
      order[r] = len(order) + 1
  lab = np.array([order[r] for r in roots.tolist()], dtype=np.int32)
  labels[ys, xs] = lab
  k = len(order) + 1
  stats = np.zeros((k, 5), dtype=np.int32)
  cents = np.zeros((k, 2), dtype=np.float64)
  bg = H * W - n
  stats[0] = [0, 0, W, H, bg]
  for c in range(1, k):
    sel = lab == c
    cy, cx = ys[sel], xs[sel]
    x0, y0 = int(cx.min()), int(cy.min())
    stats[c] = [x0, y0, int(cx.max()) - x0 + 1, int(cy.max()) - y0 + 1, int(sel.sum())]
    cents[c] = [float(cx.mean()), float(cy.mean())]
  return k, labels, stats, cents


def resize(img, size, interpolation=INTER_LINEAR):
  w, h = int(size[0]), int(size[1])
  rs = {INTER_CUBIC: Image.BICUBIC, INTER_AREA: Image.BOX, INTER_LINEAR: Image.BILINEAR}.get(interpolation, Image.BILINEAR)
  a = np.asarray(img)
  if a.ndim == 3 and a.shape[2] == 3:
    return np.asarray(Image.fromarray(a[..., ::-1]).resize((w, h), rs))[..., ::-1].copy()
  return np.asarray(Image.fromarray(a).resize((w, h), rs))
