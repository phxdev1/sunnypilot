import numpy as np
import pytest

from openpilot.sunnypilot.canopy import cvlite as L

cv2 = pytest.importorskip("cv2")


def test_hsv_matches_opencv_within_one_step():
  img = np.random.default_rng(1).integers(0, 256, (120, 160, 3), dtype=np.uint8)
  a, b = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(int), L.cvtColor(img, L.COLOR_BGR2HSV).astype(int)
  dh = np.minimum(np.abs(a[..., 0] - b[..., 0]), 180 - np.abs(a[..., 0] - b[..., 0]))
  assert dh.max() <= 1 and np.abs(a[..., 1] - b[..., 1]).max() <= 1 and np.abs(a[..., 2] - b[..., 2]).max() == 0


def test_close_and_components_match_opencv():
  m = (np.random.default_rng(2).random((90, 120)) > 0.85).astype(np.uint8)
  ca, cb = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), L.morphologyEx(m, L.MORPH_CLOSE, np.ones((3, 3), np.uint8))
  assert np.array_equal(ca, cb)
  na, _, sa, _ = cv2.connectedComponentsWithStats(ca, 8)
  nb, _, sb, _ = L.connectedComponentsWithStats(cb, 8)
  assert na == nb and sorted(map(tuple, sa[1:].tolist())) == sorted(map(tuple, sb[1:].tolist()))


def test_nv12_matches_opencv():
  yuv = np.random.default_rng(3).integers(16, 240, (90, 120), dtype=np.uint8)
  assert np.abs(cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12).astype(int) - L.cvtColor(yuv, L.COLOR_YUV2BGR_NV12).astype(int)).max() <= 1
