"""light_probe: finding the lit lamp in a road frame and publishing the colour read."""
import json
import os

import numpy as np
import pytest

from openpilot.sunnypilot.canopy import light_probe, signal_color

# the trained lamp weights live off the car too (the alpr trainer writes them); the car stages its own copy
MODEL = os.environ.get("CANOPY_LIGHT_MODEL", "/opt/leaf-can/alpr/out/light_model.json")
needs_model = pytest.mark.skipif(not os.path.isfile(MODEL), reason="no lamp weights on this box")


def frame(w=520, h=330, blob=None, colour=(0, 0, 255), r=6):
    """A dark road frame with one round lamp blob painted at (x, y), BGR."""
    img = np.full((h, w, 3), 26, np.uint8)
    img[int(h * 0.72):] = 46  # road
    if blob:
        x, y = blob
        yy, xx = np.ogrid[:h, :w]
        m = (xx - x) ** 2 + (yy - y) ** 2 <= r * r
        img[m] = colour
    return img


def test_a_lit_lamp_is_found_and_a_dark_frame_is_not():
    cands = light_probe.lamp_candidates(frame(blob=(260, 120)))
    assert cands and cands[0]["w"] >= 4
    assert light_probe.lamp_candidates(frame()) == []


def test_the_lamp_we_are_approaching_wins_over_one_low_in_the_frame():
    img = frame()
    low = frame(blob=(60, 300), r=9, colour=(0, 0, 255))
    img = np.maximum(img, low)
    up = frame(blob=(258, 130), r=5, colour=(0, 255, 0))
    img = np.maximum(img, up)
    pick = light_probe._pick(light_probe.lamp_candidates(img))
    assert pick is not None
    assert abs(pick["cx_frac"] - 0.5) < 0.1 and pick["y_frac"] < 0.62


def test_nothing_is_published_without_a_mapped_signal_ahead():
    p = light_probe.Probe(model=MODEL, publish=False)
    assert p.feed(frame(blob=(260, 120)), None) is None
    assert p.feed(frame(blob=(260, 120)), {"m": 400.0, "lat": 33.0, "lon": -111.0}) is None
    assert p.reads == 0


@needs_model
def test_a_red_lamp_voted_twice_is_published_and_written(tmp_path):
    path = str(tmp_path / "signal_color.json")
    p = light_probe.Probe(path=path, model=MODEL, publish=True)
    sig = {"m": 22.0, "lat": 33.4, "lon": -111.9}
    first = p.feed(frame(blob=(258, 120)), sig, now=100.0)
    assert first is not None and first["state"] == "unknown"      # one frame is not a reading
    ev = None
    for t in (100.5, 101.0):
        ev = p.feed(frame(blob=(258, 120)), sig, now=t)
    assert ev["state"] == "red" and ev["conf"] > 0.5
    assert ev["m"] == 22.0
    on_disk = json.loads(open(path).read())
    assert on_disk["state"] == "red" and on_disk["src"] == "colour"


def test_the_throttle_keeps_the_read_at_a_sane_rate():
    p = light_probe.Probe(model=MODEL, publish=False, hz=4.0, clock=lambda: 10.0)
    sig = {"m": 20.0, "lat": 33.4, "lon": -111.9}
    img = frame(blob=(258, 120))
    p.feed(img, sig, now=10.0)
    p.feed(img, sig, now=10.1)
    assert p.seen == 1
    p.feed(img, sig, now=10.3)
    assert p.seen == 2


def test_a_read_at_the_wrong_distance_is_not_the_same_light(tmp_path):
    path = str(tmp_path / "signal_color.json")
    p = light_probe.Probe(path=path, model=MODEL, publish=True)
    p.feed(frame(blob=(258, 120)), {"m": 22.0, "lat": 33.4, "lon": -111.9}, now=1.0)
    p.feed(frame(blob=(258, 120)), {"m": 22.0, "lat": 33.4, "lon": -111.9}, now=1.5)
    other = p.feed(frame(blob=(258, 120)), {"m": 95.0, "lat": 33.5, "lon": -111.8}, now=2.0)
    assert other["m"] == 95.0
    # signal_color.for_signal refuses it for the light at 22 m
    assert signal_color.for_signal(22.0, 0.6) is None or signal_color.for_signal(22.0, 0.6)["m"] != 95.0


def _nv12_of(bgr, stride_pad=64, h_pad=8):
  import cv2
  h, w = bgr.shape[:2]
  i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
  y = i420[:h]
  u = i420[h:h + h // 4].reshape(h // 2, w // 2)
  v = i420[h + h // 4:].reshape(h // 2, w // 2)
  stride = w + stride_pad
  raw = np.zeros(stride * (h + h_pad) + stride * (h // 2), dtype=np.uint8)
  raw[:stride * h].reshape(h, stride)[:, :w] = y
  uv = raw[stride * (h + h_pad):].reshape(h // 2, stride)
  uv[:, 0:w:2] = u
  uv[:, 1:w:2] = v
  return light_probe.Nv12(raw, w, h, stride, stride * (h + h_pad))


def test_nv12_reader_matches_the_picture_and_finds_the_lamp():
  import cv2
  img = np.full((380, 672, 3), 40, np.uint8)
  cv2.circle(img, (336, 120), 9, (40, 40, 240), -1)   # a red lamp, upper middle
  fr = _nv12_of(img)
  full = fr.bgr(0, 0, 672, 380)
  assert np.abs(full.astype(int) - img.astype(int)).mean() < 6
  cands = fr.candidates(min_area_frac=1e-5)
  assert cands, "the lamp is found on the half-size pass"
  x0, y0, x1, y1 = cands[0]["box"]
  assert x0 <= 336 <= x1 and y0 <= 120 <= y1
  crop = fr.crop_bgr(cands[0]["box"])
  assert crop is not None and crop.shape[0] > 10 and crop[..., 2].max() > 200
