"""Plate gate (Mark, Dec 9): no fixed distance. A plate is tried once it projects PLATE_MIN_PX wide, tried again
each time it grows PLATE_STEP, at most PLATE_TRIES per track, and never again once read. Outcomes land in the
stats file so a silent drive can be explained."""
import json
import time
from types import SimpleNamespace

import numpy as np

from openpilot.sunnypilot.canopy import leadkind as L


def _lead(d, tid=7):
  return SimpleNamespace(present=True, dRel=d, yRel=0.0, radarTrackId=tid)


def _frame(w=1344, h=760):
  data = bytes(np.full(w * h * 3 // 2, 128, np.uint8))
  return data, w, h, w, w * h


def _wait(cond, s=3.0):
  t = time.monotonic() + s
  while time.monotonic() < t:
    if cond():
      return True
    time.sleep(0.01)
  return False


def test_plate_tries_grow_with_pixels_until_read(monkeypatch, tmp_path):
  monkeypatch.setattr(L, "STATS_PATH", str(tmp_path / "stats.json"))
  monkeypatch.setattr(L, "STATS_EVERY_S", 0.0)
  monkeypatch.setattr(L, "OFF_FLAG", str(tmp_path / "off"))
  monkeypatch.setattr(L, "route_name", lambda: "drive-1")
  posts = []
  answers = iter([{"plate": None}, {"plate": None}, {"plate": "ABC1234"}])

  def post(path, body, hdr):
    posts.append((path, dict(hdr)))
    return {"kind": "sedan"} if path == "/classify" else next(answers)

  monkeypatch.setattr(L, "_post", post)
  monkeypatch.setattr(L.LeadKind, "_frame", lambda self: _frame())
  lk = L.LeadKind()
  rpy, gps = [0.0, 0.0, 0.0], (33.375, -111.884)

  lk.observe(_lead(30.0), rpy, gps)  # new track: classify only, plate far too small
  assert _wait(lambda: len(posts) == 1)
  for d in (20.0, 12.0, 10.0):  # still under 40 px
    lk.observe(_lead(d), rpy, gps)
  time.sleep(0.1)
  assert [p for p, _ in posts] == ["/classify"]

  lk.observe(_lead(8.0), rpy, gps)  # ~43 px: first try, beyond the old 6 m gate
  assert _wait(lambda: len(posts) == 2)
  assert posts[1][0] == "/plate" and posts[1][1]["X-Where"] == "33.375000,-111.884000"
  assert _wait(lambda: not lk.plate_pending)
  lk.observe(_lead(7.5), rpy, gps)  # not 1.3x bigger yet: no retry
  time.sleep(0.1)
  assert len(posts) == 2
  lk.observe(_lead(6.0), rpy, gps)  # 1.33x bigger: retry
  assert _wait(lambda: len(posts) == 3)
  assert _wait(lambda: not lk.plate_pending)
  lk.observe(_lead(4.0), rpy, gps)  # third try reads it
  assert _wait(lambda: lk.plate == "ABC1234")
  lk.observe(_lead(2.0), rpy, gps)  # read: never asked again on this track
  time.sleep(0.1)
  assert len(posts) == 4

  stats = json.loads((tmp_path / "stats.json").read_text())
  assert stats["counts"]["plate_read"] == 1 and stats["counts"]["plate_unread"] == 2


def test_tries_capped_and_failures_counted(monkeypatch, tmp_path):
  monkeypatch.setattr(L, "STATS_PATH", str(tmp_path / "stats.json"))
  monkeypatch.setattr(L, "STATS_EVERY_S", 0.0)
  monkeypatch.setattr(L, "OFF_FLAG", str(tmp_path / "off"))
  monkeypatch.setattr(L, "route_name", lambda: "drive-1")
  calls = []

  def post(path, body, hdr):
    calls.append(path)
    raise OSError("network down")

  monkeypatch.setattr(L, "_post", post)
  monkeypatch.setattr(L.LeadKind, "_frame", lambda self: _frame())
  lk = L.LeadKind()
  lk.observe(_lead(30.0), [0, 0, 0], None)
  d = 8.0
  for _ in range(12):
    lk.observe(_lead(d), [0, 0, 0], None)
    _wait(lambda: not lk.plate_pending)
    d *= 0.7
    if d < 1.5:
      break
  time.sleep(0.1)
  assert calls.count("/plate") == L.PLATE_TRIES
  L.note("flush")
  stats = json.loads((tmp_path / "stats.json").read_text())
  assert stats["counts"]["error_plate_OSError"] == L.PLATE_TRIES
  assert stats["last_error"]["msg"] == "network down"


def test_no_frame_is_counted(monkeypatch, tmp_path):
  monkeypatch.setattr(L, "STATS_PATH", str(tmp_path / "stats.json"))
  monkeypatch.setattr(L, "STATS_EVERY_S", 0.0)
  monkeypatch.setattr(L, "OFF_FLAG", str(tmp_path / "off"))
  monkeypatch.setattr(L.LeadKind, "_frame", lambda self: None)
  lk = L.LeadKind()
  lk.observe(_lead(20.0), [0, 0, 0], None)
  assert _wait(lambda: L._stats["counts"].get("no_frame_classify", 0) >= 1)
