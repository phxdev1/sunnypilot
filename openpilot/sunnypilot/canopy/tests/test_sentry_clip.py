"""Sentry clips (Dec 21, Part C full phase): 5 s pre-roll from the encoder ring, the event, 5 s after quiet, 60 s cap,
one clip per loiterer, the cabin only on a bump, kept until Forge says ok, gone after 14 days."""
import json
import os
from pathlib import Path

from openpilot.sunnypilot.canopy import sentry_clip as sc

FPS = 20
GOP = 100


def feed(clips, t0, t1, cam="road"):
  """Packets at FPS between t0 and t1, a keyframe every GOP frames counted from t=0; data says when it was taken."""
  n0, n1 = int(round(t0 * FPS)), int(round(t1 * FPS))
  for n in range(n0, n1):
    clips.packet(cam, n / FPS, n % GOP == 0, b"%s%07d;" % (cam[0].encode(), n))


def frames_of(path):
  data = open(path, "rb").read().decode()
  return [int(x[1:]) for x in data.split(";") if x]


def run(clips, t0, t1, motion_until=None, verdict=None, eid="1", step=0.5):
  """Advance time, feeding packets and ticking; motion keeps arriving until motion_until."""
  t, out = t0, None
  while t < t1 and out is None:
    feed(clips, t, t + step)
    t += step
    if motion_until is not None and t <= motion_until:
      clips.motion(t)
    if verdict and t >= verdict[0]:
      clips.verdict(eid, verdict[1])
      verdict = None
    out = clips.tick(t)
  return t, out


def test_preroll_starts_on_the_keyframe_at_least_5_s_back(tmp_path):
  c = sc.Clips(outbox=str(tmp_path))
  feed(c, 0, 13.0)                       # keyframes at 0, 5, 10 s
  assert c.trigger("1", 13.0, {"t": 1}) == "start"
  _, js = run(c, 13.0, 40, motion_until=15, verdict=(14, "person"))
  meta = json.load(open(js))
  f = frames_of(str(tmp_path / "1.road"))
  assert f[0] == 5 * FPS                 # 13 - 5 = 8 s back: the keyframe at 5 s
  assert meta["pre_s"] == 8.0 and meta["trigger"] == "motion" and meta["verdict"] == "person"
  assert f[-1] / FPS >= 15 + sc.POST_S - 0.5   # runs 5 s past the last motion
  assert meta["end"] == "quiet" and [p["cam"] for p in meta["parts"]] == ["road"]


def test_forge_saying_nothing_drops_the_clip_and_leaves_no_files(tmp_path):
  c = sc.Clips(outbox=str(tmp_path))
  feed(c, 0, 8)
  c.trigger("1", 8.0, {})
  _, js = run(c, 8, 20, motion_until=20, verdict=(9, "nothing"))
  assert js is None and os.listdir(tmp_path) == []
  assert c.trigger("2", 21.0, {}) == "start"     # a dropped trigger leaves no gap behind it


def test_clip_is_capped_at_60_s_however_long_the_motion(tmp_path):
  c = sc.Clips(outbox=str(tmp_path))
  feed(c, 0, 6)
  c.trigger("1", 6.0, {})
  t, js = run(c, 6, 200, motion_until=200, verdict=(7, "vehicle"))
  meta = json.load(open(js))
  assert meta["end"] == "max" and meta["secs"] == sc.MAX_S
  f = frames_of(str(tmp_path / "1.road"))
  assert (f[-1] - f[0]) / FPS <= sc.MAX_S


def test_one_loiterer_is_one_clip(tmp_path):
  c = sc.Clips(outbox=str(tmp_path))
  feed(c, 0, 6)
  assert c.trigger("1", 6.0, {}) == "start"
  feed(c, 6, 20)
  assert c.trigger("2", 20.0, {}) == "extend"    # still there: the same clip runs on
  c.verdict("1", "person")
  t, js = run(c, 20, 100, motion_until=30)
  assert js is not None
  assert c.trigger("3", t + 10, {}) == "gap"
  assert c.trigger("4", t + sc.CLIP_GAP_S + 1, {}) == "start"
  assert sorted(n for n in os.listdir(tmp_path) if n.endswith(".json")) == ["1.json"]


def test_no_answer_from_forge_keeps_the_clip(tmp_path):
  c = sc.Clips(outbox=str(tmp_path))
  feed(c, 0, 6)
  c.trigger("1", 6.0, {})
  _, js = run(c, 6, 100, motion_until=8)
  assert js is not None and json.load(open(js))["verdict"] is None


def test_motion_never_records_the_cabin_a_bump_does(tmp_path):
  c = sc.Clips(outbox=str(tmp_path))
  for cam in ("road", "cabin"):
    feed(c, 0, 12, cam)
  c.trigger("1", 12.0, {})
  for t in range(12, 40):
    feed(c, t, t + 1, "cabin")
  _, js = run(c, 12, 60, motion_until=13, verdict=(13, "person"))
  assert [p["cam"] for p in json.load(open(js))["parts"]] == ["road"]
  assert not (tmp_path / "1.cabin").exists()

  c = sc.Clips(outbox=str(tmp_path / "b"))
  for cam in ("road", "cabin"):
    feed(c, 0, 12, cam)
  assert c.trigger("2", 12.0, {}, bump=True) == "start"
  for t in range(12, 20):
    feed(c, t, t + 1, "cabin")
  _, js = run(c, 12, 60, motion_until=13)
  meta = json.load(open(js))
  assert meta["trigger"] == "bump" and [p["cam"] for p in meta["parts"]] == ["road", "cabin"]


def test_a_bump_records_even_in_the_gap(tmp_path):
  c = sc.Clips(outbox=str(tmp_path))
  c.gap_until = 1e9
  feed(c, 0, 6)
  assert c.trigger("1", 6.0, {}) == "gap"
  assert c.trigger("2", 6.0, {}, bump=True) == "start"


def test_disarming_finishes_the_open_clip(tmp_path):
  c = sc.Clips(outbox=str(tmp_path))
  feed(c, 0, 6)
  c.trigger("1", 6.0, {})
  c.verdict("1", "person")
  feed(c, 6, 9)
  js = c.tick(9.0, watching=False)
  assert json.load(open(js))["end"] == "disarmed"


def test_a_clip_never_starts_mid_gop(tmp_path):
  r = sc.Ring()
  for n in range(30, 60):
    r.add(n / FPS, False, b"x")
  assert r.from_key(2.0) == []                      # no keyframe in the ring yet
  r.add(3.0, True, b"k")
  assert r.from_key(0.0)[0][1] is True              # only a newer keyframe: start there


def test_ring_keeps_only_its_window():
  r = sc.Ring(keep_s=12)
  for n in range(0, 30 * FPS):
    r.add(n / FPS, n % GOP == 0, b"")
  assert r.p[-1][0] - r.p[0][0] <= 12


def _clip(outbox, eid, t, size=10):
  base = os.path.join(outbox, eid)
  open(base + ".road", "wb").write(b"x" * size)
  json.dump({"id": eid, "t": t, "parts": [{"cam": "road", "n": size}]}, open(base + ".json", "w"))


def test_outbox_expires_after_14_days_and_keeps_under_its_cap(tmp_path):
  now = 2_000_000_000
  _clip(str(tmp_path), "1", now - 15 * 86400)
  _clip(str(tmp_path), "2", now - 3600, size=60)
  _clip(str(tmp_path), "3", now - 60, size=60)
  assert sc.prune(str(tmp_path), now_wall=now, max_bytes=100) == 2
  assert sorted(os.listdir(tmp_path)) == ["3.json", "3.road"]


def test_ship_deletes_only_what_forge_acknowledged(tmp_path):
  _clip(str(tmp_path), "1", 1)
  _clip(str(tmp_path), "2", 2)
  got = []

  def post(meta, body):
    got.append((meta["id"], body))
    if meta["id"] == "2":
      raise OSError("offline")
    return {"ok": True}

  assert sc.ship(post, str(tmp_path)) == 1
  assert got[0] == ("1", b"x" * 10)
  assert sorted(os.listdir(tmp_path)) == ["2.json", "2.road"]
  assert sc.ship(lambda m, b: {"ok": False}, str(tmp_path)) == 0
  assert sorted(os.listdir(tmp_path)) == ["2.json", "2.road"]


def test_bump_is_a_jolt_not_gravity_or_a_slow_tilt():
  b = sc.Bump()
  assert not b.feed([0, 0, 9.8], 0)
  assert not any(b.feed([0, 0.01 * i, 9.8], i * 0.01) for i in range(1, 200))
  assert b.feed([3.0, 0, 9.8], 2.1)


def test_the_encoder_and_sensord_run_offroad_only_while_sentry_watches():
  # read, not imported: process_config needs opendbc's Python 3.11 enums
  src = (Path(sc.__file__).parents[2] / "system/manager/process_config.py").read_text()
  rows = {n: next(line for line in src.splitlines() if '("%s"' % n in line) for n in ("stream_encoderd", "sensord", "camerad")}
  for n, line in rows.items():
    assert "sentry_watch" in line, n
  assert "only_onroad" in rows["sensord"] and "livestream" in rows["stream_encoderd"]
  body = src.split("def sentry_watch", 1)[1].split("\ndef ", 1)[0]
  assert "(not started) and" in body
