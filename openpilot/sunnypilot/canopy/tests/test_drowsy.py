"""Canopy drowsy cue (drowsy.py): the rule, the cue timing, the dmonitoringd glue (no disk in the loop), the wiring."""
import builtins
import json
import math
import os
import re
from pathlib import Path
from types import SimpleNamespace as N

import pytest

from openpilot.sunnypilot.canopy import drowsy as D
from openpilot.sunnypilot.canopy import sounds
from openpilot.sunnypilot.canopy.drowsy import DrowsyCue, DrowsyHook, DrowsyLive, DrowsyRule, END, FIRE, REPEAT
from openpilot.sunnypilot.canopy.lc_announce import CueReader
from openpilot.sunnypilot.canopy.offload import Offload
from openpilot.sunnypilot.canopy.screen_rate import ScreenRate

OPENPILOT = Path(__file__).resolve().parents[3]
HZ = D.HZ


def ds(closed=False, face=0.95, sg=0.1, pitch=0.0, valid_eyes=True):
  b = 0.9 if closed else 0.05
  return N(faceProb=face, leftBlinkProb=b, rightBlinkProb=b, sunglassesProb=sg, leftEyeProb=0.4, rightEyeProb=0.4,
           faceOrientation=[pitch, math.radians(25), 0.0])


def feed(rule, frames, v=29.0):
  """frames: iterable of ds; returns the first frame index where hold went true, or None."""
  first = None
  for i, f in enumerate(frames):
    if rule.step(f, v) and first is None:
      first = i
  return first


def warm(rule, seconds=15, v=29.0):
  """Eyes open, head level: the pitch median gets its 10 s of face."""
  for _ in range(seconds * HZ):
    rule.step(ds(), v)


# --- the rule --------------------------------------------------------------------------------------------------------

def test_one_closure_of_2_5_s_with_the_head_level_fires_the_fast_stage():
  r = DrowsyRule()
  warm(r)
  first = feed(r, [ds(closed=True) for _ in range(3 * HZ)])
  assert first == D.RUN_N - 1
  assert r.how == "run"


def test_under_15_m_s_nothing_fires():
  r = DrowsyRule()
  warm(r, v=14.0)
  assert feed(r, [ds(closed=True) for _ in range(12 * HZ)], v=14.0) is None


def test_closed_80_percent_of_10_s_in_short_closures_fires_the_window():
  r = DrowsyRule()
  warm(r)
  # 1.6 s closed, 0.4 s open, over and over: 80%, no closure reaches 2.5 s
  frames = []
  for _ in range(8):
    frames += [ds(closed=True)] * 32 + [ds()] * 8
  first = feed(r, frames)
  assert first is not None and r.how == "window"
  assert first >= D.WINDOW_MIN - 1, "160 closed frames must exist before the window can fire"


def test_closed_75_percent_of_10_s_does_not_fire():
  r = DrowsyRule()
  warm(r)
  frames = []
  for _ in range(8):
    frames += [ds(closed=True)] * 30 + [ds()] * 10
  assert feed(r, frames) is None


def test_frames_the_model_reads_as_sunglasses_do_not_count_as_closed():
  r = DrowsyRule()
  warm(r)
  assert feed(r, [ds(closed=True, sg=0.95) for _ in range(12 * HZ)]) is None
  assert not r.closed


def test_looking_down_does_not_count_the_phone_look():
  r = DrowsyRule()
  warm(r)
  down = -math.radians(12)   # 12 deg under his usual pitch
  assert feed(r, [ds(closed=True, pitch=down) for _ in range(12 * HZ)]) is None
  assert r.down_deg == pytest.approx(12.0, abs=0.5)
  assert not r.level


def test_the_head_needs_10_s_of_face_before_level_is_known():
  r = DrowsyRule()
  assert feed(r, [ds(closed=True) for _ in range(9 * HZ)]) is None


def test_no_face_is_neither_closed_nor_level_and_counts_as_open():
  r = DrowsyRule()
  warm(r)
  feed(r, [ds(closed=True) for _ in range(3 * HZ)])
  assert r.hold
  for _ in range(D.OPEN_N):
    r.step(ds(face=0.1, closed=True), 29.0)
  assert r.open


def test_eyes_open_2_s_reads_open():
  r = DrowsyRule()
  warm(r)
  feed(r, [ds(closed=True) for _ in range(3 * HZ)])
  for i in range(D.OPEN_N):
    assert not r.open
    r.step(ds(), 29.0)
  assert r.open


def test_numbers_are_json_friendly():
  r = DrowsyRule()
  n = r.numbers()
  json.dumps(n)
  assert n["down_deg"] is None and n["how"] is None


# --- the cue ---------------------------------------------------------------------------------------------------------

def test_cue_fires_once_repeats_every_4_s_and_ends_when_the_eyes_open():
  c = DrowsyCue()
  t = 100.0
  assert c.step(True, False, False, t) == FIRE
  assert c.text == D.TEXT_EYES
  evs = []
  for i in range(1, 9 * 20):
    evs.append(c.step(True, False, False, t + i / 20))
  assert evs.count(REPEAT) == 2 and FIRE not in evs
  assert c.step(True, True, False, t + 9.1) == END
  assert c.repeats == 2


def test_a_new_cue_needs_the_rule_to_let_go_once():
  c = DrowsyCue()
  assert c.step(True, False, False, 0.0) == FIRE
  assert c.step(True, True, False, 5.0) == END
  assert c.step(True, False, False, 5.05) is None        # still holding: no second cue off the same hold
  assert c.step(False, False, False, 5.1) is None
  assert c.step(True, False, False, 5.15) == FIRE


def test_second_cue_within_10_minutes_says_take_a_break_and_the_count_forgets_after():
  c = DrowsyCue()
  assert c.step(True, False, False, 0.0) == FIRE and c.text == D.TEXT_EYES
  c.step(True, True, False, 3.0)
  c.step(False, False, False, 3.1)
  assert c.step(True, False, False, 300.0) == FIRE and c.text == D.TEXT_BREAK
  c.step(True, True, False, 303.0)
  c.step(False, False, False, 303.1)
  assert c.step(True, False, False, 1000.0) == FIRE and c.text == D.TEXT_EYES   # both earlier fires are over 10 min old


def test_standstill_ends_the_cue():
  c = DrowsyCue()
  assert c.step(True, False, False, 0.0) == FIRE
  assert c.step(False, False, True, 1.0) == END


# --- the glue in dmonitoringd ------------------------------------------------------------------------------------------

@pytest.fixture
def rig(tmp_path):
  t = [1000.0]
  posts, clears = [], []
  off = Offload(clock=lambda: t[0])          # not started: the test steps it, as the thread would
  h = DrowsyHook(offload=off, live_path=str(tmp_path / "shm" / "drowsy.json"), log_path=str(tmp_path / "data" / "drowsy.jsonl"),
                 off_path=str(tmp_path / "data" / "drowsy_off"), shadow_path=str(tmp_path / "data" / "drowsy_shadow"),
                 post=lambda *a: posts.append(a), clear=lambda *a: clears.append(a), wall=lambda: t[0] + 1e9, clock=lambda: t[0], gps=False)
  off.step()
  return N(h=h, off=off, t=t, posts=posts, clears=clears, dir=tmp_path, live=tmp_path / "shm" / "drowsy.json", log=tmp_path / "data" / "drowsy.jsonl")


def drive(g, frames, v=29.0):
  evs = []
  for f in frames:
    g.t[0] += 1 / HZ
    evs.append(g.h.step(f, v))
  return [e for e in evs if e]


def test_the_primer_lets_plannerd_hear_the_first_cue(rig):
  live = json.loads(rig.live.read_text())
  assert live["state"] == "off" and live["seq"] == 0
  reader = CueReader(str(rig.live))
  assert reader.poll(wall=rig.t[0] + 1e9) == (None, None)
  drive(rig, [ds() for _ in range(15 * HZ)])
  drive(rig, [ds(closed=True) for _ in range(3 * HZ)])
  rig.off.step()
  cue, _ = reader.poll(wall=rig.t[0] + 1e9)
  assert cue == ("drowsy", None)


def test_fire_repeat_end_write_banner_live_file_and_log_only_from_the_offload_thread(rig, monkeypatch):
  drive(rig, [ds() for _ in range(15 * HZ)])
  rig.off.step()
  real_open = builtins.open

  def no_disk(*a, **k):
    raise AssertionError("the loop touched a file: %r" % (a[:1],))
  monkeypatch.setattr(builtins, "open", no_disk)
  monkeypatch.setattr(os, "replace", no_disk)
  monkeypatch.setattr(os.path, "exists", no_disk)
  evs = drive(rig, [ds(closed=True) for _ in range(7 * HZ)])       # fire, then a repeat at 4 s
  assert evs[0] == FIRE and REPEAT in evs
  evs += drive(rig, [ds() for _ in range(3 * HZ)])                  # eyes open 2 s: the end
  assert evs[-1] == END
  monkeypatch.setattr(builtins, "open", real_open)
  monkeypatch.undo()
  assert not rig.log.exists() and rig.posts == []
  rig.off.step()
  assert [p[1] for p in rig.posts] == [D.TEXT_EYES, D.TEXT_EYES] and all(p[0] == "drowsy" and p[2] == "heads_up" for p in rig.posts)
  assert rig.clears == [("drowsy",)]
  lines = [json.loads(x) for x in rig.log.read_text().splitlines()]
  assert [x["ev"] for x in lines] == [FIRE, END]
  f, e = lines
  assert f["text"] == D.TEXT_EYES and f["mph"] == 65 and f["how"] == "run" and f["run_s"] == 2.5 and f["shadow"] is False and "t" in f and "place" in f
  # the cue came 2.5 s into the 7 s closed stretch; the end 2 s after the eyes opened: 4.5 + 2 s after it
  assert e["why"] == "eyes_open" and e["repeats"] == 1 and e["after_s"] == pytest.approx(6.5, abs=0.2)
  live = json.loads(rig.live.read_text())
  assert live["state"] == "off" and live["seq"] == 2


def test_shadow_logs_only(rig):
  (rig.dir / "data").mkdir(exist_ok=True)
  (rig.dir / "data" / "drowsy_shadow").touch()
  rig.t[0] += 3
  rig.off.step()
  assert rig.h.shadow
  drive(rig, [ds() for _ in range(15 * HZ)])
  drive(rig, [ds(closed=True) for _ in range(3 * HZ)])
  drive(rig, [ds() for _ in range(3 * HZ)])
  rig.off.step()
  assert rig.posts == [] and rig.clears == []
  assert json.loads(rig.live.read_text())["seq"] == 0
  lines = [json.loads(x) for x in rig.log.read_text().splitlines()]
  assert [x["ev"] for x in lines] == [FIRE, END] and lines[0]["shadow"] is True


def test_off_flag_stops_everything_and_ends_a_cue_already_up(rig):
  drive(rig, [ds() for _ in range(15 * HZ)])
  assert drive(rig, [ds(closed=True) for _ in range(3 * HZ)]) == [FIRE]
  (rig.dir / "data").mkdir(exist_ok=True)
  (rig.dir / "data" / "drowsy_off").touch()
  rig.t[0] += 3
  rig.off.step()
  assert rig.h.off
  assert drive(rig, [ds(closed=True) for _ in range(20 * HZ)]) == []
  rig.off.step()
  assert rig.clears == [("drowsy",)]
  lines = [json.loads(x) for x in rig.log.read_text().splitlines()]
  assert lines[-1]["ev"] == END and lines[-1]["why"] == "off"
  assert not rig.h.cue.active


def test_second_fire_within_10_minutes_posts_take_a_break(rig):
  drive(rig, [ds() for _ in range(15 * HZ)])
  drive(rig, [ds(closed=True) for _ in range(3 * HZ)])
  drive(rig, [ds() for _ in range(3 * HZ)])
  rig.t[0] += 120
  drive(rig, [ds() for _ in range(15 * HZ)])
  drive(rig, [ds(closed=True) for _ in range(3 * HZ)])
  rig.off.step()
  assert [p[1] for p in rig.posts] == [D.TEXT_EYES, D.TEXT_BREAK]
  assert json.loads(rig.live.read_text())["text"] == D.TEXT_BREAK


def test_an_invalid_driver_state_frame_is_not_closed(rig):
  drive(rig, [ds() for _ in range(15 * HZ)])
  for _ in range(5 * HZ):
    rig.t[0] += 1 / HZ
    assert rig.h.step(ds(closed=True), 29.0, valid=False) is None


# --- the UI's screen rate and the live reader ----------------------------------------------------------------------------

def test_live_reader_is_up_only_while_fresh_and_on(tmp_path):
  p = tmp_path / "drowsy.json"
  now = [5000.0]
  live = DrowsyLive(str(p), wall=lambda: now[0])
  assert live.up() is False
  D.write_live(str(p), {"t": 5000.0, "state": "on", "seq": 1})
  assert live.up() is True
  now[0] += D.LIVE_FRESH_S + 0.1
  assert live.up() is False, "the writer is gone: a stale on does not hold the screen"
  D.write_live(str(p), {"t": now[0], "state": "off", "seq": 1})
  assert live.up() is False


def test_screen_draws_every_frame_while_the_cue_is_up(tmp_path):
  class SM(dict):
    pass
  sm = SM(selfdriveState=N(alertText1="", alertText2=""), carState=N(leftBlinker=False, rightBlinker=False),
          driverStateV2=N(leftDriverData=N(faceProb=0.9, faceOrientation=[0.2, math.radians(25), 0.0])))
  sm.alive = dict.fromkeys(sm, True)
  up = [False]
  t = [100.0]
  r = ScreenRate(sm, lambda: False, str(tmp_path / "off"), clock=lambda: t[0], sleep=lambda s: None, cue_up=lambda: up[0])
  r.started = True
  t[0] += 10
  assert r.hz() is not None
  up[0] = True
  assert r.hz() is None
  up[0] = False
  t[0] += 3
  assert r.hz() is not None


# --- the wiring ------------------------------------------------------------------------------------------------------------

def test_sound_slot_and_enums_exist():
  assert sounds.SLOTS["drowsy"] == ("canopyDrowsy", "dm_critical.wav")
  capnp = (OPENPILOT / "cereal" / "custom.capnp").read_text()
  assert len(re.findall(r"^\s+canopyDrowsy @\d+;", capnp, re.M)) == 2, "canopyDrowsy must be in both AudibleAlert and OnroadEventSP.EventName"
  events = (OPENPILOT / "sunnypilot" / "selfdrive" / "selfdrived" / "events.py").read_text()
  assert "EventNameSP.canopyDrowsy" in events and "AudibleAlertSP.canopyDrowsy" in events
  planner = (OPENPILOT / "sunnypilot" / "selfdrive" / "controls" / "lib" / "longitudinal_planner.py").read_text()
  assert "EventName.canopyDrowsy" in planner and "DROWSY_LIVE_PATH" in planner


def test_dmonitoringd_runs_the_hook_after_publishing_and_never_lets_it_raise():
  src = (OPENPILOT / "selfdrive" / "monitoring" / "dmonitoringd.py").read_text()
  i_send = src.index("pm.send('driverMonitoringState', dat)")
  i_hook = src.index("drowsy.step(")
  assert i_send < i_hook, "the cue runs after stock monitoring has published"
  block = src[src.index("if drowsy is not None:"):]
  block = block[:block.index("drowsy = None") + len("drowsy = None")]
  assert "try:" in block and "except Exception:" in block
  assert "DM" not in block and "params" not in block and "pm." not in block, "the hook only reads sm: " + block
  assert "sm = messaging.SubMaster(['driverStateV2', 'extrinsicsCalibration', 'carState', 'selfdriveState', 'modelV2',\n" \
         "                            'carControl'], poll='driverStateV2')" in src, "the hook must not add a service to dmonitoringd's SubMaster"
