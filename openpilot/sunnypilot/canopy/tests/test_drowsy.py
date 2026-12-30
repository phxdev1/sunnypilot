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
                 ok_path=str(tmp_path / "data" / "haptic_ok"), haptic_off_path=str(tmp_path / "data" / "haptic_off"),
                 haptic_path=str(tmp_path / "shm" / "haptic.json"), slow_off_path=str(tmp_path / "data" / "drowsy_slow_off"),
                 post=lambda *a: posts.append(a), clear=lambda *a: clears.append(a), wall=lambda: t[0] + 1e9, clock=lambda: t[0], gps=False)
  off.step()

  def flag(name):
    """Touch a /data/canopy flag and let the offload thread see it."""
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "data" / name).touch()
    t[0] += D.FLAG_POLL_S
    off.step()

  return N(h=h, off=off, t=t, posts=posts, clears=clears, dir=tmp_path, live=tmp_path / "shm" / "drowsy.json", log=tmp_path / "data" / "drowsy.jsonl",
           haptic=tmp_path / "shm" / "haptic.json", flag=flag)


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


# --- quiet first (Mark, Dec 29 6:23 PM: "could we vibrate the steering wheel?") ---------------------------------------------

def test_rule_tells_the_sustained_window_from_one_closure():
  r = DrowsyRule()
  warm(r)
  feed(r, [ds(closed=True) for _ in range(3 * HZ)])
  assert r.hold and r.how == "run" and not r.sustained
  feed(r, [ds(closed=True) for _ in range(6 * HZ)])     # 9 s closed: 80% of the last 10 s
  assert r.hold and r.sustained and r.how == "window"


def test_quiet_early_stage_buzzes_1_s_without_sound():
  c = DrowsyCue()
  assert c.step(True, False, False, 100.0, sustained=False, quiet=True) == FIRE
  assert c.stage == D.EARLY and not c.sound
  assert c.buzz(100.5) and not c.buzz(101.1), "one buzz of 1 s"
  assert c.step(True, False, False, 104.5, sustained=False, quiet=True) == REPEAT, "the banner is renewed every 4 s"
  assert c.stage == D.EARLY and not c.sound


def test_quiet_sustained_stage_buzzes_1_s_on_half_off_then_sound_after_5_s():
  c = DrowsyCue()
  c.step(True, False, False, 100.0, sustained=False, quiet=True)
  assert c.step(True, False, False, 103.0, sustained=True, quiet=True) == D.UPGRADE
  assert c.stage == D.SUSTAINED and not c.sound
  assert c.buzz(103.5) and not c.buzz(104.2) and c.buzz(104.6) and not c.buzz(105.7), "1 s on, 0.5 s off from the upgrade"
  assert c.step(True, False, False, 107.9, sustained=True, quiet=True) in (None, REPEAT)
  assert not c.sound
  assert c.step(True, False, False, 108.0, sustained=True, quiet=True) == D.SOUND
  assert c.stage == D.SOUND and c.sound
  assert c.buzz(108.2), "the buzz goes on under the sound"
  assert c.step(True, False, False, 112.0, sustained=True, quiet=True) == REPEAT and c.sound
  assert c.step(True, True, False, 112.5, sustained=False, quiet=True) == END
  assert not c.buzz(112.6)


def test_quiet_fire_on_an_already_sustained_rule_starts_at_the_sustained_stage():
  c = DrowsyCue()
  assert c.step(True, False, False, 100.0, sustained=True, quiet=True) == FIRE
  assert c.stage == D.SUSTAINED and c.buzz(100.5)


def test_without_quiet_the_cue_is_sound_at_once_as_before():
  c = DrowsyCue()
  assert c.step(True, False, False, 100.0, sustained=False, quiet=False) == FIRE
  assert c.stage == D.SOUND and c.sound and not c.buzz(100.5)
  assert c.step(True, False, False, 104.0, sustained=False, quiet=False) == REPEAT


def test_quiet_lost_mid_cue_falls_to_sound_at_once():
  c = DrowsyCue()
  c.step(True, False, False, 100.0, sustained=False, quiet=True)
  assert c.step(True, False, False, 100.5, sustained=False, quiet=False) == D.SOUND
  assert c.stage == D.SOUND and not c.buzz(100.6)


def haptic_on(rig):
  rig.off.step()
  if not rig.haptic.exists():
    return False
  d = json.loads(rig.haptic.read_text())
  return d["source"] == "drowsy" and d["tone"] is None and (rig.t[0] + 1e9) - d["t"] <= 0.3


def test_hook_without_haptic_ok_is_the_sound_cue(rig):
  drive(rig, [ds() for _ in range(15 * HZ)])
  assert drive(rig, [ds(closed=True) for _ in range(3 * HZ)]) == [FIRE]
  rig.off.step()
  live = json.loads(rig.live.read_text())
  assert live["cue"] == "drowsy" and live["stage"] == D.SOUND and live["sound"] is True
  assert not rig.haptic.exists(), "no buzz until Mark has felt it (haptic_ok)"


def test_hook_with_haptic_ok_early_stage_buzzes_1_s_banner_and_no_sound(rig):
  rig.flag("haptic_ok")
  assert rig.h.quiet
  drive(rig, [ds() for _ in range(15 * HZ)])
  assert drive(rig, [ds(closed=True) for _ in range(3 * HZ)]) == [FIRE]
  rig.off.step()
  assert [p[1] for p in rig.posts] == [D.TEXT_EYES]
  live = json.loads(rig.live.read_text())
  assert live["state"] == "on" and live["cue"] == "drowsy_quiet" and live["stage"] == D.EARLY and live["sound"] is False and live["seq"] == 1
  cue, _ = CueReader(str(rig.live)).poll(wall=rig.t[0] + 1e9)
  assert cue is None or cue[0] != "drowsy", "plannerd plays the sound on cue drowsy only"
  assert haptic_on(rig)                                        # 0.5 s into the buzz (the 3 s drive ran on past the fire)
  drive(rig, [ds(closed=True) for _ in range(int(0.3 * HZ))])
  assert haptic_on(rig), "renewed inside the 0.3 s freshness through the buzz (0.8 s in)"
  drive(rig, [ds(closed=True) for _ in range(int(0.4 * HZ))])
  rig.off.step()
  assert not rig.haptic.exists(), "cleared at the end of the 1 s buzz (1.2 s in)"
  lines = [json.loads(x) for x in rig.log.read_text().splitlines()]
  assert lines[0]["ev"] == FIRE and lines[0]["stage"] == D.EARLY and lines[0]["quiet"] is True


def test_hook_with_haptic_ok_sustained_pattern_then_sound_after_5_s(rig):
  rig.flag("haptic_ok")
  drive(rig, [ds() for _ in range(15 * HZ)])
  evs = drive(rig, [ds(closed=True) for _ in range(14 * HZ)])
  assert evs[0] == FIRE and D.UPGRADE in evs and D.SOUND in evs
  assert evs.index(D.UPGRADE) < evs.index(D.SOUND)
  rig.off.step()
  live = json.loads(rig.live.read_text())
  assert live["cue"] == "drowsy" and live["stage"] == D.SOUND and live["sound"] is True
  lines = [json.loads(x) for x in rig.log.read_text().splitlines()]
  assert [x["ev"] for x in lines] == [FIRE, D.UPGRADE, D.SOUND]
  assert lines[1]["after_s"] == pytest.approx(5.5, abs=0.2), "the window fills 8 s into the closure, 5.5 s after the early fire"
  assert lines[2]["after_s"] == pytest.approx(10.5, abs=0.2), "the sound 5 s after the sustained stage began"
  drive(rig, [ds() for _ in range(3 * HZ)])
  rig.off.step()
  assert not rig.haptic.exists()
  assert json.loads(rig.live.read_text())["state"] == "off"


def test_hook_haptic_off_file_makes_it_sound_as_before_even_with_haptic_ok(rig):
  rig.flag("haptic_ok")
  rig.flag("haptic_off")
  assert not rig.h.quiet
  drive(rig, [ds() for _ in range(15 * HZ)])
  drive(rig, [ds(closed=True) for _ in range(3 * HZ)])
  rig.off.step()
  assert json.loads(rig.live.read_text())["stage"] == D.SOUND and not rig.haptic.exists()


def test_hook_shadow_never_buzzes(rig):
  rig.flag("haptic_ok")
  rig.flag("drowsy_shadow")
  drive(rig, [ds() for _ in range(15 * HZ)])
  drive(rig, [ds(closed=True) for _ in range(3 * HZ)])
  rig.off.step()
  assert not rig.haptic.exists() and rig.posts == []


def test_hud_state_for_nav_is_the_live_file_while_fresh(tmp_path):
  p = str(tmp_path / "drowsy.json")
  assert D.hud_state(p, wall=lambda: 100.0) is None
  D.write_live(p, {"t": 100.0, "state": "on", "cue": "drowsy_quiet", "text": "Eyes closed", "seq": 3, "ct": 100.0, "stage": "early", "sound": False})
  st = D.hud_state(p, wall=lambda: 100.5)
  assert st == {"state": "on", "stage": "early", "text": "Eyes closed", "seq": 3, "sound": False, "t": 100.0}
  assert D.hud_state(p, wall=lambda: 100.0 + D.LIVE_FRESH_S + 0.1) is None, "a writer gone is no cue"
  D.write_live(p, {"t": 101.0, "state": "off", "seq": 3})
  assert D.hud_state(p, wall=lambda: 101.0) is None


def test_hudd_frame_carries_drowsy_as_a_discrete_change():
  src = (OPENPILOT / "sunnypilot" / "canopy" / "hudd.py").read_text()
  assert '"drowsy": drowsy.hud_state(),' in src
  skip = src[src.index("_HUD_SKIP"):].split("\n", 1)[0]
  assert "drowsy" not in skip, "a stage change goes out at once"


# --- slow down (Mark, Dec 29 6:41 PM: "cancel set speed so we decelerate. The shift in G should jolt me awake") -----------------
# Not a cancel (the store: one cancel at 59.5 mph gave 0.42 m/s2 and steering was off after it, and it ends the car's own
# following): a lower set speed through the plan source ICBM chases, the path the turn slowdown uses.

MPH = D.MS_PER_MPH


def test_cue_slow_holds_from_the_sustained_stage_to_the_end_in_the_quiet_stages():
  c = DrowsyCue()
  assert c.step(True, False, False, 100.0, sustained=False, quiet=True) == FIRE
  assert c.slow is False, "the early stage buzzes only"
  assert c.step(True, False, False, 103.0, sustained=True, quiet=True) == D.UPGRADE
  assert c.slow is True
  c.step(True, False, False, 103.5, sustained=False, quiet=True)
  assert c.slow is True, "the stage does not go back: the slow holds to the end of the cue"
  assert c.step(True, False, False, 108.0, sustained=True, quiet=True) == D.SOUND
  assert c.slow is True, "the slow goes on under the sound"
  assert c.step(True, True, False, 110.0, sustained=False, quiet=True) == END
  assert c.slow is False


def test_cue_slow_without_haptic_ok_still_needs_the_sustained_rule():
  c = DrowsyCue()
  assert c.step(True, False, False, 100.0, sustained=False, quiet=False) == FIRE
  assert c.stage == D.SOUND and c.slow is False, "one 2.5 s closure: the sound, no slowing yet"
  c.step(True, False, False, 104.0, sustained=True, quiet=False)
  assert c.slow is True
  c.step(True, True, False, 106.0, sustained=False, quiet=False)
  assert c.slow is False


def test_cue_slow_at_once_when_the_cue_fires_on_the_sustained_rule():
  c = DrowsyCue()
  c.step(True, False, False, 100.0, sustained=True, quiet=False)
  assert c.slow is True


def test_hook_live_file_carries_slow_and_the_fire_time_and_writes_when_slow_begins_without_an_event(rig):
  drive(rig, [ds() for _ in range(15 * HZ)])
  assert drive(rig, [ds(closed=True) for _ in range(3 * HZ)]) == [FIRE]      # no haptic_ok: the sound at once
  rig.off.step()
  live = json.loads(rig.live.read_text())
  assert live["state"] == "on" and live["slow"] is False and live["fire"] == pytest.approx(rig.t[0] + 1e9 - 0.5, abs=0.1)
  fire = live["fire"]
  evs = drive(rig, [ds(closed=True) for _ in range(6 * HZ)])                 # 9 s closed: the window fills with no stage event
  assert D.UPGRADE not in evs and D.SOUND not in evs
  rig.off.step()
  live = json.loads(rig.live.read_text())
  assert live["slow"] is True and live["fire"] == fire and live["state"] == "on"
  drive(rig, [ds() for _ in range(3 * HZ)])
  rig.off.step()
  live = json.loads(rig.live.read_text())
  assert live["state"] == "off" and live["slow"] is False


def test_hook_with_haptic_ok_slow_begins_at_the_upgrade(rig):
  rig.flag("haptic_ok")
  drive(rig, [ds() for _ in range(15 * HZ)])
  drive(rig, [ds(closed=True) for _ in range(3 * HZ)])
  rig.off.step()
  assert json.loads(rig.live.read_text())["slow"] is False
  evs = drive(rig, [ds(closed=True) for _ in range(6 * HZ)])
  assert D.UPGRADE in evs
  rig.off.step()
  live = json.loads(rig.live.read_text())
  assert live["slow"] is True and live["stage"] == D.SUSTAINED


def test_hook_drowsy_slow_off_flag_keeps_slow_false_read_off_the_loop(rig, monkeypatch):
  rig.flag("drowsy_slow_off")
  assert rig.h.slow_off
  drive(rig, [ds() for _ in range(15 * HZ)])
  rig.off.step()
  monkeypatch.setattr(os.path, "exists", lambda *a: pytest.fail("the loop looked at a flag on disk"))
  drive(rig, [ds(closed=True) for _ in range(9 * HZ)])
  monkeypatch.undo()
  rig.off.step()
  live = json.loads(rig.live.read_text())
  assert live["state"] == "on" and live["stage"] == D.SOUND and live["slow"] is False
  lines = [json.loads(x) for x in rig.log.read_text().splitlines()]
  assert lines[0]["slow_off"] is True


def test_hook_shadow_writes_no_slow(rig):
  rig.flag("drowsy_shadow")
  drive(rig, [ds() for _ in range(15 * HZ)])
  drive(rig, [ds(closed=True) for _ in range(9 * HZ)])
  rig.off.step()
  assert json.loads(rig.live.read_text())["state"] == "off"


# the planner side: the guard that turns "slow" into a set speed target, fed one frame at a time

def slow_frames(g, n, slow=True, fire=100.0, v=65 * MPH, set_v=65 * MPH, cruise=True, gas=False, brake=False):
  out = []
  for _ in range(n):
    out.append(g.update(slow, fire, v, set_v, cruise, gas, brake))
  return out


def test_slow_target_is_the_set_speed_minus_10_mph_while_slow_holds_and_none_after():
  g = D.SlowGuard()
  assert slow_frames(g, 3, slow=False) == [None] * 3
  t = slow_frames(g, 5)
  assert all(x == pytest.approx(55 * MPH) for x in t)
  assert g.last == {"ev": "slow", "set_mph": 65, "target_mph": 55, "mph": 65} or g.last["ev"] == "slow"
  assert slow_frames(g, 2, slow=False) == [None, None], "eyes open 2 s: the cue ends, the target goes, ICBM brings his set speed back"


def test_slow_target_never_under_45_mph_and_never_a_raise():
  g = D.SlowGuard()
  assert slow_frames(g, 1, v=52 * MPH, set_v=52 * MPH)[0] == pytest.approx(45 * MPH)
  g = D.SlowGuard()
  assert slow_frames(g, 1, v=52 * MPH, set_v=45 * MPH) == [None], "a set speed at the floor: nothing to lower"
  g = D.SlowGuard()
  assert slow_frames(g, 1, v=60 * MPH, set_v=40 * MPH) == [None], "never a raise: the set speed is under the floor already"


def test_slow_needs_cruise_on_and_the_car_above_50_mph():
  g = D.SlowGuard()
  assert slow_frames(g, 2, cruise=False) == [None, None]
  assert slow_frames(g, 2, v=50 * MPH) == [None, None]
  assert slow_frames(g, 1, v=50.5 * MPH)[0] == pytest.approx(55 * MPH)
  g = D.SlowGuard()
  assert slow_frames(g, 1, set_v=D.V_CRUISE_UNSET_MS)[0] is None, "no set speed yet"


def test_slow_lets_go_for_this_cue_when_he_presses_a_pedal_or_changes_the_set_speed():
  g = D.SlowGuard()
  assert slow_frames(g, 2)[-1] == pytest.approx(55 * MPH)
  assert slow_frames(g, 1, gas=True) == [None] and g.last["ev"] == "let_go" and g.last["why"] == "gas"
  assert slow_frames(g, 3) == [None] * 3, "and stays let go while this cue lasts"
  assert slow_frames(g, 1, slow=False) == [None]
  assert slow_frames(g, 1, fire=200.0)[0] == pytest.approx(55 * MPH), "the next cue asks again"
  assert slow_frames(g, 1, fire=200.0, brake=True) == [None] and g.last["why"] == "brake"
  g = D.SlowGuard()
  slow_frames(g, 2)
  assert slow_frames(g, 1, set_v=70 * MPH) == [None] and g.last["why"] == "set_speed"
  assert slow_frames(g, 2, set_v=70 * MPH) == [None, None]
  g = D.SlowGuard()
  slow_frames(g, 2)
  assert slow_frames(g, 1, cruise=False) == [None] and g.last["why"] == "cruise_off"
  assert slow_frames(g, 1) == [None], "cruise back on inside the cue: he did that, it stays let go"


def test_slow_a_new_cue_inside_the_same_slow_run_rearms_on_the_fire_time():
  g = D.SlowGuard()
  slow_frames(g, 1, gas=True)
  assert slow_frames(g, 1) == [None]
  assert slow_frames(g, 1, fire=300.0)[0] == pytest.approx(55 * MPH)


def test_slow_keeps_the_target_once_asked_when_the_car_slows_under_50(tmp_path):
  """The gate is on asking: once the car is slowing (the point), the target stays until the cue ends."""
  g = D.SlowGuard()
  slow_frames(g, 1)
  assert slow_frames(g, 1, v=48 * MPH)[0] == pytest.approx(55 * MPH)


def test_drowsy_slow_reads_the_live_file_fresh_and_on_with_slow(tmp_path):
  p = str(tmp_path / "drowsy.json")
  now = [5000.0]
  s = D.DrowsySlow(p, wall=lambda: now[0])
  cs = N(cruiseState=N(enabled=True), gasPressed=False, brakePressed=False)
  assert s.update(65 * MPH, 65 * MPH, cs) is None
  D.write_live(p, {"t": now[0], "state": "on", "slow": False, "fire": 4990.0, "seq": 1})
  assert s.update(65 * MPH, 65 * MPH, cs) is None
  D.write_live(p, {"t": now[0], "state": "on", "slow": True, "fire": 4990.0, "seq": 2})
  assert s.update(65 * MPH, 65 * MPH, cs) == pytest.approx(55 * MPH)
  assert s.guard.last["ev"] == "slow"
  now[0] += D.LIVE_FRESH_S + 0.1
  assert s.update(65 * MPH, 65 * MPH, cs) is None, "dmonitoringd gone: the target goes"
  D.write_live(p, {"t": now[0], "state": "off", "slow": False, "seq": 3})
  assert s.update(65 * MPH, 65 * MPH, cs) is None
  D.write_live(p, {"t": now[0], "state": "on", "slow": True, "fire": now[0] - 5, "seq": 4})
  assert s.update(65 * MPH, 65 * MPH, N(cruiseState=N(enabled=True), gasPressed=True, brakePressed=False)) is None
  assert s.guard.last["why"] == "gas"


def test_drowsy_slow_never_raises_from_a_bad_file(tmp_path):
  p = tmp_path / "drowsy.json"
  p.write_text("{not json")
  s = D.DrowsySlow(str(p), wall=lambda: 5000.0)
  assert s.update(65 * MPH, 65 * MPH, N(cruiseState=N(enabled=True), gasPressed=False, brakePressed=False)) is None


def test_slow_plan_source_and_planner_wiring():
  capnp = (OPENPILOT / "cereal" / "custom.capnp").read_text()
  assert re.search(r"enum LongitudinalPlanSource \{[^}]*canopyDrowsySlow @5;", capnp, re.S)
  planner = (OPENPILOT / "sunnypilot" / "selfdrive" / "controls" / "lib" / "longitudinal_planner.py").read_text()
  i = planner.index("LongitudinalPlanSource.canopyDrowsySlow] = ")
  block = planner[planner.rindex("try:", 0, i):planner.index("except Exception", i)]
  assert "drowsy_slow.update(" in block and "targets[LongitudinalPlanSource.canopyDrowsySlow] = (" in block
  assert block.index("drowsy_slow.update(") < block.index("targets[LongitudinalPlanSource.canopyDrowsySlow]")
  assert planner.index("self.source = min(targets") > i, "the slow target goes in before the lowest target is picked"
  assert "a_ego)" in planner[i:i + 120], "never a brake request of its own: the target carries a_ego like canopyTurn"
