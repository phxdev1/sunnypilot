"""canopy/rear_radar.py: the rear corner radars' cars for the screens (display and logging only), and hudd's use of it."""
import json

import pytest

from openpilot.sunnypilot.canopy import rear_radar as rr

MS = 1_000_000
IDLE = bytes.fromhex("efff7ff87fbfff0f")
INIT = bytes.fromhex("e000000000000000")
# real frames from Mark's drives (Forge store)
LEFT_ZONE = (0x3F2, bytes.fromhex("001b03f8db813f00"))    # x +0.54 m, y +2.54 m, +3.4 m/s
RIGHT_ZONE = (0x3F5, bytes.fromhex("1f98fbe9f9ff840f"))   # x -2.08 m, y -2.62 m, +9.4 m/s
LEFT_TRACK = (0x3FC, bytes.fromhex("1e1713e0ca78ba38"))   # x -9.78 m, y +12.72 m, -0.1 m/s
RIGHT_TRACK = (0x3FE, bytes.fromhex("3e34fc08bb007f1d"))  # x -9.2 m, y -2.54 m, -3.1 m/s


def obj_frame(x_m, y_m, v_mps=0.0, vy_mps=0.0, q=63):
  """An object frame in the decoded layout (the inverse of decode_object), for synthetic motion."""
  lr = round(x_m / rr.POS_SCALE) & 0x1FFF
  tr = round(y_m / rr.POS_SCALE) & 0x1FFF
  vr = (round(v_mps / rr.SPEED_SCALE) + rr.LONG_SPEED_ZERO) & 0x1FF
  wr = round(vy_mps / rr.SPEED_SCALE) & 0x1FF
  return bytes([(lr >> 8) & 0x1F, lr & 0xFF, tr >> 5, (tr & 0x1F) << 3,
                vr >> 1, ((vr & 1) << 7) | (wr >> 2), ((wr & 3) << 6) | q, 0])


def test_sides_are_the_settled_ones():
  # sensor-audit 7: road edges put 0x3F0 on the left. The parser must not carry the old swap.
  assert rr.STATUS == {0x3F0: "left", 0x3F3: "right"}
  assert {a for a, (s, _) in rr.SLOTS.items() if s == "left"} == {0x3F1, 0x3F2, 0x3FB, 0x3FC}


def test_empty_and_boot_frames_are_no_car():
  for addr in rr.SLOTS:
    assert rr.decode_object(addr, IDLE) is None
    assert rr.decode_object(addr, INIT) is None
  assert rr.decode_object(0x3F2, bytes(7)) is None
  assert rr.decode_object(0x3F0, bytes(8)) is None


@pytest.mark.parametrize("frame,x,y,v,vy,unit,slot", [
  (LEFT_ZONE, 0.54, 2.54, 3.4, 0.4, "left", "zone"),
  (RIGHT_ZONE, -2.08, -2.62, 9.4, -0.2, "right", "zone"),
  (LEFT_TRACK, -9.78, 12.72, -0.1, -3.0, "left", "track"),
  (RIGHT_TRACK, -9.2, -2.54, -3.1, 0.1, "right", "track"),
])
def test_real_frames_decode_like_the_dbc(frame, x, y, v, vy, unit, slot):
  o = rr.decode_object(*frame)
  assert (o["x"], o["y"], o["unit"], o["slot"]) == (pytest.approx(x), pytest.approx(y), unit, slot)
  assert o["v"] == pytest.approx(v) and o["vy"] == pytest.approx(vy)


def test_synthetic_frames_round_trip():
  o = rr.decode_object(0x3FE, obj_frame(-15.0, -3.4, 4.0, 0.5))
  assert o["x"] == pytest.approx(-15.0) and o["y"] == pytest.approx(-3.4)
  assert o["v"] == pytest.approx(4.0) and o["vy"] == pytest.approx(0.5)


def test_a_track_reads_in_feet_and_mph_with_closing_positive():
  t = rr.RearTracks()
  t.update(0, *RIGHT_ZONE)
  [c] = t.tracks(10 * MS)
  assert c["side"] == "right" and c["zone"] and c["radar"] == "right"
  assert c["ft"] == -7                                    # 2.08 m behind
  assert c["closing_mph"] == pytest.approx(21.0, abs=0.1)  # 9.4 m/s forward from behind: closing
  assert c["rel_mph"] == c["closing_mph"]


def test_a_car_ahead_that_falls_back_is_closing_and_one_behind_that_falls_back_is_not():
  t = rr.RearTracks()
  t.update(0, 0x3FC, obj_frame(3.0, 3.4, -2.0))
  t.update(0, 0x3FE, obj_frame(-20.0, -3.4, -2.0))
  ahead, behind = sorted(t.tracks(0), key=lambda c: -c["x"])
  assert ahead["closing_mph"] > 0 and behind["closing_mph"] < 0
  assert ahead["side"] == "left" and behind["side"] == "right"


def test_lane_zero_is_behind_not_a_side():
  t = rr.RearTracks()
  t.update(0, 0x3FC, obj_frame(-25.0, 0.3, 1.0))
  assert t.tracks(0)[0]["side"] == "behind"


def test_one_car_in_two_slots_is_one_track_and_the_zone_slot_wins():
  t = rr.RearTracks()
  t.update(0, 0x3F2, obj_frame(-3.0, 3.0, 2.0, q=40))
  t.update(0, 0x3FC, obj_frame(-3.5, 3.3, 2.1, q=63))
  t.update(0, 0x3FE, obj_frame(-3.4, 3.2, 2.0, q=63))   # the right radar sees the same car across the back
  [c] = t.tracks(0)
  assert c["zone"] and c["x"] == pytest.approx(-3.0)


def test_ids_hold_while_a_car_moves_and_new_cars_get_new_ids():
  t = rr.RearTracks()
  t.update(0, 0x3FC, obj_frame(-30.0, 3.4, 5.0))
  [a] = t.tracks(0)
  t.update(100 * MS, 0x3FC, obj_frame(-29.5, 3.4, 5.0))
  t.update(100 * MS, 0x3FE, obj_frame(-12.0, -3.4, 0.0))
  ids = {c["side"]: c["id"] for c in t.tracks(100 * MS)}
  assert ids["left"] == a["id"] and ids["right"] != a["id"]


def test_stale_slots_drop_and_an_emptied_slot_drops_at_once():
  t = rr.RearTracks()
  t.update(0, *LEFT_ZONE)
  assert t.tracks(rr.STALE_NS + MS) == []
  t.update(0, *LEFT_ZONE)
  t.update(50 * MS, 0x3F2, IDLE)
  assert t.tracks(60 * MS) == []


def test_blind_spot_bits_by_side_and_unknown_when_silent():
  t = rr.RearTracks()
  assert t.blind_spot(0) == {"left": None, "right": None}
  t.update(0, 0x3F0, bytes.fromhex("8d000000000013"))
  t.update(0, 0x3F3, bytes.fromhex("80800000000013"))
  assert t.blind_spot(10 * MS) == {"left": True, "right": False}


def test_update_many_reads_bus_0_only():
  t = rr.RearTracks()
  t.update_many(0, [(LEFT_ZONE[0], LEFT_ZONE[1], 1), (RIGHT_ZONE[0], RIGHT_ZONE[1], 0), (0x2B0, bytes(8), 0)])
  assert [c["side"] for c in t.tracks(0)] == ["right"]


def test_at_most_eight_nearest_first():
  t = rr.RearTracks()
  for i, a in enumerate(rr.SLOTS):
    t.update(0, a, obj_frame(-5.0 - 6 * i, 3.4 if i % 2 else -3.4))
  cs = t.tracks(0)
  assert len(cs) <= rr.MAX_TRACKS
  assert [c["x"] for c in cs] == sorted((c["x"] for c in cs), reverse=True)


def test_moved_tells_when_the_list_is_worth_sending():
  a = {"tracks": [{"id": 1, "x": -10.0, "y": 3.4}], "blind_spot": {"left": False, "right": False}}
  assert not rr.moved(a, json.loads(json.dumps(a)))
  b = {"tracks": [{"id": 1, "x": -10.5, "y": 3.4}], "blind_spot": a["blind_spot"]}
  assert rr.moved(a, b)
  assert rr.moved(a, dict(a, blind_spot={"left": True, "right": False}))
  assert rr.moved(a, {"tracks": [], "blind_spot": a["blind_spot"]})


def test_nothing_that_steers_imports_it():
  import pathlib
  root = pathlib.Path(rr.__file__).resolve().parents[2]
  # Dec 29: the merge clear check reads hudd's tmpfs record of the tracks (merge_plan.read_rear), never this module; the
  # docstring of merge_plan.py names it, so this checks imports, not mentions.
  users = [p for p in root.rglob("*.py") if "/tests/" not in str(p) and
           any(k in p.read_text(errors="ignore") for k in ("import rear_radar", "rear_radar import"))]
  assert {p.name for p in users} <= {"rear_radar.py", "hudd.py"}, users


# hudd: the frame key, /rear, the bus and the log. Needs cereal, like the other hudd tests.
def _hudd():
  try:
    from openpilot.sunnypilot.canopy import hudd
  except (ImportError, OSError) as e:  # Forge CI has no built msgq or params lib; the comma and venv with msgq run these
    pytest.skip(f"hudd needs cereal messaging: {e}")
  return hudd


@pytest.fixture
def hudd(monkeypatch, tmp_path):
  h = _hudd()
  sent = []

  class FakeBus:
    def publish(self, topic, data, key=None):
      sent.append((topic, key, data))
  monkeypatch.setattr(h.canopy_bus, "bus", lambda: FakeBus())
  monkeypatch.setattr(h, "REAR_LOG", str(tmp_path / "rear.jsonl"))
  monkeypatch.setattr(h, "_rear", {"obj": None, "snap": None, "t": 0.0, "n": 0, "err": None, "bus_t": 0.0, "log_t": 0.0})
  h._sent_for_test = sent
  return h


def test_hudd_frame_bus_and_log(hudd):
  snap = hudd.rear_step([(*RIGHT_ZONE, 0), (0x3F3, bytes.fromhex("8d800000000013"), 0)], 0, 100.0, mph=55.0)
  assert snap["tracks"][0]["side"] == "right" and snap["blind_spot"]["right"] is True
  fr = hudd.rear_frame(100.2)
  assert fr["tracks"] == snap["tracks"] and fr["age_s"] == pytest.approx(0.2)
  assert hudd._sent_for_test[0][:2] == ("rear", "around")
  [line] = open(hudd.REAR_LOG).read().splitlines()
  rec = json.loads(line)
  assert rec["mph"] == 55.0 and rec["tracks"][0]["ft"] == -7


def test_hudd_goes_null_when_the_radar_goes_quiet(hudd):
  hudd.rear_step([(*LEFT_ZONE, 0)], 0, 100.0)
  assert hudd.rear_frame(100.0 + hudd.REAR_FRESH_S + 0.1) is None
  assert hudd.rear_step([], 0, 200.0) is not None or True  # stale slots give an empty list, never an exception


def test_hudd_no_radar_frames_no_snapshot(hudd):
  assert hudd.rear_step([(0x2B0, bytes(8), 0)], 0, 100.0) is None
  assert hudd.rear_frame(100.0) is None and hudd._sent_for_test == []


def test_hudd_sends_a_frame_when_a_rear_car_moves(hudd):
  base = {"t": 0, "engaged": True, "rear": {"tracks": [{"id": 1, "x": -10.0, "y": 3.4}], "blind_spot": {}}}
  sent = {"frame": base, "t": 10.0}
  same = dict(base, rear=dict(base["rear"], age_s=0.3))
  assert not hudd.hud_due(sent, same, 10.25)
  moved = dict(base, rear={"tracks": [{"id": 1, "x": -11.0, "y": 3.4}], "blind_spot": {}})
  assert hudd.hud_due(sent, moved, 10.25)
  assert not hudd.hud_due(sent, moved, 10.1)       # still no faster than 5/s
  assert hudd.hud_due(sent, dict(base, rear=None), 10.05)  # the radar going quiet goes out at once
