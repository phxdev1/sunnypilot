"""Canopy merge plan (Mark, Dec 24: "Do we plan a merge before we attempt it?"). Pure module: every verdict from
its inputs, failing closed on what is missing, and never blocking a freeway change on rear data it does not have."""
import json
import os

import pytest

from openpilot.sunnypilot.canopy import merge_plan as mp
from openpilot.sunnypilot.canopy.merge_plan import plan, read_rear, RearWriter, MergeLive, read_merge

MPH = 0.44704
CLEAR_LANES = {"n": 1, "conf": 0.9, "edge": False, "map_n": None}


def go(**kw):
  args = dict(side="right", v_ego=40 * MPH, lanes=CLEAR_LANES, blind_spot=(False, False), rear={"tracks": []},
              route=None, brake=False, accel=0.0)
  args.update(kw)
  return plan(**args)


def track(x, y, closing):
  return {"x": x, "y": y, "v": closing}


def test_everything_clear_is_go():
  p = go()
  assert (p["verdict"], p["why"]) == ("go", "ok")
  assert p["lanes_to_go"] == 1 and p["closing"]["n"] == 0


def test_under_25_mph_is_no():
  assert go(v_ego=20 * MPH)["why"] == "speed" and go(v_ego=20 * MPH)["verdict"] == "no"


def test_road_edge_on_that_side_is_no_even_with_lanes_counted():
  p = go(lanes={"n": 1, "conf": 0.9, "edge": True, "map_n": None})
  assert (p["verdict"], p["why"]) == ("no", "edge")


def test_no_lane_on_that_side_is_no():
  assert go(lanes={"n": 0, "conf": 0.9, "edge": False, "map_n": None})["why"] == "no_lane"


def test_unknown_lanes_pass_on_the_freeway_rule_and_fail_when_lanes_are_required():
  unknown = {"n": None, "conf": 0.0, "edge": False, "map_n": None}
  assert go(lanes=unknown)["verdict"] == "go"
  assert go(lanes=unknown, require_lanes=True)["why"] == "lanes_unknown"
  weak = {"n": 2, "conf": 0.2, "edge": False, "map_n": None}
  assert go(lanes=weak, require_lanes=True)["why"] == "lanes_unknown"


def test_camera_and_map_disagreeing_is_no():
  assert go(lanes={"n": 2, "conf": 0.9, "edge": False, "map_n": 0})["why"] == "lanes_disagree"
  assert go(lanes={"n": 0, "conf": 0.9, "edge": False, "map_n": 2})["why"] in ("no_lane", "lanes_disagree")
  assert go(lanes={"n": None, "conf": 0.0, "edge": False, "map_n": 0})["why"] == "no_lane"


def test_a_car_in_the_blind_spot_on_the_change_side_is_wait_and_the_far_side_is_not():
  # Dec 29: the sides are settled (aea12d54f), only the change's own side counts
  p = go(side="right", blind_spot=(False, True))
  assert (p["verdict"], p["why"]) == ("wait", "blind_spot")
  assert go(side="right", blind_spot=(True, False))["verdict"] == "go"
  assert go(side="left", blind_spot=(True, False))["why"] == "blind_spot"
  assert go(side="left", blind_spot=(False, True))["verdict"] == "go"


def test_a_car_closing_fast_behind_in_the_next_lane_is_wait():
  p = go(rear={"tracks": [track(-20.0, -3.2, 10.0)]})   # 20 m back, 10 m/s closing: 2 s to our bumper
  assert (p["verdict"], p["why"]) == ("wait", "rear_closing")
  assert p["closing"]["tta_s"] == pytest.approx(2.0) and p["closing"]["n"] == 1


def test_a_car_right_behind_in_the_next_lane_is_wait_even_if_not_closing():
  p = go(rear={"tracks": [track(-3.0, -3.2, -1.0)]})
  assert (p["verdict"], p["why"]) == ("wait", "rear_close")


def test_the_far_side_rear_band_does_not_count():
  # radar y + is left: a car behind on the LEFT does not hold a RIGHT change (and the other way round)
  assert go(side="right", rear={"tracks": [track(-3.0, 3.2, -1.0), track(-20.0, 3.2, 10.0)]})["verdict"] == "go"
  assert go(side="left", rear={"tracks": [track(-3.0, -3.2, -1.0)]})["verdict"] == "go"
  assert go(side="left", rear={"tracks": [track(-3.0, 3.2, -1.0)]})["why"] == "rear_close"


def test_a_car_beside_or_ahead_in_the_next_lane_inside_the_radar_reach_is_wait():
  # ahead of the bumper (x > 0): beside us inside GAP_MIN_M, or falling back onto us inside TTA_MIN_S
  p = go(rear={"tracks": [track(3.0, -3.2, 2.0)]})
  assert (p["verdict"], p["why"]) == ("wait", "ahead_close") and p["closing"]["ahead_m"] == 3.0
  p = go(rear={"tracks": [track(8.0, -3.2, -4.0)]})   # 8 m ahead, falling back 4 m/s: 2 s
  assert (p["verdict"], p["why"]) == ("wait", "ahead_closing")
  assert go(rear={"tracks": [track(8.0, -3.2, 2.0)]})["verdict"] == "go"     # pulling away
  assert go(rear={"tracks": [track(11.0, -3.2, -1.0)]})["verdict"] == "go"   # 11 s away


def test_clear_alone_matches_the_plan():
  from openpilot.sunnypilot.canopy.merge_plan import clear
  assert clear("right", (False, False), {"tracks": []})[0] is None
  assert clear("right", (False, True), {"tracks": []})[0] == "blind_spot"
  assert clear("right", (False, False), {"tracks": [track(-3.0, -3.2, 0.0)]})[0] == "rear_close"
  why, closing, state = clear("right", (False, False), None)
  assert why is None and state == "unknown"
  assert clear("right", (False, False), {"tracks": [{"x": "bad"}]})[0] == "error"


def test_rear_tracks_that_do_not_matter_are_ignored():
  tracks = [track(-20.0, 0.3, 10.0),     # our own lane
            track(15.0, -3.2, 10.0),     # ahead
            track(-20.0, -7.0, 10.0),    # two lanes over
            track(-20.0, -3.2, 2.0)]     # closing slowly: 10 s away
  p = go(rear={"tracks": tracks})
  assert p["verdict"] == "go" and p["closing"]["n"] == 2 and p["closing"]["tta_s"] == pytest.approx(10.0)
  assert p["closing"]["ahead_m"] == 15.0


def test_unknown_rear_data_falls_back_to_the_blind_spot_rule():
  p = go(rear=None)
  assert p["verdict"] == "go" and p["closing"]["n"] is None and p["rear"] == "unknown"
  assert go(rear=None, blind_spot=(False, True))["why"] == "blind_spot"


def test_a_turn_closer_than_the_change_needs_is_no():
  v = 40 * MPH
  need = v * (mp.PAUSE_S + mp.CHANGE_S_CITY)
  p = go(v_ego=v, route={"next_m": need - 1.0, "kind": "turn"})
  assert (p["verdict"], p["why"]) == ("no", "turn_ahead")
  assert p["need_m"] == pytest.approx(need, abs=0.1) and p["room_m"] == pytest.approx(need - 1.0, abs=0.1)
  assert go(v_ego=v, route={"next_m": need + 1.0, "kind": "turn"})["verdict"] == "go"


def test_freeway_changes_use_their_own_measured_duration():
  v = 65 * MPH
  assert go(v_ego=v, route={"next_m": 1000.0, "kind": "exit"})["need_m"] == pytest.approx(v * (mp.PAUSE_S + mp.CHANGE_S_FWY), abs=0.1)


def test_brake_and_hard_slowing_are_no():
  assert go(brake=True)["why"] == "brake"
  assert go(accel=-1.5)["why"] == "slowing"


def test_a_no_beats_a_wait():
  p = go(brake=True, blind_spot=(True, True))
  assert p["verdict"] == "no"


def test_bad_inputs_fail_closed():
  p = go(rear={"tracks": [{"x": "junk"}]}, lanes={"n": "two"})
  assert p["verdict"] == "no" and p["why"] in ("error", "lanes_disagree", "no_lane")


# --- the rear tracks record, hudd -> modeld --------------------------------------------------------------------

def test_read_rear_missing_stale_bad_and_fresh(tmp_path):
  path = str(tmp_path / "rear_tracks")
  assert read_rear(path, now=10.0) == (None, "missing")
  with open(path, "w") as f:
    f.write("{not json")
  assert read_rear(path, now=10.0) == (None, "bad")
  w = RearWriter(path=path, clock=lambda: 9.0)
  w.publish([{"x": -10.0, "y": -3.0, "v": 2.0, "side": "right"}])
  assert read_rear(path, now=9.0 + mp.REAR_STALE_S + 0.1) == (None, "stale")
  rec, why = read_rear(path, now=9.2)
  assert why == "ok" and rec["tracks"][0]["x"] == -10.0 and rec["t"] == 9.0


def test_rear_writer_never_raises():
  RearWriter(path="/proc/nope/rear_tracks").publish([{"x": 1.0, "y": 1.0, "v": 0.0}])


# --- the merge record, modeld -> hudd -> Nav --------------------------------------------------------------------

def test_merge_live_record_and_staleness(tmp_path):
  path = str(tmp_path / "merge.json")
  live = MergeLive(path=path, wall=lambda: 100.0)
  live.publish(ready={"left": {"ok": False, "why": "edge"}, "right": {"ok": True, "why": "ok"}},
               auto={"ok": True, "side": "right", "lanes": 2, "why": "ok"},
               plan={"id": 3, "side": "right", "phase": "pause", "lanes_left": 2, "left_s": 1.3, "why": None})
  d = read_merge(path, wall=101.0)
  assert d["t"] == 100.0 and d["ready"]["right"]["ok"] and d["auto"]["lanes"] == 2 and d["plan"]["phase"] == "pause"
  assert read_merge(path, wall=100.0 + mp.MERGE_STALE_S + 0.1) is None
  assert read_merge(str(tmp_path / "none.json"), wall=101.0) is None


def test_every_why_code_has_plain_text():
  for code in mp.WHY_CODES:
    assert isinstance(mp.WHY_TEXT.get(code), str) and mp.WHY_TEXT[code] and "\u2014" not in mp.WHY_TEXT[code]


# --- the blinker lamp (CAN 0x60D byte 1 bits 5 and 6) and the Nav view hudd serves -----------------------------

def test_lamp_tracker_follows_the_flashing_bits():
  lt = mp.LampTracker()
  assert lt.view(now=0.0) == {"on": False, "t": None, "period_s": mp.LAMP_PERIOD_S}
  lt.update(0x60D, bytes([0, 0x20, 0, 0, 0, 0, 0, 0]), now=10.0)     # left lamp lit
  assert lt.view(now=10.1) == {"on": True, "t": 10.0, "period_s": mp.LAMP_PERIOD_S}
  lt.update(0x60D, bytes([0, 0x20, 0, 0, 0, 0, 0, 0]), now=10.2)     # still lit: no new edge
  assert lt.view(now=10.3)["t"] == 10.0
  lt.update(0x60D, bytes([0, 0x00, 0, 0, 0, 0, 0, 0]), now=10.35)    # dark
  assert lt.view(now=10.4) == {"on": False, "t": 10.35, "period_s": mp.LAMP_PERIOD_S}
  lt.update(0x60D, bytes([0, 0x40, 0, 0, 0, 0, 0, 0]), now=10.7)     # right lamp lit
  assert lt.view(now=10.8)["on"] and lt.view(now=10.8)["t"] == 10.7
  lt.update(0x123, bytes([0, 0x40, 0, 0, 0, 0, 0, 0]), now=10.9)     # another frame: ignored
  assert lt.view(now=10.95)["t"] == 10.7
  assert lt.view(now=10.7 + mp.LAMP_STALE_S + 0.1) == {"on": False, "t": None, "period_s": mp.LAMP_PERIOD_S}


def test_merge_view_joins_the_record_and_the_lamp(tmp_path):
  path = str(tmp_path / "merge.json")
  lt = mp.LampTracker()
  assert mp.merge_view(path, lt, wall=5.0, now=5.0) is None
  MergeLive(path=path, wall=lambda: 5.0).publish(ready={"left": {"ok": True, "why": "ok"}, "right": {"ok": True, "why": "ok"}},
                                                 auto={"ok": False, "side": None, "lanes": 0, "why": "no_route"}, plan=None)
  lt.update(0x60D, bytes([0, 0x40, 0, 0, 0, 0, 0, 0]), now=4.9)
  v = mp.merge_view(path, lt, wall=5.5, now=5.0)
  assert v["ready"]["left"]["ok"] and v["plan"] is None and v["lamp"] == {"on": True, "t": 4.9, "period_s": mp.LAMP_PERIOD_S}
  assert mp.merge_view(path, lt, wall=5.0 + mp.MERGE_STALE_S + 0.1, now=5.0) is None
