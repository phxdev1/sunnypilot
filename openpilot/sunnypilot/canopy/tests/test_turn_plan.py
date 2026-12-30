"""Tests for canopy/turn_plan.py: the planned turn from a stop. It steers only while a plan is live; everything else is logged."""
import ast
import json
import math
import os

import numpy as np
import pytest

from openpilot.sunnypilot.canopy import turn_plan as tp

LA0, LO0, DS = 33.38, -111.88, 0.5
R = 8.0


def track(x0=0.0, corner_y=0.0, side=1, r=R, before=45.0, after=40.0):
  """north up x = x0 to the corner, a turn of radius r (left for side 1), then away: xy, heading, mid on the 0.5 m grid"""
  xy, h = [], []
  arc = math.pi * r / 2
  s = -before
  while s <= arc + after + 1e-9:
    if s < 0:
      x, y, a = x0, corner_y + s, math.pi / 2
    elif s < arc:
      t = s / r
      x, y, a = x0 - side * (r - r * math.cos(t)), corner_y + r * math.sin(t), math.pi / 2 + side * t
    else:
      x, y, a = x0 - side * (r + (s - arc)), corner_y + r, math.pi / 2 + side * math.pi / 2
    xy.append((x, y))
    h.append(a)
    s += DS
  mid = int((before + arc / 2) / DS)
  return dict(r="t", xy=np.array(xy), h=np.array(h), mid=mid, tot=side * math.pi / 2)


def lib_of(*passes):
  for i, p in enumerate(passes):
    p["r"] = "d%02d" % i
  return tp.Library(list(passes), LA0, LO0, DS)


class Car:
  """A car that steers exactly as told (curvature, left negative) and reports the GPS a real one would."""

  def __init__(self, lib, x=0.0, y=-120.0, h=math.pi / 2):
    self.lib, self.x, self.y, self.h, self.t = lib, x, y, h, 0.0

  def gps(self):
    return LA0 + self.y / self.lib.my, LO0 + self.x / self.lib.mx, (90 - math.degrees(self.h)) % 360

  def go(self, plan, v, side, seconds, camera=0.0, steer=True, dt=0.05, torque=0.0, sent=None):
    evs, outs = [], []
    for _ in range(int(seconds / dt)):
      self.t += dt
      cam = camera(self) if callable(camera) else camera
      out = plan.step(self.t, v, *self.gps(), True, side, cam, 0.2, torque)
      if plan.ev:
        evs.append(dict(plan.ev))
      outs.append(out)
      if sent is not None:
        sent.append(plan.cmd)
        out = plan.cmd                                             # the car gets only what a live plan sends
      c = out if (out is not None and steer) else cam
      self.h += -c * v * dt
      self.x += v * math.cos(self.h) * dt
      self.y += v * math.sin(self.h) * dt
    return evs, outs


def lane_camera(c):
  """a camera that keeps the lane once the car is out of a left turn and facing west; before that it has nothing to say"""
  eh = tp.wrap(math.pi - c.h)
  return (-0.4 * eh + 0.03 * (R - c.y)) if abs(eh) < math.radians(30) else 0.0


def approach(car, plan, side=1, stop_y=-6.0):
  """drive up at 8 m/s with the turn asked for, slow, and stop short of the corner"""
  ev, _ = car.go(plan, 8.0, side, (stop_y - 20 - car.y) / 8.0)
  e2, _ = car.go(plan, 3.0, side, (stop_y - car.y) / 3.0)
  e3, _ = car.go(plan, 0.0, side, 3.0)
  return ev + e2 + e3


def test_from_a_stop_it_follows_his_line_round_the_corner():
  lib = lib_of(track(), track(0.3), track(-0.3))
  car, plan = Car(lib), tp.TurnPlan(lib)
  ev = approach(car, plan)
  assert [e["e"] for e in ev] == ["start", "stopped"]          # rolling under 4 m/s it starts; stopping short ends that
  ev, outs = car.go(plan, 3.0, 1, 30.0, camera=lane_camera)
  assert ev[0]["e"] == "start" and ev[0]["n"] == 3 and ev[0]["side"] == 1
  assert ev[-1]["e"] == "end" and ev[-1]["why"] == "camera"
  assert min(o for o in outs if o is not None) < -0.08          # a left is a negative command
  assert abs(tp.wrap(car.h - math.pi)) < math.radians(8)        # it came round to west
  assert abs(car.y - R) < 1.0                                   # in his lane out of the corner
  assert ev[-1]["a"] > 85                                       # and the plan kept the car through the exit (Dec 29)


def test_with_a_camera_that_asks_for_something_else_the_plan_runs_to_the_end_of_his_line():
  lib = lib_of(track(), track(0.3), track(-0.3))
  car, plan = Car(lib), tp.TurnPlan(lib)
  approach(car, plan)
  ev, _ = car.go(plan, 3.0, 1, 30.0, camera=-0.06)
  assert ev[-1]["e"] == "end" and ev[-1]["why"] == "end" and ev[-1]["d"] > 55


def test_the_plan_is_by_distance_so_a_slower_car_gets_the_same_turn():
  ends = []
  for v in (1.5, 3.5):
    lib = lib_of(track(), track(0.2))
    car, plan = Car(lib), tp.TurnPlan(lib)
    approach(car, plan)
    car.go(plan, v, 1, 60.0 / v)
    ends.append((car.y, car.h))
  assert abs(ends[0][0] - ends[1][0]) < 0.6 and abs(tp.wrap(ends[0][1] - ends[1][1])) < math.radians(5)


def test_it_keeps_the_car_through_the_exit_and_hands_back_once_his_line_is_straight():
  lib = lib_of(track(), track(0.2))
  car, plan = Car(lib), tp.TurnPlan(lib)
  approach(car, plan)
  cam = lambda c: -0.1 if abs(tp.wrap(c.h - math.pi / 2)) > math.radians(40) and abs(tp.wrap(c.h - math.pi)) > 0.05 else 0.0
  ev, outs = car.go(plan, 3.0, 1, 25.0, camera=cam)
  end = [e for e in ev if e["e"] == "end"][0]
  assert end["why"] == "camera" and end["a"] > 85              # not mid-turn, as it did before Dec 29
  assert plan.handover and plan.state == "done"


def test_the_old_mid_turn_handover_is_one_switch_away(monkeypatch):
  monkeypatch.setattr(tp, "EXIT_HOLD", False)
  lib = lib_of(track(), track(0.2))
  car, plan = Car(lib), tp.TurnPlan(lib)
  approach(car, plan)
  cam = lambda c: -0.1 if abs(tp.wrap(c.h - math.pi / 2)) > math.radians(40) and abs(tp.wrap(c.h - math.pi)) > 0.05 else 0.0
  ev, _ = car.go(plan, 3.0, 1, 10.0, camera=cam)
  end = [e for e in ev if e["e"] == "end"][0]
  assert end["why"] == "camera" and 35 < end["a"] < 80


def test_camera_disagreeing_in_sign_does_not_take_the_car_back():
  lib = lib_of(track())
  car, plan = Car(lib), tp.TurnPlan(lib)
  approach(car, plan)
  ev, _ = car.go(plan, 3.0, 1, 30.0, camera=0.1, steer=True)
  assert [e for e in ev if e["e"] == "end"][0]["why"] == "end"


def test_right_turn_is_positive_and_needs_right_passes():
  lib = lib_of(track(side=-1), track(0.2, side=-1))
  car, plan = Car(lib), tp.TurnPlan(lib)
  approach(car, plan, side=-1)
  ev, outs = car.go(plan, 3.0, -1, 12.0)
  assert ev[0]["e"] == "start" and max(o for o in outs if o is not None) > 0.08
  car2, plan2 = Car(lib), tp.TurnPlan(lib)
  ev = approach(car2, plan2, side=1)                            # a left asked for where he has only gone right
  assert [e["e"] for e in ev] == ["no_line"]
  ev, outs = car2.go(plan2, 3.0, 1, 5.0)
  assert all(o is None for o in outs)


def test_no_pass_here_means_the_camera_drives_as_today():
  lib = lib_of(track(x0=500.0))
  car, plan = Car(lib), tp.TurnPlan(lib)
  ev = approach(car, plan)
  ev2, outs = car.go(plan, 3.0, 1, 5.0)
  assert "no_line" in [e["e"] for e in ev + ev2]
  assert all(o is None for o in outs) and plan.out is None


def test_a_pass_pointing_another_way_is_not_his_line_here():
  crossing = track()
  crossing["h"] = crossing["h"] + math.radians(40)
  lib = lib_of(crossing)
  car, plan = Car(lib), tp.TurnPlan(lib)
  assert "start" not in [e["e"] for e in approach(car, plan)]


def test_above_four_metres_a_second_it_never_starts():
  lib = lib_of(track())
  car, plan = Car(lib), tp.TurnPlan(lib)
  ev, outs = car.go(plan, 6.0, 1, 25.0)
  assert ev == [] and all(o is None for o in outs)


def test_no_turn_asked_for_nothing_happens():
  lib = lib_of(track())
  car, plan = Car(lib), tp.TurnPlan(lib)
  ev = approach(car, plan, side=0)
  ev2, outs = car.go(plan, 3.0, 0, 10.0)
  assert ev + ev2 == [] and all(o is None for o in outs)


def test_the_bigger_group_of_passes_wins():
  near = [track(corner_y=0.0, r=5.0) for _ in range(1)]          # one pass into a driveway
  far = [track(x0=0.1 * k, corner_y=14.0) for k in range(4)]     # four at the corner beyond it
  lib = lib_of(*(near + far))
  car, plan = Car(lib), tp.TurnPlan(lib)
  approach(car, plan, stop_y=-8.0)
  ev, _ = car.go(plan, 3.0, 1, 1.0)
  assert ev[0]["e"] == "start" and ev[0]["n"] == 4 and ev[0]["others"] == 1


def test_no_gps_track_yet_no_plan():
  lib = lib_of(track())
  car, plan = Car(lib, y=-6.0), tp.TurnPlan(lib)
  ev, outs = car.go(plan, 0.0, 1, 2.0)
  ev2, outs2 = car.go(plan, 2.0, 1, 1.0)
  assert [e["e"] for e in ev + ev2] == ["no_place"] and all(o is None for o in outs + outs2)


def test_turn_request_dropped_before_turning_ends_the_plan():
  lib = lib_of(track())
  car, plan = Car(lib), tp.TurnPlan(lib)
  approach(car, plan, stop_y=-30.0)
  ev, _ = car.go(plan, 2.0, 1, 1.0)
  assert ev[0]["e"] == "start"
  ev, outs = car.go(plan, 2.0, 0, 5.0)
  assert [e for e in ev if e["e"] == "end"][0]["why"] == "dropped" and outs[-1] is None


def test_the_pushed_file_round_trips(tmp_path):
  p = track()
  d = dict(v=1, asof=1, la0=LA0, lo0=LO0, ds=DS, passes=[dict(r="8b", mid=p["mid"], tot=int(round(p["tot"] * 1000)),
           xy=np.round(p["xy"] * 10).astype(int).tolist(), h=np.round(p["h"] * 1000).astype(int).tolist())])
  f = tmp_path / "turn_plans.json"
  f.write_text(json.dumps(d))
  lib = tp.Library.load(str(f))
  assert len(lib.passes) == 1 and abs(lib.passes[0]["xy"] - p["xy"]).max() < 0.06
  head = dict(d)
  one = json.dumps(head.pop("passes")[0], separators=(",", ":"))
  f.write_text(json.dumps(head, separators=(",", ":"))[:-1] + ',"passes":[\n' + one + ",\n" + one + "\n]}")   # as Forge writes it
  assert json.loads(f.read_text())["passes"][1]["r"] == "8b"                 # still one JSON document
  lib2 = tp.Library.load(str(f))
  assert len(lib2.passes) == 2 and abs(lib2.passes[1]["h"] - lib.passes[0]["h"]).max() == 0
  assert tp.Library.load(str(tmp_path / "missing.json")) is None
  f.write_text("{not json")
  assert tp.Library.load(str(f)) is None


class Msg:
  def __init__(self, lat, lon, brg, fused=True):
    self.latitude, self.longitude, self.bearingDeg, self.hasFix, self.fused = lat, lon, brg, True, fused


def shadow_drive(tmp_path, lib_passes, **kw):
  f = tmp_path / "turn_plans.json"
  f.write_text(json.dumps(dict(v=1, asof=1, la0=LA0, lo0=LO0, ds=DS, passes=[
    dict(r="d%d" % i, mid=p["mid"], tot=int(round(p["tot"] * 1000)), xy=np.round(p["xy"] * 10).astype(int).tolist(),
         h=np.round(p["h"] * 1000).astype(int).tolist()) for i, p in enumerate(lib_passes)])))
  clock = [0.0]
  sh = tp.TurnPlanner(lib_path=str(f), log_path=str(tmp_path / "shadow.jsonl"), off_path=str(tmp_path / "off"),
                      steer_off_path=str(tmp_path / "steer_off"), clock=lambda: clock[0], wall=lambda: 1000.0 + clock[0],
                      threads=False, **kw)
  return sh, clock


def run_shadow(sh, clock, lib, fused=True, lat_active=False, move=3.0, torque=0.0, signal=1):
  car = Car(lib)
  rets = []
  for v, secs in ((8.0, 11.0), (3.0, 8.6), (0.0, 2.0), (move, 90.0 / move)):
    for _ in range(int(secs / 0.05)):
      clock[0] += 0.05
      rets.append(sh.frame(v, Msg(*car.gps(), fused=fused), 1, 0.0, 0.2, torque, lat_active, signal))
      c = sh.plan.out if sh.plan.out is not None else 0.0
      car.h += -c * v * 0.05
      car.x += v * math.cos(car.h) * 0.05
      car.y += v * math.sin(car.h) * 0.05
  return rets


def test_shadow_logs_the_turn_and_returns_nothing(tmp_path):
  passes = [track(), track(0.2)]
  sh, clock = shadow_drive(tmp_path, passes)
  rets = run_shadow(sh, clock, tp.Library(passes, LA0, LO0, DS))
  assert set(rets) == {None}
  recs = [json.loads(x) for x in open(tmp_path / "shadow.jsonl")]
  assert recs[0]["e"] == "loaded" and recs[0]["n"] == 2
  kinds = [r.get("e", "frames") for r in recs]
  assert kinds.count("start") == 2 and "stopped" in kinds and kinds[-2:] == ["end", "frames"]
  f = recs[-1]["f"]
  assert len(f) > 50 and all(len(row) == 10 for row in f) and min(row[3] for row in f) < -0.08
  assert all(row[9] == 0 for row in f)                             # lateral was off: nothing was sent
  assert sh.errors == 0


def test_shadow_ignores_gps_that_is_not_fused(tmp_path):
  passes = [track()]
  sh, clock = shadow_drive(tmp_path, passes)
  run_shadow(sh, clock, tp.Library(passes, LA0, LO0, DS), fused=False)
  recs = [json.loads(x) for x in open(tmp_path / "shadow.jsonl")]
  assert [r["e"] for r in recs] == ["loaded"]


def test_shadow_off_switch(tmp_path):
  (tmp_path / "off").write_text("")
  sh, clock = shadow_drive(tmp_path, [track()])
  run_shadow(sh, clock, tp.Library([track()], LA0, LO0, DS))
  assert not os.path.exists(tmp_path / "shadow.jsonl") and sh.plan.lib is None


def test_shadow_never_raises_and_gives_up_after_a_few_errors(tmp_path):
  sh, clock = shadow_drive(tmp_path, [track()])
  for _ in range(10):
    clock[0] += 0.05
    assert sh.frame("fast", object(), 1, None, 0.2) is None
  assert sh.errors == 4


def test_shadow_with_no_file_on_the_car(tmp_path):
  clock = [0.0]
  sh = tp.TurnPlanner(lib_path=str(tmp_path / "none.json"), log_path=str(tmp_path / "s.jsonl"), off_path=str(tmp_path / "off"),
                      steer_off_path=str(tmp_path / "steer_off"), clock=lambda: clock[0], wall=lambda: 5.0, threads=False)
  run_shadow(sh, clock, tp.Library([track()], LA0, LO0, DS))
  recs = [json.loads(x) for x in open(tmp_path / "s.jsonl")]
  assert recs[0]["e"] == "no_file" and all(r["e"] in ("no_file", "no_place") for r in recs) and sh.errors == 0


def test_log_stops_growing_at_the_cap(tmp_path, monkeypatch):
  monkeypatch.setattr(tp, "MAX_BYTES", 10)
  sh, clock = shadow_drive(tmp_path, [track()])
  size = os.path.getsize(tmp_path / "shadow.jsonl")
  run_shadow(sh, clock, tp.Library([track()], LA0, LO0, DS))
  assert os.path.getsize(tmp_path / "shadow.jsonl") == size


def three():
  return lib_of(track(), track(0.3), track(-0.3))


def live_start(lib, crawl=1.0):
  """up to the stop, then off at a crawl with steering allowed: the plan, the car, the start event"""
  car, plan = Car(lib), tp.TurnPlan(lib, steer=True)
  approach(car, plan)
  sent = []
  ev, _ = car.go(plan, crawl, 1, 0.5, sent=sent)
  return car, plan, ev[0], sent


def test_from_a_stop_on_three_of_his_passes_the_plan_is_live_and_what_it_sends_makes_the_turn():
  car, plan, start, sent = live_start(three())
  assert start["e"] == "start" and start["live"] is True and start["shadow"] is None
  ev, _ = car.go(plan, 3.0, 1, 30.0, sent=sent, camera=lane_camera)
  assert ev[-1]["e"] == "end" and ev[-1]["live"] is True and ev[-1]["why"] == "camera" and ev[-1]["a"] > 85
  assert min(c for c in sent if c is not None) < -0.08 and sent[-1] is None
  assert abs(tp.wrap(car.h - math.pi)) < math.radians(8) and abs(car.y - R) < 1.0


def test_shadow_plans_send_nothing():
  for lib, crawl, steer, why in ((lib_of(track(), track(0.2)), 1.0, True, "few"),          # two passes
                                 (lib_of(track(), track(), track()), 1.0, False, None)):    # steering not allowed
    car, plan = Car(lib), tp.TurnPlan(lib, steer=steer)
    approach(car, plan)
    sent = []
    ev, outs = car.go(plan, crawl, 1, 12.0, steer=False, sent=sent)
    assert ev[0]["e"] == "start" and ev[0]["live"] is False and ev[0]["shadow"] == why
    assert set(sent) == {None} and any(o is not None for o in outs)


def test_one_drive_is_not_enough_however_many_passes():
  lib = lib_of(track(), track(0.2), track(-0.2))
  for p in lib.passes:
    p["r"] = "same"
  car, plan = Car(lib), tp.TurnPlan(lib, steer=True)
  approach(car, plan)
  ev, _ = car.go(plan, 1.0, 1, 0.5)
  assert ev[0]["live"] is False and ev[0]["shadow"] == "few"


def roll_in(lib, monkey=None):
  """never stops: 8 m/s to 18 m short of the corner, then 3.5 m/s round it"""
  car, plan = Car(lib), tp.TurnPlan(lib, steer=True)
  car.go(plan, 8.0, 1, (-18.0 - car.y) / 8.0)
  sent = []
  ev, _ = car.go(plan, 3.5, 1, 20.0, sent=sent, camera=lane_camera)
  return car, ev, sent


def test_a_rolling_start_near_the_corner_is_live_and_makes_the_turn():
  car, ev, sent = roll_in(three())
  assert ev[0]["e"] == "start" and ev[0]["live"] is True and 3.0 < ev[0]["v"] < tp.START_MAX_MS and ev[0]["ahead"] < tp.LIVE_AHEAD_M
  assert min(c for c in sent if c is not None) < -0.08
  assert abs(tp.wrap(car.h - math.pi)) < math.radians(8) and abs(car.y - R) < 1.2


def test_rolling_starts_can_be_held_back_with_one_number(monkeypatch):
  monkeypatch.setattr(tp, "LIVE_START_MS", 1.5)
  car, ev, sent = roll_in(three())
  assert ev[0]["live"] is False and ev[0]["shadow"] == "rolling" and set(sent) == {None}


def test_rolling_in_from_far_back_is_shadow_until_it_is_at_the_corner():
  lib = three()
  car, plan = Car(lib), tp.TurnPlan(lib, steer=True)
  ev = approach(car, plan)                                      # under 4 m/s some 32 m back: a plan, but shadow
  assert ev[0]["e"] == "start" and ev[0]["live"] is False and ev[0]["shadow"] == "far" and ev[1]["e"] == "stopped"
  ev, _ = car.go(plan, 1.0, 1, 0.5)
  assert ev[0]["live"] is True


def test_no_signal_that_way_means_shadow():
  for signal, live in ((1, True), (0, False), (-1, False)):
    lib = three()
    car, plan = Car(lib), tp.TurnPlan(lib, steer=True)
    approach(car, plan)
    car.t += 0.05
    plan.step(car.t, 1.0, *car.gps(), True, 1, 0.0, 0.2, 0.0, signal)
    assert plan.ev["e"] == "start" and plan.ev["live"] is live and plan.ev["shadow"] == (None if live else "no_signal")


def test_stopped_in_a_queue_well_back_from_the_corner_stays_shadow():
  lib = three()
  car, plan = Car(lib), tp.TurnPlan(lib, steer=True)
  approach(car, plan, stop_y=-30.0)                             # the middle of the turn is some 36 m ahead
  ev, _ = car.go(plan, 1.0, 1, 0.5)
  assert ev[0]["e"] == "start" and ev[0]["live"] is False and ev[0]["shadow"] == "far" and ev[0]["ahead"] > tp.LIVE_AHEAD_M
  car.go(plan, 1.0, 1, 18.0)                                    # creeps up to 12 m short and stops again
  ev, _ = car.go(plan, 0.0, 1, 2.0)
  assert ev[-1]["e"] == "stopped"
  ev, _ = car.go(plan, 1.0, 1, 0.5)
  assert ev[0]["live"] is True and ev[0]["ahead"] < tp.LIVE_AHEAD_M


def test_his_hand_against_it_ends_it_at_once_and_with_it_does_not():
  car, plan, _, sent = live_start(three())
  car.go(plan, 2.0, 1, 2.0, sent=sent)
  assert sent[-1] is not None and sent[-1] < 0                   # a left: negative curvature
  ev, _ = car.go(plan, 2.0, 1, 0.5, torque=2.0, sent=sent)        # his hand helping it left: nothing ends
  assert ev == [] and sent[-1] is not None
  ev, _ = car.go(plan, 2.0, 1, 0.15, torque=-2.0, sent=sent)      # against it, but not yet for HAND_S
  assert ev == [] and sent[-1] is not None
  ev, _ = car.go(plan, 2.0, 1, 0.2, torque=-2.0, sent=sent)
  assert ev[0]["e"] == "end" and ev[0]["why"] == "hand" and sent[-1] is None
  ev, _ = car.go(plan, 2.0, 1, 5.0, sent=sent)                    # and it does not come back on this turn
  assert ev == [] and set(sent[-90:]) == {None}


def test_a_light_hand_does_not_end_it():
  car, plan, _, sent = live_start(three())
  ev, _ = car.go(plan, 2.0, 1, 3.0, torque=-1.0, sent=sent)
  assert ev == [] and sent[-1] is not None


def test_a_car_that_is_not_following_the_plan_is_let_go():
  car, plan, _, sent = live_start(three())
  ev, _ = car.go(plan, 2.0, 1, 12.0, steer=False)                 # goes straight on whatever the plan says
  assert ev[0]["e"] == "end" and ev[0]["why"] == "off_line" and plan.cmd is None


def test_too_fast_and_it_fades_out_in_half_a_second():
  car, plan, _, sent = live_start(three())
  n = len(sent)
  ev, _ = car.go(plan, 8.5, 1, 1.0, sent=sent)
  assert ev[0]["e"] == "end" and ev[0]["why"] == "fast" and sent[-1] is None
  held = [c for c in sent[n:] if c is not None]
  assert 0.3 < len(held) * 0.05 <= tp.FAST_FADE_S + 0.11          # it lets go over FAST_FADE_S, never at a step


def test_planner_sends_only_with_lateral_on_and_logs_what_it_sent(tmp_path):
  passes = [track(), track(0.3), track(-0.3)]
  sh, clock = shadow_drive(tmp_path, passes)
  rets = run_shadow(sh, clock, tp.Library(passes, LA0, LO0, DS), lat_active=True, move=1.2)
  sent = [x for x in rets if x is not None]
  assert len(sent) > 50 and min(sent) < -0.08 and all(abs(x) <= tp.CURV_MAX for x in sent)
  recs = [json.loads(x) for x in open(tmp_path / "shadow.jsonl")]
  starts = [x for x in recs if x.get("e") == "start"]
  assert [x["live"] for x in starts] == [False, True]             # rolling in, then from the stop
  f = recs[-1]["f"]
  assert all(row[9] == 1 for row in f)
  sh2, clock2 = shadow_drive(tmp_path, passes)
  assert set(run_shadow(sh2, clock2, tp.Library(passes, LA0, LO0, DS), lat_active=False, move=1.2)) == {None}


def test_steer_off_switch_keeps_it_to_logging(tmp_path):
  (tmp_path / "steer_off").write_text("")
  passes = [track(), track(0.3), track(-0.3)]
  sh, clock = shadow_drive(tmp_path, passes)
  rets = run_shadow(sh, clock, tp.Library(passes, LA0, LO0, DS), lat_active=True, move=1.2)
  assert set(rets) == {None}
  recs = [json.loads(x) for x in open(tmp_path / "shadow.jsonl")]
  assert [x["live"] for x in recs if x.get("e") == "start"] == [False, False] and len(recs[-1]["f"]) > 50


def test_modeld_sends_it_only_when_the_planner_returns_something():
  """In modeld the planner is built once; its one frame() call sits in a try, and the camera's action is replaced
  only inside `if _tp is not None`, keeping the camera's acceleration and stop."""
  here = os.path.dirname(os.path.abspath(__file__))
  src = open(os.path.join(here, "..", "..", "..", "selfdrive", "modeld", "modeld.py")).read()
  tree = ast.parse(src)
  assert len([n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "TPS"]) == 2
  tries = [n for n in ast.walk(tree) if isinstance(n, ast.Try) and "TPS.frame(" in ast.get_source_segment(src, n)]
  assert len(tries) == 1
  body = ast.get_source_segment(src, tries[0])
  assert body.count("TPS.frame(") == 1 and "_tp = TPS.frame(" in body and "if _tp is not None:" in body
  assert "desiredAcceleration=action.desiredAcceleration" in body and "shouldStop=action.shouldStop" in body
  assert isinstance(tries[0].handlers[0].type, ast.Name) and tries[0].handlers[0].type.id == "Exception"
  after = src[src.index(body) + len(body):]
  assert after.lstrip().startswith("prev_action = action") and "_tp" not in after


def test_the_module_imports_nothing_from_the_car():
  here = os.path.dirname(os.path.abspath(__file__))
  tree = ast.parse(open(os.path.join(here, "..", "turn_plan.py")).read())
  mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | \
         {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
  assert mods <= {"json", "math", "os", "queue", "threading", "time", "numpy"}
