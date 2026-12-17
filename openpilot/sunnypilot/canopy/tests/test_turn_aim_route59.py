"""Route 59 (Dec 10) turns replayed through turn_finish and Boost (drives/diag/turn-aim-0059/FINDINGS.md).

Desire is rebuilt the way sunnypilot's lane turn gives it: the blinker's side while the car is under LaneTurnValue.
The drive ran LaneTurnValue 5; the release rule is also checked at 19 (the default, and what Dec 9 ran), where a
desire that is not ended by the turn itself runs until the blinker goes off.
"""
import json
import math
import os

import pytest

from openpilot.sunnypilot.canopy import boost as bm
from openpilot.sunnypilot.canopy import turn_finish as tfm
from openpilot.sunnypilot.canopy.turn_phase import TurnPhaseWriter

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "route59_turns.json")
with open(FIXTURE) as _f:
  DATA = json.load(_f)
TURNS = {t["name"]: t for t in DATA["turns"]}
DT = DATA["dt"]
MPH = 0.44704


@pytest.fixture(autouse=True)
def _no_decision_log(monkeypatch):
  monkeypatch.setattr(tfm, "_learn", None)


def frames(turn):
  for t, v, a, yaw, lb, rb, pressed, torque, lat, lane_turn in turn["rows"]:
    yield dict(t=t, v=v, a=a, yaw=yaw, lb=bool(lb), rb=bool(rb), pressed=bool(pressed), torque=torque, lat=bool(lat))


def blinker(turn, f):
  return f["lb"] if turn["side"] > 0 else f["rb"]


def replay(turn, ltv_mph, flip=True, on_frame=None):
  """Run turn_finish over the turn. Returns (release time, why, true heading at release, list of (t, heading, phase))."""
  tf = tfm.TurnFinish(DT)
  side = turn["side"]
  heading = 0.0
  release = why = h_release = None
  trace = []
  for f in frames(turn):
    yaw_left = tfm.model_yaw_left(f["yaw"])
    heading += math.degrees(yaw_left) * side * DT
    src = side if blinker(turn, f) and f["v"] < ltv_mph * MPH else 0
    y = yaw_left if flip else f["yaw"]
    suppressed = tf.update(src, y, blinker(turn, f), target=lambda s: (turn["target"], turn["source"]), v_ego=f["v"])
    desire = src != 0 and not suppressed
    if suppressed and src != 0 and release is None:
      release, why, h_release = f["t"], tf.why, heading
    trace.append((f["t"], heading, tf.phase))
    if on_frame:
      on_frame(f, tf, desire)
  return release, why, h_release, trace


def reach_time(turn, deg):
  side, h = turn["side"], 0.0
  for f in frames(turn):
    h += math.degrees(tfm.model_yaw_left(f["yaw"])) * side * DT
    if h >= deg:
      return f["t"]
  return None


def blinker_off(turn):
  return next(f["t"] for f in frames(turn) if not blinker(turn, f))


# ---- the release rule ----

def test_the_model_yaw_is_right_positive_in_the_log():
  """The cause: modelV2.orientationRate.z is positive in a right turn; turn_finish needs left positive."""
  rows = TURNS["right_1170"]["rows"]
  assert sum(r[3] for r in rows) > 0           # a right turn, summed as logged
  assert sum(tfm.model_yaw_left(r[3]) for r in rows) < 0


@pytest.mark.parametrize("name", list(TURNS))
def test_the_shipped_sign_never_ends_a_turn_by_rotation(name):
  release, why, _, _ = replay(TURNS[name], 19.0, flip=False)
  assert why not in ("done", "unwinding")


def test_red_light_wait_no_longer_times_out():
  """The live 12 s timeout (327.8 s): stopped 11.6 s with the blinker on, then the turn ran with no desire."""
  turn = TURNS["red_light_right"]
  release, why, _, _ = replay(turn, DATA["lane_turn_value_mph"])
  assert why != "timeout"
  release, why, h, _ = replay(turn, 19.0)
  assert why in ("done", "unwinding") and release > 329.0          # after the car started round, not at the light
  assert h >= turn["target"] - tfm.FINISH_MARGIN_DEG - 1.0


@pytest.mark.parametrize("name", ["red_light_right", "right_293", "left_812", "right_1144", "right_1170"])
def test_release_comes_with_the_turn_not_the_blinker(name):
  turn = TURNS[name]
  release, why, h, _ = replay(turn, 19.0)
  assert why in ("done", "unwinding")
  done_deg = tfm.limits(turn["target"], turn["source"])[0]
  assert release <= reach_time(turn, done_deg) + 0.3                 # on time: as the car points down the exit
  assert release < blinker_off(turn)                                  # and before the blinker would have ended it
  assert h <= turn["target"] + 2.0                                    # never held past the turn's own size


# ---- the Boost phase gate ----

class FrameCS:
  def __init__(self, f, driver=True):
    self.vEgo = self.vEgoRaw = f["v"]
    self.aEgo = f["a"]
    self.steeringPressed = f["pressed"] if driver else False
    self.steeringTorque = f["torque"] if driver else 0.0
    self.steerFaultTemporary = False


def boost_over(tmp_path, turn, driver):
  (tmp_path / "boost_level").write_text("3")
  clock = [1000.0]
  target = type("T", (), {"LKAS_MAX_TORQUE": 1.0})
  b = bm.Boost(cfg_path=str(tmp_path / "boost_level"), legacy_cfg_path=None, log_path=str(tmp_path / "boost.jsonl"),
               target=target, latch_path=str(tmp_path / "latch"), phase_path=str(tmp_path / "turn_phase"),
               clock=lambda: clock[0])
  writer = TurnPhaseWriter(str(tmp_path / "turn_phase"), clock=lambda: clock[0])
  boosted = []

  def on_frame(f, tf, desire):
    writer.publish(tf.episode, tf.side, tf.phase, tf.target, tf.source, tf.heading, desire)
    for _ in range(int(round(DT / 0.01))):     # card runs 5 frames per model frame
      clock[0] += 0.01
      b.update(FrameCS(f, driver), True)
      bm.expire_grant(b, clock[0])
      boosted.append((f["t"], tf.heading, tf.phase, target.LKAS_MAX_TORQUE))

  replay(turn, 19.0, on_frame=on_frame)
  return boosted, b


def test_boost_only_on_the_way_in(tmp_path):
  turn = TURNS["right_1144"]
  boosted, _ = boost_over(tmp_path, turn, driver=False)
  on = [x for x in boosted if x[3] > 1.0]
  assert on, "a known map turn's entry earns Boost"
  assert all(x[3] == 1.5 for x in on)
  assert all(x[2] == "entry" and x[1] < tfm.ENTRY_FRAC * turn["target"] for x in on)
  last_on = on[-1][0]
  assert all(x[3] == 1.0 for x in boosted if x[0] > last_on + 0.06)   # stock from there to the end of the turn
  events = [json.loads(x) for x in (tmp_path / "boost.jsonl").read_text().splitlines()]
  offs = [e["why"] for e in events if e["event"] == "boost_off"]
  assert offs and offs[0] == "phase"


def test_hands_on_the_wheel_keep_it_stock(tmp_path):
  """right_1170: the AI steered, the driver held the wheel from the start and pushed it back at 1166.5 s. Mark, Dec 17:
  only a real push cancels. Pressed (about 2 Nm with the turn) it is stock; the hand resting after (not pressed,
  under PUSH_NM against) earns Boost; from the push back on it is stock."""
  turn = TURNS["right_1170"]
  rows = {r[0]: r for r in turn["rows"]}
  fields = DATA["fields"]
  pressed, torque = fields.index("pressed"), fields.index("torque")
  boosted, b = boost_over(tmp_path, turn, driver=True)
  on = [x for x in boosted if x[3] > 1.0]
  assert on
  for x in on:
    r = rows[x[0]]
    assert not r[pressed] and not bm.pushes(r[torque], turn["side"])
  assert all(x[3] == 1.0 for x in boosted if x[0] >= 1166.4)


def test_default_target_never_boosts(tmp_path):
  boosted, b = boost_over(tmp_path, TURNS["left_812"], driver=False)
  assert all(x[3] == 1.0 for x in boosted)


def test_red_light_boost_waits_for_the_car_to_roll(tmp_path):
  turn = TURNS["red_light_right"]
  stopped = {r[0] for r in turn["rows"] if r[1] < bm.MIN_MS}
  assert len(stopped) * DT > 10.0                      # the 11 s wait
  boosted, _ = boost_over(tmp_path, turn, driver=False)
  assert all(x[3] == 1.0 for x in boosted if x[0] in stopped)
  rolled = [x for x in boosted if x[0] > max(stopped)]
  assert any(x[3] > 1.0 for x in rolled)               # earned again as the car rolls into the turn
  assert all(x[1] < tfm.ENTRY_FRAC * turn["target"] for x in boosted if x[3] > 1.0)
