"""Tests for canopy/turn_model.py: it only ever narrows toward stock, and anything in doubt is stock."""
import json
import math

import numpy as np
import pytest

from openpilot.sunnypilot.canopy import turn_model as tm
from openpilot.sunnypilot.canopy.boost import Boost
from openpilot.sunnypilot.canopy.turn_model import LEAD_MAX_DEG, MPH_TO_MS, TurnModel, load_weights, narrow

WEIGHTS = {"format": 1, "speed_bp": [0.0, 4.0, 8.0, 13.4], "lead_max_deg": 10.0,
           "entry": {"tau": [0.2, 0.2, 0.2, 0.2], "gap": [0.25, 0.25, 0.25, 0.25], "torque_behind_deg": 3.0},
           "return": {"tau": [0.3, 0.3, 0.3, 0.3], "gap": [0.5, 0.5, 0.5, 0.5], "torque_behind_deg": 3.0}}


class Clock:
  def __init__(self, t=1000.0):
    self.t = t

  def __call__(self):
    return self.t


class CS:
  def __init__(self, mph=8.0, pressed=False, torque=0.0, fault=False, angle=0.0):
    self.vEgo = self.vEgoRaw = mph * MPH_TO_MS
    self.aEgo = 0.0
    self.steeringPressed = pressed
    self.steeringTorque = torque
    self.steerFaultTemporary = fault
    self.steerFaultPermanent = False
    self.steeringAngleDeg = angle


class BoostStub:
  def __init__(self):
    self.latched = False
    self.file_latched = False
    self.latch_calls = []

  def _latch(self, why, CS):
    self.latch_calls.append(why)
    self.latched = True


def make(tmp_path, weights=WEIGHTS, on="1"):
  if weights is not None:
    (tmp_path / "w.json").write_text(json.dumps(weights) if isinstance(weights, dict) else weights)
  if on is not None:
    (tmp_path / "on").write_text(on)
  clock = Clock()
  m = TurnModel(weights_path=str(tmp_path / "w.json"), enable_path=str(tmp_path / "on"),
                phase_path=str(tmp_path / "turn_phase"), clock=clock)
  return m, clock


def phase(tmp_path, clock, phase="entry", source="map", target=90.0, side=1, ep=1, age=0.0):
  rec = {"t": clock.t - age, "ep": ep, "side": side, "phase": phase, "target": target, "source": source,
         "heading": 10.0, "desire": True, "why": None}
  (tmp_path / "turn_phase").write_text(json.dumps(rec))


def run(m, clock, tmp_path, cs, cmds, boost=None, boost_nm=1.5, lat=True, **ph):
  """Feed one command per card frame (100 Hz), refreshing the phase record; returns the outputs."""
  boost = BoostStub() if boost is None else boost
  out = []
  for c in cmds:
    clock.t += 0.01
    if ph.get("phase") is not False:
      phase(tmp_path, clock, **ph)
    out.append(m.update(cs, lat, c, boost, boost_nm))
  return out


def ramp(n=40, start=30.0, rate=60.0):
  return [start + rate * 0.01 * i for i in range(n)]


# ---- the law ----

def test_lead_law_matches_weights():
  w = load_weights_dict(WEIGHTS)
  assert tm.lead_deg(w, 1, 5.0, 40.0, 4.0) == pytest.approx(0.2 * 40 + 0.25 * 4)
  assert tm.lead_deg(w, 2, 5.0, -20.0, -4.0) == pytest.approx(-(0.3 * 20 + 0.5 * 4))
  assert tm.lead_deg(w, 0, 5.0, 40.0, 4.0) == 0.0
  assert tm.lead_deg(w, 1, 5.0, 1000.0, 0.0) == 10.0


def test_lead_law_vectorised():
  w = load_weights_dict(WEIGHTS)
  out = tm.lead_deg(w, np.array([1, 2, 0]), np.array([5.0, 5.0, 5.0]), np.array([10.0, 10.0, 10.0]), np.zeros(3))
  assert out.tolist() == pytest.approx([2.0, 3.0, 0.0])


def test_lead_never_past_hard_ceiling():
  w = load_weights_dict({**WEIGHTS, "lead_max_deg": 1000.0})
  assert tm.lead_deg(w, 1, 5.0, 1e6, 1e6) == LEAD_MAX_DEG
  assert tm.lead_deg(w, 2, 5.0, -1e6, -1e6) == -LEAD_MAX_DEG


def test_behind_by_phase():
  w = load_weights_dict(WEIGHTS)
  assert tm.behind(w, 1, 1, 50.0, 40.0)          # short of the command on the way in
  assert not tm.behind(w, 1, 1, 50.0, 48.0)
  assert tm.behind(w, 2, 1, 20.0, 40.0)          # still further round on the way back
  assert not tm.behind(w, 2, 1, 40.0, 20.0)
  assert tm.behind(w, 2, -1, -20.0, -40.0)


def load_weights_dict(w, tmp=None):
  import tempfile
  with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
    json.dump(w, f)
  out = load_weights(f.name)
  assert out is not None
  return out


# ---- weights ----

@pytest.mark.parametrize("bad", [
  "", "not json", "{}", json.dumps({**WEIGHTS, "format": 2}),
  json.dumps({**WEIGHTS, "speed_bp": [0.0, 4.0, 4.0, 13.4]}),
  json.dumps({**WEIGHTS, "speed_bp": [0.0]}),
  json.dumps({**WEIGHTS, "lead_max_deg": -1}),
  json.dumps({**WEIGHTS, "lead_max_deg": "NaN"}),
  json.dumps({**WEIGHTS, "entry": {**WEIGHTS["entry"], "tau": [0.1, 0.1]}}),
  json.dumps({**WEIGHTS, "return": {**WEIGHTS["return"], "gap": [0.1, "x", 0.1, 0.1]}}),
  json.dumps({**WEIGHTS, "return": {**WEIGHTS["return"], "torque_behind_deg": float("nan")}}),
])
def test_bad_weights_rejected(tmp_path, bad):
  (tmp_path / "w.json").write_text(bad)
  assert load_weights(str(tmp_path / "w.json")) is None


def test_missing_weights_rejected(tmp_path):
  assert load_weights(str(tmp_path / "nope.json")) is None


def test_shipped_weights_load():
  w = load_weights()
  assert w is not None
  assert 0.0 <= min(w["lead_max_deg"], LEAD_MAX_DEG) <= LEAD_MAX_DEG


# ---- the module is not in play: everything passes through ----

def test_off_by_default_passes_through(tmp_path):
  m, clock = make(tmp_path, on=None)
  out = run(m, clock, tmp_path, CS(angle=10.0), ramp())
  assert out == [(c, 1.5) for c in ramp()]


def test_off_file_not_1_passes_through(tmp_path):
  m, clock = make(tmp_path, on="0")
  out = run(m, clock, tmp_path, CS(angle=10.0), ramp())
  assert all(o == (c, 1.5) for o, c in zip(out, ramp()))


@pytest.mark.parametrize("weights", [None, "garbage"])
def test_missing_or_bad_weights_pass_through(tmp_path, weights):
  m, clock = make(tmp_path, weights=weights)
  out = run(m, clock, tmp_path, CS(angle=10.0), ramp())
  assert all(o == (c, 1.5) for o, c in zip(out, ramp()))
  assert m.why == "weights"


# ---- the happy path ----

def test_leads_a_moving_command_in_a_known_turn(tmp_path):
  m, clock = make(tmp_path)
  cmds = ramp(60, start=30.0, rate=60.0)
  out = run(m, clock, tmp_path, CS(angle=10.0), cmds)
  assert m.why is None
  leads = [o[0] - c for o, c in zip(out, cmds)]
  assert leads[-1] > 1.0                       # ahead of a command moving away from centre
  assert all(abs(x) <= 10.0 + 1e-9 for x in leads)
  assert out[-1][1] == 1.5                     # well behind: Boost's grant stands


def test_torque_drops_to_stock_when_not_behind(tmp_path):
  m, clock = make(tmp_path)
  cmds = [40.0] * 40
  out = run(m, clock, tmp_path, CS(angle=40.0), cmds)
  assert m.why is None
  assert out[-1][1] == 1.0


def test_torque_never_above_boost(tmp_path):
  m, clock = make(tmp_path)
  for boost_nm in (1.0, 1.25):
    out = run(m, clock, tmp_path, CS(angle=10.0), ramp(), boost_nm=boost_nm)
    assert max(o[1] for o in out) <= boost_nm


def test_non_finite_boost_nm_is_stock(tmp_path):
  m, clock = make(tmp_path)
  out = run(m, clock, tmp_path, CS(angle=10.0), ramp(), boost_nm=float("nan"))
  assert max(o[1] for o in out) == 1.0


def test_runs_at_20hz_and_holds(tmp_path):
  m, clock = make(tmp_path)
  cmds = ramp(60)
  out = run(m, clock, tmp_path, CS(angle=10.0), cmds)
  leads = [round(o[0] - c, 9) for o, c in zip(out, cmds)]
  changes = sum(1 for a, b in zip(leads[20:], leads[21:]) if a != b)
  assert changes <= len(leads[20:]) // tm.STEP_FRAMES + 1


# ---- doubt is stock ----

def stock(out, cmds):
  return all(o[0] == c and o[1] == 1.0 for o, c in zip(out, cmds))


def passes(out, cmds, nm=1.5):
  """Past the first step (the command history warming up is stock): no lead and Boost's grant as it is."""
  k = tm.STEP_FRAMES - 1
  return all(o[0] == c and o[1] == nm for o, c in zip(out[k:], cmds[k:]))


def settle(tmp_path, **kw):
  m, clock = make(tmp_path)
  run(m, clock, tmp_path, CS(angle=10.0), ramp(), **kw)
  return m, clock


def test_stale_phase_leaves_boost_alone(tmp_path):
  m, clock = make(tmp_path)
  cmds = ramp()
  out = run(m, clock, tmp_path, CS(angle=10.0), cmds, age=0.5)
  assert passes(out, cmds) and m.why == "phase_stale"


def test_no_phase_record_leaves_boost_alone(tmp_path):
  m, clock = make(tmp_path)
  cmds = ramp()
  out = run(m, clock, tmp_path, CS(angle=10.0), cmds, phase=False)
  assert passes(out, cmds)


@pytest.mark.parametrize("kw", [{"source": "default"}, {"target": 0.0}, {"phase": "exit"}, {"phase": "none"},
                                {"side": 0}])
def test_unknown_turn_leaves_boost_alone(tmp_path, kw):
  """No known turn: no lead, and Boost's grant (its slow path, every slow turn's entry) goes through as it is."""
  m, clock = make(tmp_path)
  cmds = ramp()
  out = run(m, clock, tmp_path, CS(angle=10.0), cmds, **kw)
  assert passes(out, cmds)
  assert passes(run(m, clock, tmp_path, CS(angle=10.0), cmds, boost_nm=1.0, **kw), cmds, 1.0)


def test_lat_off_is_stock(tmp_path):
  m, clock = make(tmp_path)
  cmds = ramp()
  out = run(m, clock, tmp_path, CS(angle=10.0), cmds, lat=False)
  assert stock(out, cmds)


def test_too_fast_is_stock(tmp_path):
  m, clock = make(tmp_path)
  cmds = ramp()
  out = run(m, clock, tmp_path, CS(mph=31.0, angle=10.0), cmds)
  assert stock(out, cmds) and m.why == "speed"


@pytest.mark.parametrize("attr,val", [("steeringAngleDeg", float("nan")), ("vEgo", float("nan")),
                                      ("steeringTorque", float("nan"))])
def test_non_finite_input_is_stock(tmp_path, attr, val):
  m, clock = make(tmp_path)
  cs = CS(angle=10.0)
  setattr(cs, attr, val)
  cmds = ramp()
  out = run(m, clock, tmp_path, cs, cmds)
  assert stock(out, cmds)


def test_non_finite_command_is_stock(tmp_path):
  m, clock = settle(tmp_path)
  out = run(m, clock, tmp_path, CS(angle=10.0), [float("nan")])
  assert math.isnan(out[0][0]) and out[0][1] == 1.0


def test_exception_is_stock(tmp_path):
  m, clock = settle(tmp_path)
  out = run(m, clock, tmp_path, object(), [50.0])
  assert out == [(50.0, 1.0)]


def test_command_gap_restarts_rate(tmp_path):
  m, clock = settle(tmp_path)
  clock.t += 1.0                               # card stalled: the command history is stale
  out = m.update(CS(angle=10.0), True, 60.0, BoostStub(), 1.5)
  assert out == (60.0, 1.0) and m.why == "stale"


def test_held_lead_drops_on_the_frame(tmp_path):
  for cs in (CS(angle=10.0, fault=True), CS(angle=10.0, torque=-1.5), CS(angle=10.0, pressed=True, torque=2.0)):
    m, clock = settle(tmp_path)
    assert m.why is None
    clock.t += 0.01
    phase(tmp_path, clock)
    assert m.update(cs, True, 55.0, BoostStub(), 1.5) == (55.0, 1.0)
  m, clock = settle(tmp_path)
  clock.t += 0.01
  assert m.update(CS(angle=10.0), False, 55.0, BoostStub(), 1.5) == (55.0, 1.0)


# ---- driver push cancels for the turn ----

def test_push_cancels_for_the_turn(tmp_path):
  m, clock = settle(tmp_path)
  run(m, clock, tmp_path, CS(angle=10.0, torque=-1.5), ramp(17))
  cmds = ramp()
  out = run(m, clock, tmp_path, CS(angle=10.0), cmds)
  assert stock(out, cmds) and m.why == "push"
  out = run(m, clock, tmp_path, CS(angle=10.0), cmds, ep=2)     # the next turn is a fresh start
  assert m.why is None and out[-1][0] != cmds[-1]


def test_a_short_push_only_pauses(tmp_path):
  m, clock = settle(tmp_path)
  out = run(m, clock, tmp_path, CS(angle=10.0, torque=-1.5), ramp(5))
  assert stock(out, ramp(5))
  run(m, clock, tmp_path, CS(angle=10.0), ramp(20))
  assert m.why is None and m.cancel_ep is None


@pytest.mark.parametrize("pressed,torque", [(True, 0.0), (True, 3.5), (False, 3.5), (True, -1.2), (False, -1.2)])
def test_helping_or_resting_hand_never_cancels(tmp_path, pressed, torque):
  """Boost's hand rule: steeringPressed alone, torque with the turn, or a resting hand under PUSH_NM never cancel.
  Pressed pauses the lead, like Boost; it is back once the hand eases."""
  m, clock = settle(tmp_path)
  out = run(m, clock, tmp_path, CS(angle=10.0, pressed=pressed, torque=torque), ramp(100))
  assert m.cancel_ep is None and (stock(out[5:], ramp(100)[5:]) if pressed else out[-1][0] != ramp(100)[-1])
  out = run(m, clock, tmp_path, CS(angle=10.0), ramp(20))
  assert m.why is None and out[-1][0] != ramp(20)[-1]


def test_a_right_turn_push_is_positive_torque(tmp_path):
  m, clock = settle(tmp_path, side=-1)
  run(m, clock, tmp_path, CS(angle=10.0, torque=-3.0), ramp(50), side=-1)
  assert m.cancel_ep is None
  run(m, clock, tmp_path, CS(angle=10.0, torque=1.5), ramp(17), side=-1)
  assert m.cancel_ep == 1


# ---- the fault latch, shared with Boost ----

def test_boost_latch_is_stock(tmp_path):
  for attr in ("latched", "file_latched"):
    m, clock = make(tmp_path)
    b = BoostStub()
    setattr(b, attr, True)
    cmds = ramp()
    assert stock(run(m, clock, tmp_path, CS(angle=10.0), cmds, boost=b), cmds)
    assert m.why == "latch"


def test_no_boost_is_stock(tmp_path):
  m, clock = make(tmp_path)
  cmds = ramp()
  out = []
  for c in cmds:
    clock.t += 0.01
    phase(tmp_path, clock)
    out.append(m.update(CS(angle=10.0), True, c, None, 1.5))
  assert stock(out, cmds)


def test_fault_under_lead_latches_model_and_boost(tmp_path):
  m, clock = make(tmp_path)
  b = BoostStub()
  run(m, clock, tmp_path, CS(angle=10.0), ramp(60), boost=b)
  assert abs(m.applied) >= tm.LEAD_ON_DEG
  run(m, clock, tmp_path, CS(angle=10.0, fault=True), ramp(3), boost=b)
  assert m.latched and b.latch_calls == ["turn_model"]
  b.latched = False                            # even if Boost were cleared, the model stays latched for the drive
  cmds = ramp()
  assert stock(run(m, clock, tmp_path, CS(angle=10.0), cmds, boost=b), cmds)


def test_fault_without_lead_does_not_latch(tmp_path):
  m, clock = make(tmp_path)
  b = BoostStub()
  run(m, clock, tmp_path, CS(angle=40.0), [40.0] * 40, boost=b)   # tracking: no lead
  run(m, clock, tmp_path, CS(angle=40.0, fault=True), [40.0] * 3, boost=b)
  assert not m.latched and not b.latch_calls


def test_slow_fault_does_not_latch(tmp_path):
  m, clock = make(tmp_path)
  b = BoostStub()
  run(m, clock, tmp_path, CS(mph=3.0, angle=10.0), ramp(60), boost=b)
  run(m, clock, tmp_path, CS(mph=3.0, angle=10.0, fault=True), ramp(3), boost=b)
  assert not m.latched


def test_fault_latch_writes_boost_latch_file(tmp_path):
  (tmp_path / "boost_level").write_text("5")
  b = Boost(cfg_path=str(tmp_path / "boost_level"), legacy_cfg_path=None, log_path=str(tmp_path / "boost.jsonl"),
            target=type("T", (), {"LKAS_MAX_TORQUE": 1.0})(), latch_path=str(tmp_path / "assist_latch"),
            phase_path=str(tmp_path / "turn_phase"), clock=Clock())
  b._read_files(b.clock())                     # Boost counts as latched until it has read its files
  m, clock = make(tmp_path)
  run(m, clock, tmp_path, CS(angle=10.0), ramp(60), boost=b)
  run(m, clock, tmp_path, CS(angle=10.0, fault=True), ramp(3), boost=b)
  assert b.latched and (tmp_path / "assist_latch").exists()
  ev = [json.loads(x) for x in (tmp_path / "boost.jsonl").read_text().splitlines()]
  assert ev[-1]["event"] == "fault_latch" and ev[-1]["why"] == "turn_model"


# ---- narrow ----

class Target:
  def __init__(self, nm):
    self.LKAS_MAX_TORQUE = nm


@pytest.mark.parametrize("cur,nm,want", [(1.5, 1.0, 1.0), (1.5, 2.0, 1.5), (2.0, 0.2, 1.0), (1.0, 1.0, 1.0),
                                         (1.5, float("nan"), 1.5), (1.5, "x", 1.5)])
def test_narrow_only_lowers_and_never_below_stock(cur, nm, want):
  b = type("B", (), {})()
  b.target = Target(cur)
  narrow(b, nm)
  assert b.target.LKAS_MAX_TORQUE == want


def test_narrow_never_raises():
  narrow(None, 1.0)
  narrow(object(), 1.0)
