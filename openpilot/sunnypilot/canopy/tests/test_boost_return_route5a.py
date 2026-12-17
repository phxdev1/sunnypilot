"""Route 5a (Dec 10 evening, stock 1.0 Nm): the wheel came back slower than commanded on the way out of turns, and a
fault at drive start latched Boost off for the whole drive. fixtures/route5a_unwind.json, 100 Hz card frames."""
import json
import os

import pytest

from openpilot.sunnypilot.canopy import boost as bm

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "route5a_unwind.json")
with open(FIXTURE, encoding="utf-8") as _f:
  _DATA = json.load(_f)
FIELDS = _DATA["fields"]
SERIES = {s["name"]: s for s in _DATA["series"]}
UNWINDS = [n for n in SERIES if n.startswith("unwind_")]


class FrameCS:
  def __init__(self, f, driver=True):
    self.vEgo, self.vEgoRaw, self.aEgo = f["v"], f["vr"], f["a"]
    self.steeringAngleDeg = f["ang"]
    self.steeringPressed = bool(f["pr"]) if driver else False
    self.steeringTorque = f["tq"] if driver else 0.0
    self.steerFaultTemporary = bool(f["f"])


def rows(name):
  return [dict(zip(FIELDS, r, strict=True)) for r in SERIES[name]["rows"]]


def unwind_start(rs):
  """The first frame the command is unwinding: |cmd| fell > 3 deg over 0.2 s from > 20 deg (/tmp/unwind_pass.py)."""
  return next(i for i in range(20, len(rs)) if abs(rs[i]["cmd"]) < abs(rs[i - 20]["cmd"]) - 3 and abs(rs[i - 20]["cmd"]) > 20)


def replay(tmp_path, name, phase="return", driver=False, lat=None):
  """Boost at level 3 over a series, with a fresh turn_phase record for a map turn on the series' side: "exit" until
  the command starts unwinding, then `phase`. Returns [(frame, torque limit the LKAS message was built with)] and
  the Boost."""
  (tmp_path / "boost_level").write_text("3")
  clock = [1000.0]
  target = type("T", (), {"LKAS_MAX_TORQUE": 1.0})
  b = bm.Boost(cfg_path=str(tmp_path / "boost_level"), legacy_cfg_path=None, log_path=str(tmp_path / "boost.jsonl"),
               target=target, latch_path=str(tmp_path / "latch"), phase_path=str(tmp_path / "turn_phase"),
               clock=lambda: clock[0])
  side = SERIES[name]["side"] or 1
  rs = rows(name)
  start = unwind_start(rs) if phase == "return" else 0
  out = []
  for i, f in enumerate(rs):
    clock[0] += 0.01
    ph = phase if i >= start else "exit"
    (tmp_path / "turn_phase").write_text(json.dumps({"t": clock[0], "ep": 1, "side": side, "phase": ph,
                                                     "target": 90.0, "source": "map", "heading": 80.0,
                                                     "desire": phase == "entry", "why": "unwinding"}))
    b.update(FrameCS(f, driver), bool(f["lat"]) if lat is None else lat, f["cmd"])
    bm.expire_grant(b, clock[0])
    out.append((f, target.LKAS_MAX_TORQUE))
  return out, b


def lag(f, side):
  return (f["ang"] - f["cmd"]) * side


def winding_in(out, name):
  """Boosted frames before the unwind: only the slow path's entry, the command well ahead of the wheel."""
  side = SERIES[name]["side"]
  return [f for f, nm in out[:unwind_start(rows(name))] if nm > 1.0], side


def events(tmp_path):
  return [json.loads(x) for x in (tmp_path / "boost.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("name", UNWINDS)
def test_the_wheel_lags_the_command_on_the_way_out(name):
  side = SERIES[name]["side"]
  assert max(lag(f, side) for f in rows(name)) > 10.0


@pytest.mark.parametrize("name", UNWINDS)
def test_return_boosts_only_while_lagging_off_centre_within_four_s(tmp_path, name):
  out, b = replay(tmp_path, name)
  side = SERIES[name]["side"]
  start = unwind_start(rows(name))
  pre, _ = winding_in(out, name)
  assert all(-lag(f, side) > bm.LEAD_DEG for f in pre)
  on = [f for f, nm in out[start:] if nm > 1.0]
  assert on, "a lagging wheel on the way out earns Boost"
  t0 = out[start][0]["t"]
  for f in on:
    assert lag(f, side) > bm.RETURN_LAG_DEG and abs(f["ang"]) > bm.RETURN_MIN_DEG and f["t"] - t0 <= bm.RETURN_S
    assert f["lat"] and f["v"] >= bm.MIN_MS
  lagging = [f for f, _ in out if lag(f, side) > bm.RETURN_LAG_DEG and abs(f["ang"]) > bm.RETURN_MIN_DEG
             and f["t"] - t0 <= bm.RETURN_S and f["lat"] and f["vr"] >= bm.MIN_MS]
  assert len(on) >= 0.8 * len(lagging) - bm.PANDA_WINDOW_S / 0.01
  ev = [e["event"] for e in events(tmp_path)]
  assert ev.count("return_start") == 1
  assert ev.count("return_done") + ev.count("return_timeout") <= 1


@pytest.mark.parametrize("name", [n for n in UNWINDS if n != "unwind_right_365"])
def test_once_back_near_centre_the_return_is_over(tmp_path, name):
  out, _ = replay(tmp_path, name)
  start = unwind_start(rows(name))
  done = [i for i, (f, _) in enumerate(out) if i >= start and abs(f["ang"]) <= bm.RETURN_MIN_DEG and f["lat"]]
  assert done and all(nm == 1.0 for _, nm in out[done[0]:])
  ev = [e for e in events(tmp_path) if e["event"].startswith("return_")]
  assert [e["event"] for e in ev] == ["return_start", "return_done"] and abs(ev[1]["angle"]) <= bm.RETURN_MIN_DEG


def test_a_slow_return_stops_at_four_s(tmp_path):
  """right_365: the wheel is still 130 deg round 4 s after the command started back: stock from there."""
  out, _ = replay(tmp_path, "unwind_right_365")
  t0 = out[unwind_start(rows("unwind_right_365"))][0]["t"]
  assert any(nm > 1.0 for _, nm in out)
  assert all(nm == 1.0 for f, nm in out if f["t"] - t0 > bm.RETURN_S + 0.005)
  ev = [e for e in events(tmp_path) if e["event"].startswith("return_")]
  assert [e["event"] for e in ev] == ["return_start", "return_timeout"] and abs(ev[1]["angle"]) > 100.0


@pytest.mark.parametrize("name", UNWINDS)
def test_a_real_push_cuts_the_return(tmp_path, name):
  """Torque against the turn over PUSH_NM is stock on the frame; held past PUSH_S, for the rest of the turn."""
  out, _ = replay(tmp_path, name, driver=True)
  side = SERIES[name]["side"] or 1
  push = [i for i, (f, _) in enumerate(out) if bm.pushes(f["tq"], side)]
  for i in push:
    assert out[i][1] == 1.0
  n = int(round(bm.PUSH_S / 0.01)) + 1
  held = next((i for i in push if all(bm.pushes(out[j][0]["tq"], side) for j in range(i, min(len(out), i + n)))), None)
  if held is not None:
    assert all(nm == 1.0 for _, nm in out[held + n - 1:])


def test_the_entry_rules_still_hold_on_the_way_out(tmp_path):
  """An exit record with the desire off is no known entry and not the return: the known path boosts nothing, and the
  slow path only while the command leads the wheel and is not falling, never once it is past its peak and back."""
  name = "unwind_left_386"
  out, _ = replay(tmp_path, name, phase="exit")
  side = SERIES[name]["side"]
  rs = rows(name)
  mags = [abs(f["cmd"]) for f in rs]
  win = int(round(bm.FALL_S / 0.01))
  on = [i for i, (_, nm) in enumerate(out) if nm > 1.0]
  assert on
  for i in on:
    assert -lag(rs[i], side) > bm.LEAD_OFF_DEG
    assert mags[i] >= max(mags[max(0, i - win + 1):i + 1]) - bm.FALL_DEG
  peak = max(range(len(mags)), key=mags.__getitem__)
  back = next(i for i in range(peak, len(mags)) if mags[i] < mags[peak] * (1 - bm.PEAK_DROP_FRAC) - bm.PEAK_DROP_DEG)
  assert all(nm == 1.0 for _, nm in out[back:])


def test_startup_fault_at_crawl_with_lateral_off_does_not_latch(tmp_path):
  rs = rows("startup_fault")
  onset = next(f for f in rs if f["f"])
  assert onset["v"] < bm.FAULT_MIN_MS and not onset["lat"]
  out, b = replay(tmp_path, "startup_fault", phase="entry")
  assert not b.latched and not (tmp_path / "latch").exists()
  ignored = [e for e in events(tmp_path) if e["event"] == "fault_ignored"]
  assert len(ignored) == 1 and ignored[0]["why"] in ("not_boosted", "lat_off", "slow")
  assert not any(e["event"] == "fault_latch" for e in events(tmp_path))
