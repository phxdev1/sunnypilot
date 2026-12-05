"""The colour event: what counts as evidence, and that it cannot quietly change the chime.

The two consumers are tested for the behaviour that matters rather than for wiring: the
display prefers a confident lamp read, and the chime does not, because a wrong green there
would suppress a red-light warning.
"""
import json
import os

from openpilot.sunnypilot.canopy import light_colour, red_light, signal_color, signal_read


class FakeSignals:
  def __init__(self, along=100.0):
    self.along = along
    self.signals = [(33.41520, -111.74420)]

  def ahead(self, lat, lon, heading, max_ahead=0.0):
    return (0, self.along) if self.along is not None else None


def plan(stop_at=None, reach=120.0):
  xs = [20.0 * i for i in range(11)]
  if stop_at is None:
    return xs, [15.0] * len(xs)
  vs = []
  for x in xs:
    if x >= stop_at:
      vs.append(0.0)
    else:
      d = max(stop_at - x, 1.0)
      vs.append(min(15.0, (2.0 * 3.0 * d) ** 0.5))
  return xs, vs


def fresh(tmp_path, **kw):
  p = str(tmp_path / "signal_color.json")
  ev = {"state": "green", "conf": 0.9, "m": 100.0}
  ev.update(kw)
  signal_color.write(ev["state"], ev["conf"], ev["m"], path=p, publish=False)
  return p


class Car:
  hasFix = True
  latitude = 33.4152
  longitude = -111.7442
  bearingDeg = 90.0


class CS:
  class cruiseState:
    enabled = True
  brakePressed = False


def test_round_trip_and_sanitising(tmp_path):
  p = fresh(tmp_path, state="GREEN", conf=4.2)
  ev = signal_color.read(p)
  assert ev["state"] == "green"
  assert ev["conf"] == 1.0, "confidence is clamped, never trusted as sent"
  assert ev["src"] == "colour"
  assert signal_color.read(p, max_age=-1) is None, "an old read is not evidence"
  signal_color.write("purple", 0.9, 100.0, path=p, publish=False)
  assert signal_color.read(p)["state"] == "unknown", "an unknown state name is not a colour"


def test_write_puts_the_read_on_the_bus(monkeypatch, tmp_path):
  """The off-the-car channel: write() imports canopy's bus module by name, so a wrong module name went silent.
  Every other test publishes with publish=False, which is how that stayed hidden."""
  from openpilot.sunnypilot.canopy import bus as canopy_bus
  sent = []

  class FakeBus:
    def publish(self, topic, data, key=None):
      sent.append((topic, dict(data), key))
      return True

  monkeypatch.setattr(canopy_bus, "bus", lambda *a, **k: FakeBus())
  p = str(tmp_path / "signal_color.json")
  ev = signal_color.write("green", 0.8, 100.0, lat=33.4, lon=-111.7, path=p)
  assert [t for t, _, _ in sent] == ["signal_color"], "the colour read never reached the bus"
  assert sent[0][1] == ev and sent[0][2] == "ahead", "the bus payload is not the event on the key the map reads"


def test_for_signal_rejects_weak_far_and_non_colour(tmp_path):
  p = fresh(tmp_path, conf=0.5)
  assert signal_color.for_signal(100.0, path=p) is None, "low confidence is not evidence"
  p = fresh(tmp_path, m=300.0)
  assert signal_color.for_signal(100.0, path=p) is None, "a different light says nothing"
  p = fresh(tmp_path, m=110.0)
  assert signal_color.for_signal(100.0, path=p) is not None, "a node 10 m off is the same light"
  p = fresh(tmp_path, state="off")
  assert signal_color.for_signal(100.0, path=p) is None, "off is not a colour claim"


def test_vote_needs_two_of_three():
  v = light_colour.Vote()
  assert v.add("green") == "unknown"
  assert v.add("green") == "green"
  assert v.add("red") == "green", "one red frame does not flip a voted green"
  assert v.add("red") == "red"


def test_publish_from_crops_votes_the_frames(monkeypatch, tmp_path):
  seq = iter([("green", 0.9), ("green", 0.8), ("red", 0.7)])
  monkeypatch.setattr(light_colour, "classify", lambda img, path=None: next(seq))
  p = str(tmp_path / "c.json")
  ev = signal_color.publish_from_crops([0, 0, 0], 100.0, path=p, min_conf=0.6)
  assert ev["state"] == "green"
  assert signal_color.read(p)["m"] == 100.0


def test_red_light_subscribes_but_does_not_chime_on_colour(monkeypatch, tmp_path):
  p = fresh(tmp_path, state="green", conf=0.95)
  monkeypatch.setattr(signal_color, "PATH", p)
  rl = red_light.RedLight(signals=FakeSignals(100.0))
  xs, vs = plan(stop_at=100.0, reach=120.0)
  # v shrank by the time we ask, so the plan never gets the chance to chime
  monkeypatch.setattr(red_light, "SUPPRESS_ON_GREEN", False)
  assert rl.update(Car(), (xs, vs), CS(), None, 15.0, now=0.0) is False
  assert rl.colour is not None and rl.colour["state"] == "green", "the read is stamped in shadow"


def test_green_can_suppress_only_when_the_flag_is_on(monkeypatch, tmp_path):
  p = fresh(tmp_path, state="green", conf=0.95)
  monkeypatch.setattr(signal_color, "PATH", p)
  monkeypatch.setattr(red_light, "SUPPRESS_ON_GREEN", True)
  rl = red_light.RedLight(signals=FakeSignals(100.0))
  # model is None on purpose: suppression returns before anything reads the plan, so if the
  # guard regresses this raises instead of quietly chiming
  assert rl.update(Car(), None, CS(), None, 15.0, now=0.0) is False


def test_display_ignores_the_lamp_while_it_is_off(monkeypatch, tmp_path):
  # Dec 5: the probe isn't aimed at the signal head yet, so the plan owns the cabin colour
  p = fresh(tmp_path, state="green", conf=0.9)
  monkeypatch.setattr(signal_color, "PATH", p)
  assert signal_read.USE_COLOUR is False
  sr = signal_read.SignalRead(signals=FakeSignals(100.0))
  xs, vs = plan(stop_at=None)
  out = sr.update(33.4152, -111.7442, 90.0, 0.0, xs, vs, now=0.0)
  assert out["src"] == "plan"


def test_display_prefers_a_confident_lamp(monkeypatch, tmp_path):
  p = fresh(tmp_path, state="green", conf=0.9)
  monkeypatch.setattr(signal_color, "PATH", p)
  monkeypatch.setattr(signal_read, "USE_COLOUR", True)
  sr = signal_read.SignalRead(signals=FakeSignals(100.0))
  xs, vs = plan(stop_at=None)
  out = sr.update(33.4152, -111.7442, 90.0, 0.0, xs, vs, now=0.0)
  assert out["state"] == "green"
  assert out["src"] == "colour", "the cabin says which read it is drawing"


def test_display_ignores_a_stale_lamp(monkeypatch, tmp_path):
  p = fresh(tmp_path, state="green", conf=0.9)
  os.utime(p, (0, 0))
  monkeypatch.setattr(signal_color, "PATH", p)
  sr = signal_read.SignalRead(signals=FakeSignals(100.0))
  xs, vs = plan(stop_at=None)
  out = sr.update(33.4152, -111.7442, 90.0, 0.0, xs, vs, now=0.0)
  assert out["src"] == "plan", "with no fresh colour the plan read still owns the cabin"
