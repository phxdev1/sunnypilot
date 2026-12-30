import math
from types import SimpleNamespace as N

import pytest

from openpilot.sunnypilot.canopy.screen_rate import AWAY_HZ, HOLD_S, LOOK_HZ, POLL_S, ScreenRate, looking


class SM(dict):
  def __init__(self):
    super().__init__(selfdriveState=N(alertText1="", alertText2=""), carState=N(leftBlinker=False, rightBlinker=False),
                     driverStateV2=N(leftDriverData=N(faceProb=0.9, faceOrientation=[0.2, math.radians(25), 0.0])))
    self.alive = dict.fromkeys(self, True)
    self.at = {}
    self.t = lambda: 0.0

  def update(self, _):
    for t, fn in list(self.at.items()):
      if self.t() >= t:
        self.at.pop(t)()


@pytest.fixture
def rig(tmp_path):
  t = [100.0]
  sm = SM()
  sm.t = lambda: t[0]
  touch = [False]
  r = ScreenRate(sm, lambda: touch[0], str(tmp_path / "off"), lambda: t[0], lambda s: t.__setitem__(0, t[0] + s))
  r.started = True
  return N(r=r, sm=sm, t=t, touch=touch, dir=tmp_path)


def frames(g, seconds):
  n, end = 0, g.t[0] + seconds
  while g.t[0] < end:
    s = g.t[0]
    g.t[0] += 0.0105                                   # the draw
    g.r.wait(s)
    g.t[0] = math.ceil(g.t[0] * 60 - 1e-6) / 60         # the display's next frame
    n += 1
  return n / seconds


def look(g, deg, prob=0.9):
  g.sm["driverStateV2"].leftDriverData = N(faceProb=prob, faceOrientation=[0.2, math.radians(deg), 0.0])


def test_the_rates(rig):
  assert frames(rig, 5) == pytest.approx(AWAY_HZ, abs=0.4)
  look(rig, 0)
  assert frames(rig, 5) == pytest.approx(LOOK_HZ, abs=0.6)
  look(rig, 25)
  frames(rig, HOLD_S)
  assert frames(rig, 5) == pytest.approx(AWAY_HZ, abs=0.4)


def test_what_cannot_be_seen_counts_as_looking(rig):
  assert looking(0.1, math.radians(25)) and looking(0.9, math.nan)
  assert looking(0.9, 0.0) and not looking(0.9, math.radians(25)) and not looking(0.9, math.radians(-40))
  rig.sm.alive["driverStateV2"] = False
  assert rig.r.hz() == LOOK_HZ


@pytest.mark.parametrize("what", ["alert", "blinker", "touch", "glance", "dead"])
def test_nothing_waits_for_a_slow_frame(rig, what):
  assert rig.r.hz() == AWAY_HZ
  def happen():
    if what == "alert":
      rig.sm["selfdriveState"].alertText1 = "TAKE CONTROL IMMEDIATELY"
    if what == "blinker":
      rig.sm["carState"].leftBlinker = True
    if what == "touch":
      rig.touch[0] = True
    if what == "glance":
      look(rig, 0)
    if what == "dead":
      rig.sm.alive["selfdriveState"] = False
  s = rig.t[0]
  rig.sm.at[s + 0.08] = happen
  rig.r.wait(s)
  assert rig.t[0] - (s + 0.08) <= POLL_S + 1e-6
  assert rig.r.hz() == (LOOK_HZ if what == "glance" else None)


def test_parked_the_off_file_and_a_broken_bus_draw_everything(rig):
  rig.r.started = False
  s = rig.t[0]
  rig.r.wait(s)
  assert rig.t[0] == s
  rig.r.started, rig.r.busy_until, rig.r.sm = True, 0.0, None
  rig.r.wait(s)
  assert rig.t[0] == s
  (rig.dir / "off").write_text("")
  r = ScreenRate(rig.sm, off_path=str(rig.dir / "off"), clock=lambda: rig.t[0], sleep=lambda _: pytest.fail("slept"))
  r.started = True
  r.wait(s)
