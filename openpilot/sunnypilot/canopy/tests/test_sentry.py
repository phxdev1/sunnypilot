"""Sentry, log-only phase (Dec 7). Mark: the camera watches whenever the car is parked away from home; the 12 V is
topped up through the climate (it reads 14.1 V with climate on) and Sentry stops at 11.6 V; at home the comma sleeps
after 2 h parked."""
import numpy as np

from openpilot.sunnypilot.canopy import park_power as pp
from openpilot.sunnypilot.canopy import sentry as s


def arm():
  return s.Arm()


def away(a, now, v=12.2, busy=False, offroad=True, off=False):
  return a.tick(now, offroad=offroad, at_home=False, v=v, busy=busy, off=off)


def home(a, now, v=12.2, busy=False):
  return a.tick(now, offroad=True, at_home=True, v=v, busy=busy, off=False)


def test_constants_are_marks():
  # Dec 22, after the 12 V ran flat: floor 11.6 -> 12.0 and top-up 11.8 -> 12.2 wait for Mark's OK with this change
  assert (s.CUTOFF_V, s.TOPUP_V, s.HOME_SLEEP_S, s.AWAY_M, s.TOPUP_MAX) == (12.0, 12.2, 7200, 150, 2)


def test_watches_away_after_the_arm_delay_only():
  a = arm()
  assert not away(a, 0).watch
  assert not away(a, s.ARM_DELAY_S - 1).watch     # you are still walking away from the car
  assert away(a, s.ARM_DELAY_S + 1).watch


def test_never_watches_at_home_or_while_driving_or_when_switched_off():
  a = arm()
  assert not home(a, 0).watch and not home(a, 999).watch
  assert not away(arm(), 999, offroad=False).watch
  a = arm()
  away(a, 0)
  assert not away(a, 999, off=True).watch


def test_unknown_location_neither_watches_nor_sleeps():
  a = arm()
  a.tick(0, offroad=True, at_home=None, v=12.2, busy=False, off=False)
  r = a.tick(9999, offroad=True, at_home=None, v=12.2, busy=False, off=False)
  assert not r.watch and not r.sleep


def test_low_12v_asks_for_a_topup_then_stops_at_the_cutoff():
  a = arm()
  away(a, 0)
  r = away(a, 300, v=12.19)
  assert r.topup and r.watch
  assert not away(a, 301, v=12.19).topup          # one request, then wait for the rise
  r = away(a, 400, v=11.99)
  assert not r.watch and r.sleep                  # never below the cutoff, top-up or not; then the comma sleeps


def test_a_failed_topup_is_tried_once_more_then_given_up():
  a = arm()
  away(a, 0)
  assert away(a, 300, v=11.75).topup
  assert away(a, 300 + s.TOPUP_WAIT_S + 1, v=11.75).topup   # no rise in time: the second and last try
  assert not away(a, 300 + 3 * s.TOPUP_WAIT_S, v=11.75).topup
  assert not away(a, 9999, v=11.75).topup


def test_a_topup_that_worked_waits_before_the_next_and_the_cap_holds():
  a = arm()
  away(a, 0)
  assert away(a, 300, v=11.7).topup
  away(a, 400, v=14.1)                             # climate on: the DC-DC is charging the 12 V
  assert not away(a, 500, v=11.7).topup            # too soon after a good one
  assert away(a, 400 + s.TOPUP_GAP_S + 1, v=11.7).topup
  away(a, 400 + s.TOPUP_GAP_S + 60, v=14.1)
  assert not away(a, 400 + 3 * s.TOPUP_GAP_S, v=11.7).topup  # two per parked stop at most


def test_cut_clears_once_the_12v_is_back_up():
  a = arm()
  away(a, 0)
  assert not away(a, 300, v=11.5).watch
  assert not away(a, 310, v=12.0).watch
  assert away(a, 320, v=12.5).watch


def test_a_new_drive_resets_the_stop():
  a = arm()
  away(a, 0)
  away(a, 300, v=11.7)
  away(a, 300 + s.TOPUP_WAIT_S + 1, v=11.7)
  away(a, 5000, offroad=False)
  away(a, 6000)
  assert away(a, 6300, v=11.7).topup


def test_home_sleep_after_two_hours_unless_busy():
  a = arm()
  home(a, 0)
  assert not home(a, 7199).sleep
  assert not home(a, 7201, busy=True).sleep        # a drive pull or an update over ssh finishes first
  assert home(a, 7300).sleep


def test_away_it_sleeps_only_once_sentry_has_stopped():
  a = arm()
  away(a, 0)
  assert not away(a, s.WATCH_MAX_S - 1).sleep     # still watching
  r = away(a, s.WATCH_MAX_S)
  assert r.sleep and not r.watch and r.reason == "budget"   # time counts, not only the 12 V
  assert not away(a, s.WATCH_MAX_S + 1, busy=True).sleep   # not under a drive pull


def test_a_park_boot_away_does_not_watch_again_and_sleeps_soon():
  a = arm()
  r = a.tick(0, offroad=True, at_home=False, v=12.5, busy=False, off=False, park_boots=1)
  assert not r.watch and not r.sleep and r.reason == "slept"
  assert a.tick(pp.BOUNCE_SLEEP_S, offroad=True, at_home=False, v=12.5, busy=False, off=False, park_boots=1).sleep


def test_a_park_boot_at_home_sleeps_after_minutes_not_hours():
  a = arm()
  assert not a.tick(0, offroad=True, at_home=True, v=12.2, busy=False, off=False, park_boots=1).sleep
  assert a.tick(pp.BOUNCE_SLEEP_S, offroad=True, at_home=True, v=12.2, busy=False, off=False, park_boots=1).sleep


def test_low_park_never_watches_or_sleeps():
  a = arm()
  for at_home in (True, False):
    r = a.tick(99999, offroad=True, at_home=at_home, v=11.0, busy=False, off=False, park_boots=5, low=True)
    assert (r.watch, r.sleep, r.topup, r.reason) == (False, False, False, "low_park")


def test_driving_ends_low_park():
  a = arm()
  assert a.tick(0, offroad=False, at_home=True, v=13.5, busy=False, off=False, park_boots=5, low=True).reason == "driving"


# --- motion ----------------------------------------------------------------------------------------------------------

def frame(val=100, box=None, h=90, w=160):
  f = np.full((h, w), val, np.uint8)
  if box:
    y0, y1, x0, x1, v = box
    f[y0:y1, x0:x1] = v
  return f


def test_motion_needs_a_warmup_and_two_frames_in_a_row():
  m = s.Motion()
  t = 0.0
  for _ in range(s.WARMUP_FRAMES):
    assert not m.feed(frame(), t)[1]
    t += 0.5
  moving = frame(box=(20, 60, 40, 80, 200))
  assert not m.feed(moving, t)[1]
  assert m.feed(moving, t + 0.5)[1]


def test_a_single_flicker_is_not_motion():
  m = s.Motion()
  t = 0.0
  for _ in range(s.WARMUP_FRAMES):
    m.feed(frame(), t)
    t += 0.5
  assert not m.feed(frame(box=(20, 60, 40, 80, 200)), t)[1]
  assert not m.feed(frame(), t + 0.5)[1]


def test_a_whole_scene_brightness_change_is_not_motion():
  m = s.Motion()
  t = 0.0
  for _ in range(s.WARMUP_FRAMES):
    m.feed(frame(100), t)
    t += 0.5
  for i in range(4):                                # a cloud, headlights sweeping the lot, a street lamp coming on
    assert not m.feed(frame(160), t + i * 0.5)[1]


def test_motion_cools_down_between_triggers():
  m = s.Motion()
  t = 0.0
  for _ in range(s.WARMUP_FRAMES):
    m.feed(frame(), t)
    t += 0.5
  hits = []
  for i in range(40):
    box = (20, 60, (i * 3) % 100, (i * 3) % 100 + 40, 220)
    hits.append(m.feed(frame(box=box), t + i * 0.5)[1])
  assert sum(hits) == 1 + int((39 * 0.5) // s.COOLDOWN_S)


def test_luma_small_reads_a_padded_nv12_plane():
  class Buf:
    width, height, stride = 640, 360, 704
    data = np.arange(704 * 400 * 2 // 1, dtype=np.uint32).astype(np.uint8).tobytes()
  y = s.luma_small(Buf(), 160)
  assert y.shape == (90, 160) and y.dtype == np.uint8


def test_home_distance():
  assert s.dist_m((33.375355, -111.883818), (33.375355, -111.883818)) == 0
  assert 140 < s.dist_m((33.375355, -111.883818), (33.376700, -111.883818)) < 160
