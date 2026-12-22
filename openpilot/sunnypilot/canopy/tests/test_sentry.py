"""Sentry (Dec 7; Sentry exception Dec 22). Mark: away from home Sentry owns the comma and watches until its own floor
(11.8 V, smoothed) or time budget, a reboot or an unknown location included; it asks for a climate top-up a little above
the floor; at home it never watches and the schedule decides the sleep."""
import numpy as np

from openpilot.sunnypilot.canopy import sentry as s

T0 = 1000.0   # well after the boot, past MIN_UP_S


def arm(spent_s=0.0):
  return s.Arm(spent_s=spent_s, born=0.0)


def away(a, now, v=12.4, busy=False, offroad=True, off=False, at_home=False, low=False):
  return a.tick(T0 + now, offroad=offroad, at_home=at_home, v=v, busy=busy, off=off, low=low)


def home(a, now, v=12.4, busy=False, idle_s=s.HOME_SLEEP_S, low=False):
  return a.tick(T0 + now, offroad=True, at_home=True, v=v, busy=busy, off=False, low=low, home_idle_s=idle_s)


def test_constants_are_marks():
  # Dec 22, final: floor 11.8 V (SENTRY_FLOOR.txt), top-up a little above it, home off after 30 min unless a drive is likely
  assert (s.CUTOFF_V, s.TOPUP_V, s.HOME_SLEEP_S, s.AWAY_M, s.TOPUP_MAX) == (11.8, 12.0, 1800, 150, 2)
  assert s.CUTOFF_V < s.TOPUP_V < s.UNCUT_V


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


def test_unknown_location_is_treated_as_away_and_watches():
  a = arm()
  away(a, 0, at_home=None)
  r = away(a, 999, at_home=None)
  assert r.watch and not r.sleep and r.reason == "watching"


def test_away_overnight_watches_until_the_budget_then_says_so_once_and_sleeps():
  a = arm()
  away(a, 0)
  for t in range(600, s.WATCH_MAX_S, 3600):
    assert away(a, t).watch                       # a night away on a healthy 12 V: watching throughout
  r = away(a, s.WATCH_MAX_S)
  assert (r.watch, r.notice, r.sleep, r.reason) == (False, True, True, "budget")
  r = away(a, s.WATCH_MAX_S + 60)
  assert r.sleep and not r.notice                 # told once only


def test_low_12v_asks_for_a_topup_first_then_stops_at_the_floor():
  a = arm()
  away(a, 0)
  r = away(a, 300, v=11.95)
  assert r.topup and r.watch                       # under 12.0: the climate is asked for, still above the floor
  assert not away(a, 301, v=11.95).topup           # one request, then wait for the rise
  r = away(a, 400, v=11.75)
  assert not r.watch and not r.sleep and r.reason == "low_12v"   # the top-up in flight gets its chance
  r = away(a, 300 + s.TOPUP_WAIT_S + 1, v=11.75)
  assert r.topup and not r.sleep                   # no rise: the second and last try
  r = away(a, 300 + 2 * s.TOPUP_WAIT_S + 2, v=11.75)
  assert (r.notice, r.sleep) == (True, True)       # nothing helped: tell Mark, then sleep


def test_a_topup_that_works_keeps_watching():
  a = arm()
  away(a, 0)
  away(a, 300, v=11.95)
  away(a, 400, v=14.1)                             # climate on: the DC-DC is charging the 12 V
  assert away(a, 500, v=12.6).watch


def test_a_trigger_in_the_last_minute_before_the_limit_is_still_watched():
  a = arm()
  away(a, 0)
  assert away(a, s.WATCH_MAX_S - 30).watch         # the clip it opens is shipped by the notice step before the sleep


def test_a_failed_topup_is_tried_once_more_then_given_up():
  a = arm()
  away(a, 0)
  assert away(a, 300, v=11.9).topup
  assert away(a, 300 + s.TOPUP_WAIT_S + 1, v=11.9).topup
  assert not away(a, 300 + 3 * s.TOPUP_WAIT_S, v=11.9).topup
  assert not away(a, 9999, v=11.9).topup


def test_cut_clears_once_the_12v_is_back_up():
  a = arm()
  away(a, 0)
  assert not away(a, 300, v=11.5).watch
  assert not away(a, 310, v=12.0).watch
  assert away(a, 320, v=12.5).watch


def test_a_new_drive_resets_the_stop():
  a = arm(spent_s=5000)
  away(a, 0)
  away(a, 300, v=11.9)
  away(a, 300 + s.TOPUP_WAIT_S + 1, v=11.9)
  away(a, 5000, offroad=False)
  away(a, 6000)
  assert a.parked_s(T0 + 6000) == 0 and away(a, 6300, v=11.9).topup


def test_a_reboot_away_resumes_watching_and_keeps_the_budget():
  a = arm(spent_s=3600)                            # an hour already watched before the reboot
  assert away(a, 0).watch                          # not "slept": it watches again, at once
  r = away(a, s.WATCH_MAX_S - 3600)
  assert r.reason == "budget" and r.sleep          # the budget counts the hour before the reboot


def test_reboot_away_with_a_spent_budget_never_sleeps_in_the_first_minutes():
  a = s.Arm(spent_s=s.WATCH_MAX_S, born=0.0)
  r = a.tick(10.0, offroad=True, at_home=False, v=12.4, busy=False, off=False)
  assert r.reason == "budget" and not r.sleep      # it may be the ignition: wait out MIN_UP_S
  assert a.tick(s.MIN_UP_S + 1, offroad=True, at_home=False, v=12.4, busy=False, off=False).sleep


def test_home_sleep_after_the_schedule_idle_unless_held():
  a = arm()
  home(a, 0)
  assert not home(a, 1799).sleep
  assert not home(a, 1801, busy=True).sleep        # a keep-awake lease or someone typing over ssh
  assert home(a, 1900).sleep
  b = arm()
  home(b, 0, idle_s=3600)
  assert not home(b, 1900, idle_s=3600).sleep      # a drive is likely soon: up to an hour


def test_low_park_is_home_only_and_never_stops_sentry_away():
  a = arm()
  r = home(a, 99999, v=11.0, low=True)
  assert (r.watch, r.sleep, r.reason) == (False, False, "low_park")
  b = arm()
  away(b, 0, low=True)
  assert away(b, 999, low=True).watch


def test_driving_ends_low_park():
  a = arm()
  assert away(a, 0, offroad=False, at_home=True, low=True).reason == "driving"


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
