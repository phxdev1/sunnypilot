"""Home sleep schedule (Dec 22): 30 min parked at home, an hour when a drive is likely soon on this kind of day,
10 min on a low 12 V; nothing learned or predicted on an unset clock."""
import datetime

from openpilot.sunnypilot.canopy import schedule as sc


def mst(y, mo, d, h, mi=0):
  return datetime.datetime(y, mo, d, h, mi, tzinfo=sc.MST).timestamp()


# school weekdays Dec 7-17 2026: out at 07:40
SCHOOL = [mst(2026, 12, d, 7, 40) for d in (7, 8, 9, 10, 11, 14, 15, 16, 17)]


def test_weekday_morning_drive_is_likely_before_it():
  now = mst(2026, 12, 17, 7, 0) + 86400   # Fri Dec 18, 07:00
  assert sc.likely_soon(now, SCHOOL)
  assert sc.home_idle_s(now, 12.3, SCHOOL, ok=True) == sc.LIKELY_IDLE_S


def test_not_likely_at_night_or_on_a_weekend():
  assert not sc.likely_soon(mst(2026, 12, 18, 22, 0), SCHOOL)
  assert not sc.likely_soon(mst(2026, 12, 19, 7, 0), SCHOOL)   # Saturday
  assert sc.home_idle_s(mst(2026, 12, 18, 22, 0), 12.3, SCHOOL, ok=True) == sc.IDLE_S


def test_winter_break_fades_the_morning_pattern():
  # Dec 18 to 31 weekdays with no morning drive: the share of matching days falls below SHARE
  now = mst(2027, 1, 4, 7, 0)
  starts = SCHOOL + [mst(2026, 12, d, 13, 0) for d in (18, 21, 22, 23, 28, 29, 30, 31)]
  assert not sc.likely_soon(now, starts)


def test_low_battery_and_unset_clock():
  now = mst(2026, 12, 18, 7, 0)
  assert sc.home_idle_s(now, 11.8, SCHOOL, ok=True) == sc.LOW_IDLE_S
  assert sc.home_idle_s(now, 12.3, SCHOOL, ok=False) == sc.IDLE_S


def test_log_drive_only_with_a_set_clock_and_keeps_the_tail(tmp_path, monkeypatch):
  p = str(tmp_path / "drives.jsonl")
  assert not sc.log_drive(1.0e9, path=p, ok=False) and sc.starts(p) == []
  monkeypatch.setattr(sc, "KEEP", 3)
  for t in (1, 2, 3, 4):
    assert sc.log_drive(1.8e9 + t, path=p, ok=True)
  assert sc.starts(p) == [1.8e9 + 2, 1.8e9 + 3, 1.8e9 + 4]
