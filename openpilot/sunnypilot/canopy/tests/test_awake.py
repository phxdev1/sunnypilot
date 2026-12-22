"""Keep-awake lease (Dec 22): leases always expire, overlap to the latest, die with a crash, ignore routine pulls,
give way to a low battery (except an install already writing), and run on boot time, not the wall clock."""
import os

from openpilot.sunnypilot.canopy import awake as aw


def _p(tmp_path):
  return str(tmp_path / "awake.json")


def st(path, now, v=None, pty=False, boot="b1"):
  return aw.status(v, path=path, now=now, boot=boot, pty=pty)


def test_a_lease_expires_by_default_after_30_min(tmp_path):
  p = _p(tmp_path)
  assert aw.hold("forge", "pull a fix", path=p, now=100.0, boot="b1") == 1800
  assert st(p, 100.0 + 1799)["held"]
  assert not st(p, 100.0 + 1801)["held"]


def test_the_longest_lease_is_4_hours_and_renewing_extends_it(tmp_path):
  p = _p(tmp_path)
  assert aw.hold("me", "x", minutes=24 * 60, path=p, now=0.0, boot="b1") == 4 * 3600
  aw.hold("me", "x", minutes=60, path=p, now=3 * 3600, boot="b1")
  assert st(p, 3 * 3600 + 3599)["held"] and not st(p, 3 * 3600 + 3601)["held"]


def test_overlapping_holders_the_latest_expiry_counts(tmp_path):
  p = _p(tmp_path)
  aw.hold("a", "one", minutes=10, path=p, now=0.0, boot="b1")
  aw.hold("b", "two", minutes=60, path=p, now=0.0, boot="b1")
  assert st(p, 1000.0)["held"] and st(p, 1000.0)["left_s"] == 2600
  aw.release("b", path=p, now=100.0, boot="b1")
  assert st(p, 200.0)["held"] and not st(p, 601.0)["held"]


def test_a_crashed_holder_never_releases_but_still_expires(tmp_path):
  p = _p(tmp_path)
  aw.hold("crashy", "died mid job", minutes=30, path=p, now=0.0, boot="b1")
  assert not st(p, 3 * 86400.0)["held"]


def test_routine_pulls_do_not_hold_only_typing_in_a_pty_does(tmp_path):
  p = _p(tmp_path)
  assert not st(p, 0.0, pty=False)["held"]     # the drive pull: ssh with no pty
  assert st(p, 0.0, pty=True)["held"]
  pts = tmp_path / "pts"
  pts.mkdir()
  (pts / "ptmx").write_text("")
  (pts / "0").write_text("")
  os.utime(pts / "0", (1000.0, 1000.0))
  assert aw.pty_active(now_wall=1000.0 + 60, pts_dir=str(pts))
  assert not aw.pty_active(now_wall=1000.0 + aw.PTY_IDLE_S + 1, pts_dir=str(pts))


def test_low_battery_overrides_a_lease_and_says_so(tmp_path):
  p = _p(tmp_path)
  aw.hold("forge", "work", path=p, now=0.0, boot="b1")
  r = st(p, 10.0, v=11.7)
  assert not r["held"] and r["note"] == "not held: battery 11.7 V"
  assert not st(p, 10.0, v=11.7, pty=True)["held"]
  assert st(p, 10.0, v=12.1)["held"]


def test_an_install_already_writing_holds_even_on_a_low_battery(tmp_path):
  p = _p(tmp_path)
  aw.hold("leafci", "install writing", minutes=20, writing=True, path=p, now=0.0, boot="b1")
  assert st(p, 10.0, v=11.5)["held"]


def test_a_lease_from_an_earlier_boot_is_void(tmp_path):
  p = _p(tmp_path)
  aw.hold("x", "y", minutes=240, path=p, now=50.0, boot="b1")
  assert not st(p, 60.0, boot="b2")["held"]     # boot time restarts at 0: the old until means nothing now


def test_clock_not_set_yet_does_not_matter(tmp_path, monkeypatch):
  p = _p(tmp_path)
  monkeypatch.setattr(aw.time, "time", lambda: 0.0)    # Jul 28 or the epoch: leases never read the wall clock
  aw.hold("x", "y", minutes=5, path=p, now=10.0, boot="b1")
  assert st(p, 100.0)["held"] and not st(p, 10.0 + 301)["held"]


def test_missing_or_broken_file_is_not_held(tmp_path):
  p = _p(tmp_path)
  assert not st(p, 0.0)["held"]
  open(p, "w").write("{not json")
  assert not st(p, 0.0)["held"]
  aw.hold("x", "y", path=p, now=0.0, boot="b1")   # and a hold repairs it
  assert st(p, 1.0)["held"]
