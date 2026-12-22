"""Park power (Dec 22): count boots with no drive between them, park in the low state after BOUNCE_MAX, lift it on a
drive, and report the 12 V without ever raising."""
import os

from openpilot.sunnypilot.canopy import park_power as pp


def _fresh(tmp_path, monkeypatch):
  d = str(tmp_path / "power")
  monkeypatch.setattr(pp, "DIR", d)
  monkeypatch.setattr(pp, "BOOTS", d + "/park_boots")
  monkeypatch.setattr(pp, "LOW_FLAG", d + "/low_park")
  monkeypatch.setattr(pp, "NO_SLEEP_FLAG", d + "/no_sleep")
  radio = []
  monkeypatch.setattr(pp, "_wwan", radio.append)
  return radio


def test_boots_count_up_until_a_drive(tmp_path, monkeypatch):
  _fresh(tmp_path, monkeypatch)
  assert [pp.count_boot(True) for _ in range(3)] == [1, 2, 3]
  p = pp.Park(3)
  p.tick(offroad=False, at_home=True)
  assert p.boots == 0 and pp.count_boot(True) == 1


def test_low_park_after_bounce_max_then_cleared_by_a_drive(tmp_path, monkeypatch):
  radio = _fresh(tmp_path, monkeypatch)
  p = pp.Park(pp.BOUNCE_MAX - 1)
  assert not p.tick(offroad=True, at_home=True)
  assert not os.path.exists(pp.LOW_FLAG) and radio == []
  p = pp.Park(pp.BOUNCE_MAX)
  assert p.tick(offroad=True, at_home=True)
  assert os.path.exists(pp.LOW_FLAG) and os.path.exists(pp.NO_SLEEP_FLAG)
  assert radio == [False]                                       # home Wi-Fi carries the reports
  assert not p.tick(offroad=False, at_home=True)
  assert not os.path.exists(pp.LOW_FLAG) and not os.path.exists(pp.NO_SLEEP_FLAG)
  assert radio == [False, True]


def test_low_park_away_keeps_the_radio(tmp_path, monkeypatch):
  radio = _fresh(tmp_path, monkeypatch)
  assert pp.Park(pp.BOUNCE_MAX).tick(offroad=True, at_home=False)
  assert radio == []


def test_report_never_raises():
  def down(*a, **k):
    raise OSError("no route")
  assert not pp.report(down, 11.5, 0.2, True, 2, True)
  got = []
  assert pp.report(lambda path, body, timeout: got.append((path, body)), 11.456, 0.2134, False, 1, False, sleeping=True)
  assert got == [("/battery", {"v": 11.46, "a": 0.213, "home": False, "boots": 1, "low": False, "sleeping": True,
                               "driving": False})]


def _src(mod):
  here = os.path.dirname(os.path.abspath(__file__))
  return open(os.path.join(here, "..", "..", "..", *mod.split("/"))).read()


def test_process_config_low_park_only_offroad(tmp_path):
  # process_config needs opendbc, which CI lacks: take the predicate out of the source and check the wiring as text
  src = _src("system/manager/process_config.py")
  fn = src[src.index("def not_low_park"):]
  fn = fn[:fn.index("\n\n")].replace("/data/canopy/power/low_park", str(tmp_path / "low_park"))
  ns = {"os": os, "Params": object, "car": type("car", (), {"CarParams": object})}
  exec(fn, ns)
  assert ns["not_low_park"](False, None, None)
  (tmp_path / "low_park").touch()
  assert not ns["not_low_park"](False, None, None)
  assert ns["not_low_park"](True, None, None)                   # a drive never waits on it
  for name in ("ui", "modeld_warmup", "updated", "uploader", "models_manager", "backup_manager", "mapd_manager"):
    line = next(ln for ln in src.splitlines() if '"%s"' % name in ln and "Process(" in ln)
    assert "not_low_park" in line, name
  for name in ("pandad", "hardwared", "canopy_sentryd", "canopy_forge_route", "controlsd"):
    line = next(ln for ln in src.splitlines() if '"%s"' % name in ln and "Process(" in ln)
    assert "not_low_park" not in line, name


def test_hardwared_does_not_shut_down_under_no_sleep():
  src = _src("system/hardware/power_monitoring.py")
  assert 'should_shutdown &= not os.path.exists("/data/canopy/power/no_sleep")' in src
  assert src.index("no_sleep") < src.index('should_shutdown |= self.params.get_bool("ForcePowerDown")')
