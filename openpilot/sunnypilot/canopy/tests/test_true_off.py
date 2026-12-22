"""True off (Dec 22): before poweroff the panda is set silent, heartbeat check off, power save off, so its stop-mode
wake (a reset that boots the comma again) never happens. Never raises; a flag file restores the stock shutdown."""
import json

from openpilot.sunnypilot.canopy import true_off as to


class FakePanda:
  def __init__(self, fail=None):
    self.calls, self.fail, self.closed = [], fail, False
    self.ps, self.safety = True, 23

  def _do(self, name):
    self.calls.append(name)
    if name == self.fail:
      raise IOError("spi")

  def set_safety_mode(self, m):
    self._do("safety")
    self.safety = m

  def set_heartbeat_disabled(self):
    self._do("hb_off")

  def set_power_save(self, on):
    self._do("ps")
    self.ps = bool(on)

  def set_fan_power(self, pct):
    self._do("fan")

  def health(self):
    return {"power_save_enabled": self.ps, "safety_mode": self.safety, "ignition_line": 0, "car_harness_status": 2}

  def close(self):
    self.closed = True


def _dir(tmp_path, monkeypatch):
  d = str(tmp_path / "power")
  monkeypatch.setattr(to, "DIR", d)
  monkeypatch.setattr(to, "STOCK_FLAG", d + "/stock_off")
  monkeypatch.setattr(to, "NOTE", d + "/last_shutdown.json")
  return d


def test_hold_off_sets_silent_heartbeat_off_power_save_off(tmp_path, monkeypatch):
  _dir(tmp_path, monkeypatch)
  p = FakePanda()
  assert to.hold_off("DoShutdown x", open_panda=lambda: p, now=lambda: 5.0)
  assert p.calls[:3] == ["safety", "hb_off", "ps"] and p.safety == 0 and not p.ps and p.closed
  note = json.load(open(to.NOTE))
  assert note["held"] and note["reason"] == "DoShutdown x" and note["harness"] == 2


def test_fan_failure_does_not_spoil_the_hold(tmp_path, monkeypatch):
  _dir(tmp_path, monkeypatch)
  assert to.hold_off(open_panda=lambda: FakePanda(fail="fan"))


def test_panda_error_is_a_stock_shutdown_not_a_crash(tmp_path, monkeypatch):
  _dir(tmp_path, monkeypatch)
  p = FakePanda(fail="hb_off")
  assert not to.hold_off(open_panda=lambda: p)
  assert p.closed and "OSError" in json.load(open(to.NOTE))["error"]


def test_no_panda_and_open_failure(tmp_path, monkeypatch):
  _dir(tmp_path, monkeypatch)
  assert not to.hold_off(open_panda=lambda: None)

  def boom():
    raise RuntimeError("no spi")
  assert not to.hold_off(open_panda=boom)


def test_stock_flag_skips_without_touching_the_panda(tmp_path, monkeypatch):
  d = _dir(tmp_path, monkeypatch)
  import os
  os.makedirs(d)
  open(to.STOCK_FLAG, "w").close()
  p = FakePanda()
  assert not to.hold_off(open_panda=lambda: p)
  assert p.calls == [] and json.load(open(to.NOTE))["skipped"] == "stock_off"


def test_bytes_reason_is_kept_as_text(tmp_path, monkeypatch):
  _dir(tmp_path, monkeypatch)
  assert to.hold_off(b"DoShutdown", open_panda=FakePanda)
