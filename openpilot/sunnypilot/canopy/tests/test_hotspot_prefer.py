import json
import subprocess

from openpilot.sunnypilot.canopy import hotspot_prefer as hp

PHONE = "cd221638-ec1d-4d1e-86c8-46ffd8f28e45"
HOME = "20be499f-ae98-4452-9bf3-c45a283da482"
TETHER = "b46a548f-5686-42dd-83e2-e9e4249a2475"


class FakeNM:
  """The comma as seen on Dec 19: the phone (priority 20), home Wi-Fi (10) and openpilot's own tethering AP."""

  def __init__(self, active=HOME, scan=None, fail=False):
    self.active, self.fail, self.ups, self.scans = active, fail, [], 0
    self._scan = {"Daly WiFi Lompoc": 100, "Mark's Phone": 93} if scan is None else scan

  def wifi_connections(self):
    rows = [("sunnypilot connection Mark's Phone", PHONE), ("Hotspot", TETHER), ("openpilot connection Daly WiFi Lompoc", HOME)]
    return [{"name": n, "uuid": u, "device": "wlan0" if u == self.active else ""} for n, u in rows]

  def ssid_mode(self, uuid):
    return {PHONE: ("Mark's Phone", "infrastructure"), HOME: ("Daly WiFi Lompoc", "infrastructure"),
            TETHER: ("weedle-59a0", "ap")}[uuid]

  def scan(self):
    self.scans += 1
    return dict(self._scan)

  def activate(self, uuid):
    self.ups.append(uuid)
    if self.fail:
      raise RuntimeError("nmcli connection up: timeout")
    self.active = uuid


def make(nm, onroad=True, off=False, t=None, tmp_path=None):
  t = t if t is not None else {"now": 1000.0}
  logged = []
  p = hp.HotspotPrefer(nm=nm, onroad=lambda: onroad, clock=lambda: t["now"], ssid=lambda: "Mark's Phone",
                       off=lambda: off, log_file=str(tmp_path / "hs.log") if tmp_path else None, log=logged.append)
  return p, t, logged


def test_split_terse_unescapes_colons_and_backslashes():
  assert hp.split_terse(r"*:Mark's Phone:93:7A\:5E\:D4") == ["*", "Mark's Phone", "93", "7A:5E:D4"]
  assert hp.split_terse(r"a\\b:c") == ["a\\b", "c"]


def test_onroad_on_home_wifi_with_the_phone_in_view_switches_once_and_logs(tmp_path):
  nm = FakeNM()
  p, t, logged = make(nm, tmp_path=tmp_path)
  ev = p.step()
  assert nm.ups == [PHONE] and ev["ok"] and ev["from"].endswith("Daly WiFi Lompoc") and ev["signal"] == 93
  assert logged == [ev] and p.state["switches"] == 1
  assert json.loads((tmp_path / "hs.log").read_text().splitlines()[-1])["to"] == "sunnypilot connection Mark's Phone"
  t["now"] += 120
  assert p.step() is None and p.state["why"] == "on_hotspot" and nm.ups == [PHONE]


def test_offroad_leaves_wifi_alone():
  nm = FakeNM()
  p, _, _ = make(nm, onroad=False)
  assert p.step() is None and nm.ups == [] and nm.scans == 0 and p.state["why"] == "offroad"


def test_off_flag_leaves_wifi_alone():
  nm = FakeNM()
  p, _, _ = make(nm, off=True)
  assert p.step() is None and nm.ups == [] and p.state["why"] == "off"


def test_never_drops_a_working_hotspot_for_home_wifi():
  nm = FakeNM(active=PHONE, scan={"Daly WiFi Lompoc": 100, "Mark's Phone": 20})
  p, _, _ = make(nm)
  for _ in range(5):
    assert p.step() is None
  assert nm.ups == [] and nm.scans == 0 and p.state["why"] == "on_hotspot"


def test_phone_not_seen_or_weak_does_nothing():
  nm = FakeNM(scan={"Daly WiFi Lompoc": 100})
  p, _, _ = make(nm)
  assert p.step() is None and p.state["why"] == "not_seen"
  nm._scan = {"Mark's Phone": hp.MIN_SIGNAL - 1}
  assert p.step() is None and p.state["why"] == "weak" and nm.ups == []


def test_comma_tethering_is_left_alone():
  nm = FakeNM(active=TETHER)
  p, _, _ = make(nm)
  assert p.step() is None and p.state["why"] == "tethering" and nm.ups == []


def test_failed_switch_is_retried_at_most_once_a_minute():
  nm = FakeNM(fail=True)
  p, t, logged = make(nm)
  ev = p.step()
  assert not ev["ok"] and "timeout" in ev["err"] and p.state["switches"] == 0
  t["now"] += hp.RETRY_S - 1
  assert p.step() is None and p.state["why"] == "debounce"
  t["now"] += 1
  assert p.step() is not None and len(nm.ups) == 2 and len(logged) == 2


def test_no_saved_phone_connection_does_nothing():
  nm = FakeNM()
  p, _, _ = make(nm)
  p._ssid = lambda: "Someone Else"
  assert p.step() is None and p.state["why"] == "not_saved" and nm.ups == []


def test_loop_keeps_going_when_nmcli_throws():
  class Boom:
    def wifi_connections(self):
      raise FileNotFoundError("nmcli")

  p, _, _ = make(Boom())
  n = {"i": 0}

  def sleep(_):
    n["i"] += 1
    if n["i"] >= 3:
      raise KeyboardInterrupt

  try:
    hp.loop(p, sleep=sleep)
  except KeyboardInterrupt:
    pass
  assert n["i"] == 3 and "nmcli" in p.state["err"]


def test_nmcli_parses_the_real_output_and_targets_wlan0():
  calls = []
  out = {
    "-g": "Mark's Phone\ninfrastructure\n",
    "connection show": "sunnypilot connection Mark's Phone:%s:802-11-wireless:wlan0\nlte:x:gsm:\n" % PHONE,
    "wifi list": "Daly WiFi Lompoc:100\nMark's Phone:93\nMark's Phone:60\n:65\n",
    "connection up": "",
  }

  def run(args, **kw):
    calls.append(args)
    key = next(k for k in out if k in " ".join(args))
    return subprocess.CompletedProcess(args, 0, out[key], "")

  nm = hp.Nmcli(run=run)
  assert nm.wifi_connections() == [{"name": "sunnypilot connection Mark's Phone", "uuid": PHONE, "device": "wlan0"}]
  assert nm.scan() == {"Daly WiFi Lompoc": 100, "Mark's Phone": 93}
  assert nm.ssid_mode(PHONE) == ("Mark's Phone", "infrastructure")
  nm.activate(PHONE)
  assert calls[-1] == ["nmcli", "connection", "up", "uuid", PHONE, "ifname", "wlan0"]


def test_hotspot_ssid_file_overrides_the_default(tmp_path):
  f = tmp_path / "ssid"
  assert hp.hotspot_ssid(str(f)) == hp.HOTSPOT_SSID
  f.write_text("Pixel 9\n")
  assert hp.hotspot_ssid(str(f)) == "Pixel 9"
