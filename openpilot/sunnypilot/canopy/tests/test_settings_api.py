"""canopy/settings_api.py and hudd's /settings routes: the head unit's Comma switches."""
import io
import json

from openpilot.sunnypilot.canopy import settings_api, settings_store
from openpilot.sunnypilot.canopy.tests.test_parkcam import FakeGet, _load_hudd


class UnknownKeyName(Exception):
  pass


class FakeParams:
  def __init__(self, known=None):
    self.store = {}
    self.known = known

  def _check(self, k):
    if self.known is not None and k not in self.known:
      raise UnknownKeyName(k)

  def get(self, k, return_default=False):
    self._check(k)
    return self.store.get(k, 0)

  def get_bool(self, k):
    self._check(k)
    return bool(self.store.get(k, False))

  def put(self, k, v, block=False):
    self._check(k)
    self.store[k] = v

  def put_bool(self, k, v, block=False):
    self._check(k)
    self.store[k] = bool(v)


def test_snapshot_lists_switches_without_the_feed_itself(tmp_path):
  snap = settings_api.snapshot(FakeParams(), base_dir=str(tmp_path), boost=False)
  keys = [f["key"] for f in snap["flags"]]
  assert "hud" not in keys                       # turning it off would cut the screen that asks
  assert "look_ahead" in keys and "turn_release" in keys
  assert {p["name"] for p in snap["params"]} == {p.name for p in settings_store.PARAMS}
  auto = next(p for p in snap["params"] if p["name"] == "AutoLaneChangeTimer")
  assert auto["labels"][0] == "off" and len(auto["labels"]) == len(auto["values"])
  assert "boost" not in snap and "assist" not in snap


def test_snapshot_leaves_out_params_this_openpilot_lacks(tmp_path):
  snap = settings_api.snapshot(FakeParams(known={"QuietMode"}), base_dir=str(tmp_path), boost=False)
  assert [p["name"] for p in snap["params"]] == ["QuietMode"]


def test_display_flags_change_while_driving(tmp_path):
  code, r = settings_api.apply({"flag": "look_ahead", "on": False}, parked=False, base_dir=str(tmp_path))
  assert code == 200 and r["on"] is False
  assert (tmp_path / "lookahead_off").exists()


def test_steering_changes_need_park(tmp_path):
  p = FakeParams()
  assert settings_api.apply({"flag": "turn_release", "on": False}, parked=False, base_dir=str(tmp_path))[0] == 409
  assert not (tmp_path / "turn_release.off").exists()
  assert settings_api.apply({"param": "CameraOffset", "value": 10}, parked=False, params=p)[0] == 409
  assert p.store == {}
  code, r = settings_api.apply({"param": "AutoLaneChangeTimer", "value": 2}, parked=True, params=p)
  assert code == 200 and p.store["AutoLaneChangeTimer"] == 2


def test_bad_requests_are_refused(tmp_path):
  p = FakeParams()
  assert settings_api.apply({"flag": "hud", "on": False}, True, base_dir=str(tmp_path))[0] == 403
  assert settings_api.apply({"flag": "nope", "on": True}, True, base_dir=str(tmp_path))[0] == 404
  assert settings_api.apply({"flag": "look_ahead", "on": "yes"}, True, base_dir=str(tmp_path))[0] == 400
  assert settings_api.apply({"param": "CameraOffset", "value": 999}, True, params=p)[0] == 400
  assert settings_api.apply({"param": "QuietMode", "value": 1}, True, params=p)[0] == 400
  assert settings_api.apply({"param": "Nope", "value": 1}, True, params=p)[0] == 404
  assert settings_api.apply([], True)[0] == 400
  assert p.store == {}


def test_parked_gate_reads_the_gear(monkeypatch):
  hudd = _load_hudd(monkeypatch)
  assert hudd.parked_now(onroad=False)
  hudd._car.update(gear="drive", t=100.0)
  assert not hudd.parked_now(now=100.5, onroad=True)
  hudd._car.update(gear="park", t=100.0)
  assert hudd.parked_now(now=100.5, onroad=True)
  assert not hudd.parked_now(now=103.0, onroad=True)   # a stale Park is not Park


def test_routes(monkeypatch, tmp_path):
  hudd = _load_hudd(monkeypatch)
  monkeypatch.setattr(hudd, "parked_now", lambda: False)
  monkeypatch.setattr(hudd.settings_api, "snapshot", lambda: {"ok": True, "flags": [], "params": []})
  g = FakeGet("/settings")
  hudd.H.do_GET(g)
  assert g.status == 200 and g.json["parked"] is False

  seen = []
  monkeypatch.setattr(hudd.settings_api, "apply", lambda d, parked: (seen.append((d, parked)) or (409, {"ok": False, "error": "park"})))
  body = json.dumps({"param": "CameraOffset", "value": 5}).encode()
  p = FakeGet("/settings")
  p.headers = {"Content-Length": str(len(body))}
  p.rfile = io.BytesIO(body)
  hudd.H.do_POST(p)
  assert p.status == 409 and seen == [({"param": "CameraOffset", "value": 5}, False)]


def test_onroad_reads_isoffroad(monkeypatch):
  hudd = _load_hudd(monkeypatch)
  asked = []

  class P:
    def get_bool(self, k):
      asked.append(k)
      if k != "IsOffroad":
        raise KeyError(k)
      return True

  monkeypatch.setattr(hudd, "_params", P())
  assert hudd.onroad_now() is False and asked == ["IsOffroad"]
  assert hudd.parked_now() is True

  class Broken:
    def get_bool(self, k):
      raise RuntimeError("unknown key")

  monkeypatch.setattr(hudd, "_params", Broken())
  assert hudd.onroad_now() is True                 # hudd only runs onroad
  hudd._car.update(gear=None, t=0.0)
  assert hudd.parked_now() is False                # and then only a fresh Park opens the steering settings
