import json

import pytest

from openpilot.sunnypilot.canopy import livevideo as lv
from openpilot.sunnypilot.canopy import webrtc_proxy as wp


class FakeParams:
  def __init__(self, **d):
    self.d = dict(d)
    self.log = []

  def get(self, k):
    return self.d.get(k)

  def get_bool(self, k):
    return bool(self.d.get(k))

  def put_bool(self, k, v):
    self.d[k] = bool(v)
    self.log.append((k, bool(v)))

  def put(self, k, v):
    self.d[k] = v
    self.log.append((k, v))

  def remove(self, k):
    self.d.pop(k, None)


class Clock:
  def __init__(self):
    self.t = 100.0

  def __call__(self):
    return self.t


class FakeLive:
  """A LiveVideo stand-in: a real Hub, start() publishes the frames a running encoder would send."""

  def __init__(self, frames_on_start=(), clock=None):
    self.hub = lv.Hub()
    self.starts = 0
    self.viewer = 0
    self._running = False
    self._frames_on_start = list(frames_on_start)

  def start(self):
    self.starts += 1
    self._running = True
    for hevc in self._frames_on_start:
      self.hub.publish(True, 1, b"k", hevc)
    self._frames_on_start = []

  def running(self):
    return self._running

  def webrtc_viewer(self):
    self.viewer += 1


OFFER = json.dumps({"sdp": "v=0\r\n", "camera": "road", "timeout_s": 99999}).encode()


def _offer(raw=OFFER, client="192.168.43.1", local=("192.168.43.75", 8870), params=None, live=None, off=False,
           ready=True, reply=(200, b'{"sdp": "answer", "type": "answer"}')):
  params = params if params is not None else FakeParams(LivestreamCodec="h264")
  live = live if live is not None else FakeLive()
  posted = []

  def post(body):
    posted.append(body)
    return reply
  clock = Clock()

  def sleep(s):
    clock.t += s
  code, obj = wp.handle_offer(client, local, raw, params, live, off, connect=lambda a: ready, post=post,
                              clock=clock, sleep=sleep)
  return code, obj, posted, params, live


def test_loopback_is_refused_tailscale_arrives_as_loopback():
  for addr in ("127.0.0.1", "::1", "127.0.0.5"):
    code, obj, posted, _, _ = _offer(client=addr)
    assert code == 403 and obj["error"] == "local only" and not posted
  assert wp.handle_keep("127.0.0.1", FakeLive(), False)[0] == 403


def test_off_flags_answer_off():
  code, obj, posted, params, _ = _offer(off=True)
  assert code == 503 and obj["error"] == "off" and not posted and not params.log
  assert wp.handle_keep("192.168.43.1", FakeLive(), True) == (503, {"ok": False, "error": "off"})


def test_body_is_built_with_bind_address_and_capped_timeout():
  code, obj, posted, _, live = _offer()
  assert code == 200 and obj == {"sdp": "answer", "type": "answer"}   # webrtcd's reply as is
  assert posted == [{"sdp": "v=0\r\n", "cameras": ["road"], "enabled": True, "bridge_services_in": [],
                     "bridge_services_out": [], "bind_address": "192.168.43.75", "timeout_s": 4 * 3600}]
  assert live.viewer == 1 and live.starts == 1


def test_camera_default_and_timeout_passthrough():
  raw = json.dumps({"sdp": "x", "timeout_s": 600}).encode()
  _, _, posted, _, _ = _offer(raw=raw, local=("::ffff:10.0.0.2", 8870, 0, 0))
  assert posted[0]["cameras"] == ["road"] and posted[0]["timeout_s"] == 600 and posted[0]["bind_address"] == "10.0.0.2"
  _, _, posted, _, _ = _offer(raw=json.dumps({"sdp": "x", "camera": "wideRoad"}).encode())
  assert posted[0]["cameras"] == ["wideRoad"] and posted[0]["timeout_s"] is None


@pytest.mark.parametrize("body", [{}, {"sdp": ""}, {"sdp": "x", "camera": "driver"}, {"sdp": "x", "timeout_s": -1},
                                  {"sdp": "x", "timeout_s": "long"}, [1]])
def test_bad_bodies_are_400(body):
  code, _, posted, _, _ = _offer(raw=json.dumps(body).encode())
  assert code == 400 and not posted


def test_webrtcd_not_up_is_503_starting():
  code, obj, posted, _, _ = _offer(ready=False)
  assert code == 503 and obj["error"] == "starting" and not posted


def test_webrtcd_error_status_and_json_are_passed_through():
  code, obj, _, _, _ = _offer(reply=(500, b'{"error": "exception"}'))
  assert code == 500 and obj == {"error": "exception"}
  code, obj, _, _, _ = _offer(reply=(200, b"not json"))
  assert code == 502


def test_needs_bounce_only_for_a_running_hevc_encoder():
  assert wp.needs_bounce(True, True)
  assert not wp.needs_bounce(True, False)
  assert not wp.needs_bounce(False, True)
  assert not wp.needs_bounce(False, False)


def test_stopped_encoder_just_sets_h264_and_starts():
  params = FakeParams(LivestreamCodec="hevc")
  code, _, _, params, live = _offer(params=params)
  assert code == 200 and params.d["LivestreamCodec"] == "h264"
  assert ("IsLiveStreaming", False) not in params.log   # no bounce: encoderd reads the codec when it starts
  assert live.starts == 1


def test_running_h264_encoder_is_not_bounced():
  params = FakeParams(LivestreamCodec="h264", IsLiveStreaming=True)
  code, _, _, params, _ = _offer(params=params, live=FakeLive(frames_on_start=[False]))
  assert code == 200 and ("IsLiveStreaming", False) not in params.log


def test_running_hevc_encoder_is_bounced_to_h264():
  params = FakeParams(LivestreamCodec="hevc", IsLiveStreaming=True)
  live = FakeLive(frames_on_start=[True])
  ok = wp.ensure_h264(params, live, probe_s=0.2, quiet_s=0.05)
  assert ok
  assert params.d["LivestreamCodec"] == "h264"
  i = params.log.index(("IsLiveStreaming", False))
  assert params.log[i + 1] == ("IsLiveStreaming", True) and params.d["IsLiveStreaming"] is True
  assert params.log.index(("LivestreamCodec", "h264")) < i   # the codec is set before the encoder reopens


def test_no_frame_falls_back_to_the_codec_param():
  live = FakeLive()
  assert wp.running_hevc(live, True, "hevc", probe_s=0.01) is True
  assert wp.running_hevc(live, True, "h264", probe_s=0.01) is False
  assert wp.running_hevc(live, False, "hevc", probe_s=0.01) is False


def test_bounce_that_never_goes_quiet_reports_false():
  params = FakeParams(IsLiveStreaming=True)
  live = FakeLive()
  t = [0.0]

  class Busy(lv.Hub):
    def after(self, last, timeout, need_key=False):
      t[0] += 0.5
      return lv.Frame(last + 1, False, 0, b"p")
  live.hub = Busy()
  assert wp.bounce(params, live, clock=lambda: t[0], bounce_s=4.0, quiet_s=1.0) is False
  assert params.d["IsLiveStreaming"] is True   # always back on


def test_keep_touches_and_marks_the_viewer():
  live = FakeLive()
  assert wp.handle_keep("192.168.43.1", live, False) == (200, {"ok": True})
  assert live.viewer == 1 and live.starts == 1
  wp.handle_keep("192.168.43.1", live, False)
  assert live.starts == 1   # already running: only touched


def test_want_hevc_is_a_noop_while_a_webrtc_viewer_is_active():
  clock = Clock()
  p = FakeParams(LivestreamCodec="h264")
  def no_sub():
    raise OSError("no encoder in tests")
  live = lv.LiveVideo(params=p, clock=clock, sub_factory=no_sub)
  live.want_hevc()
  assert p.d["LivestreamCodec"] == "hevc"   # no viewer: the head unit gets HEVC as before
  p.d["LivestreamCodec"] = "h264"
  wp.handle_keep("192.168.43.1", live, False)
  live.want_hevc()
  assert p.d["LivestreamCodec"] == "h264"
  clock.t += lv.WEBRTC_HOLD_S - 1
  live.want_hevc()
  assert p.d["LivestreamCodec"] == "h264"
  clock.t += 2   # the viewer stopped calling keep over 30 s ago
  live.want_hevc()
  assert p.d["LivestreamCodec"] == "hevc"


def test_stream_request_body_defaults_unchanged_for_comma_connect():
  from dataclasses import asdict
  from openpilot.system.webrtc.helpers import StreamRequestBody, session_timeout_s
  b = StreamRequestBody(sdp="x", cameras=["road"], enabled=True)
  assert b.bind_address is None and b.timeout_s is None
  assert b.bridge_services_in == [] and b.bridge_services_out == []
  assert StreamRequestBody(**asdict(b)) == b
  assert session_timeout_s(None) == 300 and session_timeout_s(0) == 300 and session_timeout_s("x") == 300
  assert session_timeout_s(600) == 600 and session_timeout_s(10 ** 9) == 4 * 3600
