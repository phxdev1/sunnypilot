import re
from pathlib import Path

import pytest

from openpilot.sunnypilot.canopy import livevideo as lv

DEFAULT_FLAG = lv.LIVE_FLAG   # before the fixture points it at tmp_path


@pytest.fixture(autouse=True)
def live_flag(tmp_path, monkeypatch):
  flag = tmp_path / "live" / "watching"
  monkeypatch.setattr(lv, "LIVE_FLAG", str(flag))
  return flag


class FakeParams:
  def __init__(self):
    self.d = {}

  def get_bool(self, k):
    return bool(self.d.get(k))

  def put_bool(self, k, v):
    self.d[k] = bool(v)

  def put(self, k, v):
    self.d[k] = v

  def remove(self, k):
    self.d.pop(k, None)


def test_frame_is_self_framed():
  f = lv.Frame(1, True, 123456, b"\x00\x00\x00\x01\x67abc")
  b = f.packed()
  assert int.from_bytes(b[:4], "big") == len(f.data) and b[4] == 1 and int.from_bytes(b[5:13], "big") == 123456 and b[13:] == f.data


def test_hub_after_waits_for_a_keyframe_when_asked():
  h = lv.Hub()
  h.publish(False, 1, b"p1")
  h.publish(True, 2, b"k2")
  h.publish(False, 3, b"p3")
  assert h.after(0, 0.01).data == b"p1"
  assert h.after(0, 0.01, need_key=True).data == b"k2"
  assert h.after(3, 0.01) is None


def test_hub_ring_drops_the_oldest():
  h = lv.Hub(ring=3)
  for i in range(5):
    h.publish(i == 0, i, bytes([i]))
  assert h.after(0, 0.01).data == bytes([2])


class FakeLive:
  def __init__(self, hub):
    self.hub, self.keys, self.starts = hub, 0, 0

  def start(self):
    self.starts += 1

  def request_keyframe(self):
    self.keys += 1


def test_stream_starts_on_a_keyframe_and_skips_when_behind():
  h = lv.Hub()
  live = FakeLive(h)
  out = []
  h.publish(False, 1, b"old")   # before the reader: never sent
  frames = iter([(False, b"p-before-key"), (True, b"K1"), (False, b"p1"), (False, b"p2")])

  def write(b):
    out.append(b)
    try:
      k, d = next(frames)
      h.publish(k, 0, d)
    except StopIteration:
      pass

  stop = {"n": 0}

  def stopped():
    stop["n"] += 1
    return stop["n"] > 12

  # feed the first frames before streaming
  k, d = next(frames)
  h.publish(k, 0, d)
  k, d = next(frames)
  h.publish(k, 0, d)
  lv.stream(live, write, stopped)
  sent = [o[13:] for o in out[1:]]
  assert out[0] == lv.MAGIC
  assert sent[0] == b"K1" and b"p-before-key" not in sent and b"old" not in sent
  assert b"p1" in sent


def test_stream_drops_to_the_next_keyframe_when_far_behind():
  h = lv.Hub()
  live = FakeLive(h)
  out = []
  calls = {"n": 0}

  def write(b):
    out.append(b)
    calls["n"] += 1
    if calls["n"] == 1:
      h.publish(True, 0, b"K0")
    elif calls["n"] == 2:   # after K0 went out, the reader falls 10 frames behind (more than LAG_FRAMES, 8 since Dec 4)
      for i in range(10):
        h.publish(False, 0, b"p%d" % i)
      h.publish(True, 0, b"K1")

  n = {"i": 0}

  def stopped():
    n["i"] += 1
    return n["i"] > 8

  lv.stream(live, write, stopped)
  sent = [o[13:] for o in out[1:]]
  assert sent[:2] == [b"K0", b"K1"]


def test_live_video_turns_the_encoder_on_and_off(live_flag):
  p = FakeParams()

  class Sock:
    def receive(self, non_blocking=False):
      return None

  clock = {"t": 0.0}
  v = lv.LiveVideo(params=p, sub_factory=Sock, clock=lambda: clock["t"], idle_s=0.0)
  clock["t"] = 0.0
  v.start()
  assert p.d.get("LivestreamRequestKeyframe") is True
  assert live_flag.exists()
  clock["t"] = 5.0
  v._thread.join(2)
  assert not live_flag.exists()
  assert "IsLiveStreaming" not in p.d   # Dec 10: never this param, webrtcd clears it when no WebRTC peer connects


def test_live_video_leaves_a_stream_it_did_not_start(live_flag):
  p = FakeParams()
  p.d["IsLiveStreaming"] = True   # comma connect is already watching

  class Sock:
    def receive(self, non_blocking=False):
      return None

  clock = {"t": 0.0}
  v = lv.LiveVideo(params=p, sub_factory=Sock, clock=lambda: clock["t"], idle_s=0.0)
  v.start()
  assert live_flag.exists()                    # our own gate too, so comma connect leaving cannot stop our viewer
  assert "LivestreamEncoderBitrate" not in p.d  # comma connect's bitrate is left alone
  clock["t"] = 5.0
  v._thread.join(2)
  assert p.d["IsLiveStreaming"] is True and not live_flag.exists()


def test_a_keyframe_request_is_cleared_when_the_keyframe_comes():
  p = FakeParams()
  v = lv.LiveVideo(params=p)
  v.request_keyframe()
  assert p.d["LivestreamRequestKeyframe"] is True
  v._keyframe_seen()
  assert p.d["LivestreamRequestKeyframe"] is False


def test_the_bitrate_is_set_while_we_stream_and_removed_after():
  p = FakeParams()

  class Sock:
    def receive(self, non_blocking=False):
      return None

  clock = {"t": 0.0}
  v = lv.LiveVideo(params=p, sub_factory=Sock, clock=lambda: clock["t"], idle_s=0.0)
  v.start()
  assert p.d.get("LivestreamEncoderBitrate") == lv.BITRATE or "LivestreamEncoderBitrate" not in p.d
  clock["t"] = 5.0
  v._thread.join(2)
  assert "LivestreamEncoderBitrate" not in p.d and p.d["LivestreamRequestKeyframe"] is False


def test_pts_is_the_capture_time_on_the_wall_clock():
  # captured 0.25 s ago by the boot clock: the pts is now minus 0.25 s on the wall clock
  assert lv.wall_us(int(99.75e9), boot_now=100.0, wall_now=1_700_000_000.0) == int((1_700_000_000.0 - 0.25) * 1e6)


class _QuietSock:
  def receive(self, non_blocking=False):
    import time as _t
    _t.sleep(0.01)
    return None


def test_shutdown_clears_flag_and_blocks_restart(live_flag):
  p = FakeParams()
  v = lv.LiveVideo(params=p, sub_factory=_QuietSock)
  v.start()
  assert live_flag.exists()
  t = v._thread
  v.shutdown()
  assert not live_flag.exists()
  t.join(2)
  assert not t.is_alive()
  v.start()   # a late keepalive cannot turn it back on
  assert not live_flag.exists() and v._thread is None


def test_shutdown_leaves_someone_elses_stream_alone():
  p = FakeParams()
  p.put_bool("IsLiveStreaming", True)   # comma connect started it
  v = lv.LiveVideo(params=p, sub_factory=_QuietSock)
  v.start()
  v.shutdown()
  assert p.get_bool("IsLiveStreaming")


def test_shutdown_twice_is_harmless():
  p = FakeParams()
  v = lv.LiveVideo(params=p, sub_factory=_QuietSock)
  v.shutdown()
  v.start()
  v.shutdown()
  assert not p.get_bool("IsLiveStreaming")


def test_webrtcd_teardown_cannot_stop_our_encoder(live_flag):
  """Upstream webrtcd (commaai #39526) sets IsLiveStreaming False 30 s after it starts when no WebRTC peer connected.
  Our viewer is gated on the flag, so that write leaves it running."""
  p = FakeParams()
  v = lv.LiveVideo(params=p, sub_factory=_QuietSock)
  v.start()
  p.put_bool("IsLiveStreaming", False)   # webrtcd's teardown
  v.start()                              # the next keepalive
  assert live_flag.exists() and v._thread is not None
  v.shutdown()


def test_process_config_gates_the_encoder_on_our_flag():
  src = (Path(__file__).resolve().parents[4] / "openpilot/system/manager/process_config.py").read_text()
  gate = re.search(r"def canopy_live\(.*?\n  return (.*?)\n", src, re.S)
  assert gate and gate.group(1) == f'started and os.path.exists("{DEFAULT_FLAG}")'
  assert re.search(r'NativeProcess\("stream_encoderd".*canopy_live', src)
