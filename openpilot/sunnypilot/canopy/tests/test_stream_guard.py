import pytest

from openpilot.sunnypilot.canopy import stream_guard as sg
from openpilot.sunnypilot.canopy.stream_guard import StreamGuard


@pytest.fixture(autouse=True)
def live_flag(tmp_path, monkeypatch):
  flag = tmp_path / "watching"
  monkeypatch.setattr(sg, "LIVE_FLAG", str(flag))
  return flag


class FakeParams:
  def __init__(self, known=("IsLiveStreaming", "LivestreamRequestKeyframe", "LivestreamEncoderBitrate")):
    self.d, self.known = {}, set(known)

  def get_bool(self, k):
    if k not in self.known:
      raise KeyError(k)   # as the real Params does for a key it has never heard of
    return bool(self.d.get(k))

  def put_bool(self, k, v):
    self.d[k] = bool(v)

  def remove(self, k):
    self.d.pop(k, None)


class Clock:
  def __init__(self):
    self.t = 100.0

  def __call__(self):
    return self.t


def _armed():
  p, c = FakeParams(), Clock()
  p.put_bool("IsLiveStreaming", True)
  g = StreamGuard(p, clock=c)
  assert g.tick(True) is False
  assert g.tick(False) is False and p.get_bool("IsLiveStreaming")   # the transition loop only arms
  return p, c, g


def test_clears_one_loop_after_offroad():
  p, c, g = _armed()
  p.d["LivestreamEncoderBitrate"] = 600000
  assert g.tick(False) is True
  assert not p.get_bool("IsLiveStreaming") and "LivestreamEncoderBitrate" not in p.d


def test_reclears_if_a_dying_hudd_set_it_again():
  p, c, g = _armed()
  g.tick(False)
  p.put_bool("IsLiveStreaming", True)   # a keepalive reached a hudd that was not dead yet
  c.t += 3.0
  assert g.tick(False) is False          # too early: the manager may still be killing it
  c.t += 3.1
  assert g.tick(False) is True and not p.get_bool("IsLiveStreaming")


def test_offroad_stream_started_later_is_left_alone():
  p, c, g = _armed()
  g.tick(False)
  c.t += 6.1
  g.tick(False)
  p.put_bool("IsLiveStreaming", True)    # comma connect, minutes after the car turned off
  c.t += 60
  assert g.tick(False) is False and p.get_bool("IsLiveStreaming")


def test_nothing_to_clear_is_not_a_clear():
  p, c, g = FakeParams(), Clock(), None
  g = StreamGuard(p, clock=c)
  g.tick(True)
  g.tick(False)
  assert g.tick(False) is False


def test_sentry_keeps_the_camera():
  p, c = FakeParams(known=("IsLiveStreaming", "LivestreamRequestKeyframe", "LivestreamEncoderBitrate", "SentryActive")), Clock()
  p.put_bool("IsLiveStreaming", True)
  p.put_bool("SentryActive", True)
  g = StreamGuard(p, clock=c)
  g.tick(True)
  g.tick(False)
  assert g.tick(False) is False
  c.t += 7
  assert g.tick(False) is False and p.get_bool("IsLiveStreaming")


def test_going_onroad_again_disarms():
  p, c, g = _armed()
  assert g.tick(True) is False and p.get_bool("IsLiveStreaming")   # the car came straight back on: the drive's stream is its own
  assert g.tick(True) is False


def test_a_params_failure_never_raises():
  class Broken(FakeParams):
    def put_bool(self, k, v):
      raise OSError("disk")
  p, c = Broken(), Clock()
  p.d["IsLiveStreaming"] = True
  g = StreamGuard(p, clock=c)
  g.tick(True)
  g.tick(False)
  assert g.tick(False) is False


def test_a_flag_left_from_before_is_removed_when_the_manager_starts(live_flag):
  live_flag.write_text("")
  StreamGuard(FakeParams(), clock=Clock())
  assert not live_flag.exists()


def test_the_road_view_flag_goes_when_the_car_turns_off(live_flag):
  p, c = FakeParams(), Clock()
  g = StreamGuard(p, clock=c)
  assert g.tick(True) is False
  live_flag.write_text("")              # hudd was killed while a head unit watched
  assert g.tick(False) is False and live_flag.exists()   # the transition loop only arms
  assert g.tick(False) is True and not live_flag.exists()


def test_the_road_view_flag_goes_even_while_sentry_watches(live_flag):
  p, c = FakeParams(known=("IsLiveStreaming", "LivestreamRequestKeyframe", "LivestreamEncoderBitrate", "SentryActive")), Clock()
  g = StreamGuard(p, clock=c)
  g.tick(True)
  live_flag.write_text("")
  p.put_bool("SentryActive", True)
  g.tick(False)
  g.tick(False)
  assert not live_flag.exists()   # Sentry runs camerad on its own gate, the road view flag is never its
