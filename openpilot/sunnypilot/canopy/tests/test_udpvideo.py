"""Dec 4: live video over UDP. Frames are cut into datagrams that reassemble exactly; only known head units get them;
a new watcher or a loss asks the encoder for a keyframe; old frames are never sent."""
import socket
import threading
import time

from openpilot.sunnypilot.canopy import livevideo as lv
from openpilot.sunnypilot.canopy import udpvideo as uv


def test_pieces_reassemble_and_carry_the_frame():
  data = bytes(range(256)) * 20   # 5120 bytes: five pieces
  ps = uv.pieces(7, True, 1_700_000_000_123_456, data)
  assert len(ps) == 5 and all(len(p) <= uv.HEADER + uv.PIECE for p in ps)
  out = b""
  for i, p in enumerate(ps):
    out += p[uv.HEADER:]
    assert p[:2] == b"CU" and p[2] == 1 and p[3] == 1
    assert int.from_bytes(p[4:8], "big") == 7
    assert int.from_bytes(p[8:10], "big") == i and int.from_bytes(p[10:12], "big") == 5
    assert int.from_bytes(p[12:20], "big") == 1_700_000_000_123_456
  assert out == data and uv.HEADER == 20


def test_header_is_twenty_bytes_and_payload_follows():
  p = uv.pieces(1, False, 5, b"abc")[0]
  assert len(p) == 20 + 3 and p[20:] == b"abc"


def test_subscriptions_need_the_token_off_the_tailnet():
  t = [0.0]
  s = uv.Subs("sekrit", clock=lambda: t[0])
  assert s.on_datagram(b"CUS1nope", ("192.168.43.5", 5000)) is None
  assert s.on_datagram(b"CUS1sekrit", ("192.168.43.5", 5000)) == "sub" and s.pli   # a new watcher starts on a keyframe
  s.pli = False
  assert s.on_datagram(b"CUS1", ("100.71.2.3", 6000)) == "sub"   # the tailnet
  assert s.on_datagram(b"CUS1", ("127.0.0.1", 6001)) == "sub"    # Tailscale's userspace forwarder
  assert s.on_datagram(b"GET /", ("127.0.0.1", 6002)) is None
  assert len(s.live()) == 3
  s.pli = False
  assert s.on_datagram(b"CUP1sekrit", ("192.168.43.5", 5000)) == "pli" and s.pli
  t[0] = 2.0
  s.on_datagram(b"CUS1sekrit", ("192.168.43.5", 5000))
  t[0] = 4.5
  assert s.live() == [("192.168.43.5", 5000)]   # the others went quiet for more than 3 s


class FakeLive:
  def __init__(self, hub):
    self.hub = hub
    self.keyframes = 0

  def start(self):
    pass

  def request_keyframe(self):
    self.keyframes += 1


def test_serve_sends_new_frames_to_a_subscriber_over_real_udp():
  hub = lv.Hub()
  live = FakeLive(hub)
  srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  srv.bind(("127.0.0.1", 0))
  port = srv.getsockname()[1]
  stop = threading.Event()
  th = threading.Thread(target=uv.serve, args=(live, "tok", stop.is_set), kwargs={"sock": srv}, daemon=True)
  th.start()
  cli = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  cli.settimeout(2)
  cli.sendto(b"CUS1", ("127.0.0.1", port))
  time.sleep(0.4)
  assert live.keyframes >= 1   # the new watcher asked for a keyframe
  hub.publish(True, 111, b"K" * 3000)
  got = []
  while len(got) < 3:
    got.append(cli.recv(2048))
  assert [int.from_bytes(g[8:10], "big") for g in got] == [0, 1, 2]
  assert b"".join(g[20:] for g in got) == b"K" * 3000 and got[0][3] == 1
  stop.set()
  th.join(2)


def _xor_rebuild(dgrams, drop):
  """What the head unit does: rebuild the one dropped piece of a group from the others and the parity."""
  data = [d for i, d in enumerate(dgrams) if i != drop]
  par = [d for d in data if d[3] & uv.FLAG_PARITY][0]
  total = int.from_bytes(par[20:24], "big")
  x = bytearray(par[24:])
  for d in data:
    if not d[3] & uv.FLAG_PARITY:
      for j, b in enumerate(d[20:]):
        x[j] ^= b
  idx = int.from_bytes(dgrams[drop][8:10], "big")
  n = (total + uv.PIECE - 1) // uv.PIECE
  size = total - idx * uv.PIECE if idx == n - 1 else uv.PIECE
  return bytes(x[:size])


def test_parity_rebuilds_any_one_lost_piece_per_group():
  data = bytes((i * 7) % 251 for i in range(5000))   # 5 pieces, one group
  ds = uv.datagrams(3, False, 9, data, hevc=True)
  assert len(ds) == 6 and ds[-1][3] & uv.FLAG_PARITY and ds[0][3] & 2   # HEVC flagged
  for drop in range(5):
    assert _xor_rebuild(ds, drop) == ds[drop][20:]


def test_long_frames_get_a_parity_per_eight_pieces():
  ds = uv.datagrams(1, True, 0, b"x" * (uv.PIECE * 17 + 3))
  assert sum(1 for d in ds if d[3] & uv.FLAG_PARITY) == 3 and len(ds) == 18 + 3


def test_rate_backs_off_on_loss_and_climbs_when_clean():
  r = uv.Rate(2_000_000)
  assert r.report(50, 100) == 1_400_000
  assert r.report(3, 100) is None and r.report(3, 100) is None
  assert r.report(3, 100) == 1_540_000   # three clean seconds: up 10 %
  for _ in range(20):
    r.report(100, 900)
  assert r.bps == uv.RATE_MIN


def test_reports_are_parsed():
  s = uv.Subs("t")
  assert s.on_datagram(b"CUR1t 12 180", ("192.168.43.2", 1)) == "report" and s.reports == [(12, 180)]
  assert s.on_datagram(b"CUR1bad 12 180", ("192.168.43.2", 1)) is None


def test_a_head_unit_that_decodes_hevc_says_so():
  s = uv.Subs("t")
  assert s.on_datagram(b"CUH1t", ("192.168.43.2", 1)) == "hevc" and s.hevc_ok
  assert uv.Subs("t").on_datagram(b"CUH1x", ("192.168.43.2", 1)) is None
