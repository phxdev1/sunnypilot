"""Dec 4: the live road video over UDP, for low latency (Mark: "a proper, low latency streaming mechanic").

GET /video sends the same H.264 over TCP, where one late or lost packet holds every frame behind it (head-of-line
blocking) and the reader can only skip once it is already late. Here each frame goes out the moment the encoder makes
it, cut into datagrams; nothing is ever resent or queued. A frame that loses a piece is simply not shown, and the head
unit asks for a keyframe (a PLI) so the picture is whole again within one frame time.

Wire format, version 1, all big endian. Head unit to comma, on UDP PORT:
  b"CUS1" + token (utf-8)       subscribe and keep alive; sent every 0.5 s. Expires after SUB_TTL_S without one.
  b"CUP1" + token               picture loss: send a keyframe now.
Comma to head unit, to the address the subscription came from:
  b"CU" u8 version(1) u8 flags(bit0 keyframe) u32 frame seq u16 piece index u16 piece count u64 pts_us, payload
A frame is its pieces' payloads in index order: Annex B H.264 exactly as GET /video carries it.

Loopback (Tailscale's userspace forwarder) and the tailnet need no token; anyone else on the hotspot needs hudd's
local token, as for HTTP.
"""
import ipaddress
import secrets
import socket
import threading
import time

PORT = 8872
HEADER = 20
PIECE = 1180          # payload per datagram: 1200 bytes on the wire, under any path MTU we meet (Tailscale's is 1280)
SUB_TTL_S = 3.0
VERSION = 1
TAILNET = ipaddress.ip_network("100.64.0.0/10")


def pieces(seq, key, pts_us, data, piece=PIECE):
  """The datagrams for one frame."""
  n = max(1, (len(data) + piece - 1) // piece)
  out = []
  for i in range(n):
    head = b"CU" + bytes([VERSION, 1 if key else 0]) + int(seq & 0xFFFFFFFF).to_bytes(4, "big") + i.to_bytes(2, "big") + n.to_bytes(2, "big") + int(pts_us).to_bytes(8, "big")
    out.append(head + data[i * piece:(i + 1) * piece])
  return out


def trusted(addr):
  """Loopback and the tailnet: no token needed."""
  try:
    ip = ipaddress.ip_address(addr)
  except ValueError:
    return False
  return ip.is_loopback or ip in TAILNET


class Subs:
  """Who is watching: address -> last keepalive. Pure, so the test can drive it."""

  def __init__(self, token, clock=time.monotonic):
    self._token, self._clock = token, clock
    self._subs = {}
    self._lock = threading.Lock()
    self.pli = False

  def on_datagram(self, data, addr):
    """Handles one datagram from a head unit. Returns 'sub', 'pli' or None (refused or not ours)."""
    kind = data[:4]
    if kind not in (b"CUS1", b"CUP1"):
      return None
    tok = data[4:].decode("utf-8", "replace").strip()
    if not trusted(addr[0]) and not (tok and self._token and secrets.compare_digest(tok, self._token)):
      return None
    with self._lock:
      new = addr not in self._subs
      self._subs[addr] = self._clock()
    if kind == b"CUP1" or new:
      self.pli = True   # a new watcher starts on a keyframe; a loss asks for one
    return "pli" if kind == b"CUP1" else "sub"

  def live(self):
    now = self._clock()
    with self._lock:
      for a in [a for a, t in self._subs.items() if now - t > SUB_TTL_S]:
        del self._subs[a]
      return list(self._subs)


def serve(live, token, stopped, port=PORT, sock=None, paused=lambda: False):
  """Runs until stopped(): receives subscriptions and keyframe requests, and sends every new frame to every watcher.
  While paused() (the camera off flags) nothing is sent and the encoder is left to idle out."""
  s = sock or socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  if sock is None:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 20)
    s.bind(("0.0.0.0", port))
  s.settimeout(0.2)
  subs = Subs(token)

  def receive():
    while not stopped():
      try:
        data, addr = s.recvfrom(512)
      except socket.timeout:
        continue
      except OSError:
        time.sleep(0.2)
        continue
      subs.on_datagram(data, addr)

  threading.Thread(target=receive, name="canopy-udpvideo-rx", daemon=True).start()
  last = live.hub.newest_seq()
  while not stopped():
    watchers = subs.live()
    if not watchers or paused():
      time.sleep(0.1)
      last = live.hub.newest_seq()
      continue
    live.start()
    live.hub.touch()
    if subs.pli:
      subs.pli = False
      live.request_keyframe()
    f = live.hub.after(last, 0.25)
    if f is None:
      continue
    if live.hub.newest_seq() - f.seq > 2:
      last = live.hub.newest_seq() - 1   # never send old frames: jump to the newest (the receiver asks for a keyframe if it needs one)
      continue
    last = f.seq
    for d in pieces(f.seq, f.key, f.pts_us, f.data):
      for a in watchers:
        try:
          s.sendto(d, a)
        except OSError:
          pass   # a full buffer or a vanished peer: that piece is lost, the receiver recovers on the next keyframe
