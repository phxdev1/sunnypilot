"""Dec 4: the live road video over UDP, for low latency (Mark: "a proper, low latency streaming mechanic").

GET /video sends the same H.264 over TCP, where one late or lost packet holds every frame behind it (head-of-line
blocking) and the reader can only skip once it is already late. Here each frame goes out the moment the encoder makes
it, cut into datagrams; nothing is ever resent or queued. A frame that loses a piece is simply not shown, and the head
unit asks for a keyframe (a PLI) so the picture is whole again within one frame time.

Wire format, version 1, all big endian. Head unit to comma, on UDP PORT:
  b"CUS1" + token (utf-8)       subscribe and keep alive; sent every 0.5 s. Expires after SUB_TTL_S without one.
  b"CUP1" + token               picture loss: send a keyframe now.
  b"CUH1" + token               this head unit decodes HEVC (Dec 4): the live encoder uses HEVC from its next start.
Comma to head unit, to the address the subscription came from:
  b"CU" u8 version(1) u8 flags(bit0 keyframe, bit1 HEVC) u32 frame seq u16 piece index u16 piece count u64 pts_us, payload
A frame is its pieces' payloads in index order: Annex B H.264 or HEVC exactly as GET /video carries it.

Dec 4, loss repair: after every GROUP pieces of a frame (and after its last) one parity datagram, flag bit 2, whose
piece index is the group number and whose payload is u32 frame length then the XOR of the group's pieces, each padded
to PIECE. One lost piece per group is rebuilt from it, so a single dropped packet costs nothing.
Dec 4, adaptive bitrate: the head unit also sends b"CUR1" + token + b" " + "loss_permille lag_ms" once a second; the
comma lowers the encoder's bitrate when loss or lag climbs and raises it again while the link is clean.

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
GROUP = 8                     # data pieces per parity piece (12.5 % overhead at most)
FLAG_PARITY = 4
TOS_VIDEO = 0xA0              # DSCP CS5: Wi-Fi WMM puts it in the video queue (ahead of bulk traffic) on the hotspot
RATE_MIN, RATE_MAX, RATE_START = 600_000, 4_000_000, 2_000_000   # HEVC at 1280 x 720 x 20 fps


def pieces(seq, key, pts_us, data, piece=PIECE, hevc=False):
  """The datagrams for one frame. Flags: bit 0 keyframe, bit 1 HEVC."""
  n = max(1, (len(data) + piece - 1) // piece)
  out = []
  for i in range(n):
    head = b"CU" + bytes([VERSION, (1 if key else 0) | (2 if hevc else 0)]) + int(seq & 0xFFFFFFFF).to_bytes(4, "big") + i.to_bytes(2, "big") + n.to_bytes(2, "big") + int(pts_us).to_bytes(8, "big")
    out.append(head + data[i * piece:(i + 1) * piece])
  return out


def parity(seq, key, pts_us, data, piece=PIECE, hevc=False, group=GROUP):
  """The parity datagrams for one frame, one per group of pieces."""
  n = max(1, (len(data) + piece - 1) // piece)
  out = []
  flags = FLAG_PARITY | (1 if key else 0) | (2 if hevc else 0)
  for g in range((n + group - 1) // group):
    x = bytearray(piece)
    for i in range(g * group, min(n, (g + 1) * group)):
      chunk = data[i * piece:(i + 1) * piece]
      for j, b in enumerate(chunk):
        x[j] ^= b
    head = b"CU" + bytes([VERSION, flags]) + int(seq & 0xFFFFFFFF).to_bytes(4, "big") + g.to_bytes(2, "big") + n.to_bytes(2, "big") + int(pts_us).to_bytes(8, "big")
    out.append(head + len(data).to_bytes(4, "big") + bytes(x))
  return out


def datagrams(seq, key, pts_us, data, hevc=False):
  """Every datagram for a frame: each group of pieces followed by its parity."""
  ps, xs = pieces(seq, key, pts_us, data, hevc=hevc), parity(seq, key, pts_us, data, hevc=hevc)
  out = []
  for g, x in enumerate(xs):
    out += ps[g * GROUP:(g + 1) * GROUP] + [x]
  return out


class Rate:
  """Adaptive bitrate from the head unit's reports. Pure, so the test can drive it."""

  def __init__(self, start=RATE_START):
    self.bps = start
    self._clean = 0

  def report(self, loss_permille, lag_ms):
    """One report a second. Returns the new bitrate when it changed, else None."""
    old = self.bps
    if loss_permille > 20 or lag_ms > 400:
      self.bps = max(RATE_MIN, int(self.bps * 0.7))
      self._clean = 0
    elif loss_permille > 5 or lag_ms > 250:
      self._clean = 0
    else:
      self._clean += 1
      if self._clean >= 3:
        self.bps = min(RATE_MAX, int(self.bps * 1.1))
        self._clean = 0
    return self.bps if self.bps != old else None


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
    self.reports = []
    self.hevc_ok = False

  def on_datagram(self, data, addr):
    """Handles one datagram from a head unit. Returns 'sub', 'pli' or None (refused or not ours)."""
    kind = data[:4]
    if kind not in (b"CUS1", b"CUP1", b"CUR1", b"CUH1"):
      return None
    body = data[4:].decode("utf-8", "replace").strip()
    tok, _, rest = body.partition(" ") if kind == b"CUR1" else (body, "", "")
    if not trusted(addr[0]) and not (tok and self._token and secrets.compare_digest(tok, self._token)):
      return None
    with self._lock:
      new = addr not in self._subs
      self._subs[addr] = self._clock()
    if kind == b"CUH1":
      self.hevc_ok = True   # this head unit decodes HEVC: the live encoder switches at its next start (a drive)
      return "hevc"
    if kind == b"CUR1":
      try:
        lp, lag = (int(v) for v in rest.split()[:2])
        self.reports.append((lp, lag))
      except ValueError:
        pass
      return "report"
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
    try:
      s.setsockopt(socket.IPPROTO_IP, socket.IP_TOS, TOS_VIDEO)
    except OSError:
      pass
    s.bind(("0.0.0.0", port))
  s.settimeout(0.2)
  subs = Subs(token)
  rate = Rate()
  set_rate = getattr(live, "set_bitrate", None)
  if set_rate:
    set_rate(rate.bps)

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
    if subs.hevc_ok:
      subs.hevc_ok = False
      want = getattr(live, "want_hevc", None)
      if want:
        want()
    while subs.reports:
      lp, lag = subs.reports.pop(0)
      new = rate.report(lp, lag)
      if new and set_rate:
        set_rate(new)
    f = live.hub.after(last, 0.25)
    if f is None:
      continue
    if live.hub.newest_seq() - f.seq > 2:
      last = live.hub.newest_seq() - 1   # never send old frames: jump to the newest (the receiver asks for a keyframe if it needs one)
      continue
    last = f.seq
    for d in datagrams(f.seq, f.key, f.pts_us, f.data, hevc=getattr(f, "hevc", False)):
      for a in watchers:
        try:
          s.sendto(d, a)
        except OSError:
          pass   # a full buffer or a vanished peer: that piece is lost, the receiver recovers on the next keyframe
