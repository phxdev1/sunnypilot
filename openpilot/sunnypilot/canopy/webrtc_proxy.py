"""Dec 19: Nav's phone app watches the road camera over WebRTC, straight over the phone's hotspot (hudd POST /webrtc).

openpilot's webrtcd (system/webrtc) already serves comma connect's live view, but it listens on loopback only, binds
its ICE candidates to the default route (LTE on the road, not the hotspot) and ends every session after 5 minutes. hudd
proxies the phone's offer to it with two extra fields webrtcd now takes: bind_address (the address the phone reached
hudd on, so the candidates are on the hotspot) and timeout_s (a drive, capped at 4 h).

webrtcd sends H.264 only, and the head unit may have asked for HEVC (livevideo.want_hevc). The codec is read when
stream_encoderd starts, so when the encoder is already running HEVC the stream is bounced (IsLiveStreaming off until
its frames stop, then on) and it reopens as H.264. While a WebRTC viewer keeps calling POST /webrtc/keep, want_hevc()
leaves the codec alone.

Display only: nothing here reads or writes anything that steers or brakes.
"""
import json
import socket
import threading
import time
import urllib.error
import urllib.request

from openpilot.sunnypilot.canopy import locallink

WEBRTCD = ("127.0.0.1", 5001)
CAMERAS = ("road", "wideRoad")
MAX_TIMEOUT_S = 4 * 3600     # webrtcd caps it too
MAX_BODY = 64 * 1024         # an SDP offer is a few KB
READY_S = 10.0               # webrtcd starts with IsLiveStreaming; the phone retries a 503
BOUNCE_S = 4.0               # the longest the stream stays off while the encoder reopens as H.264
QUIET_S = 1.0                # no frame for this long: the old encoder is gone
PROBE_S = 3.0                # wait this long for a frame that shows which codec the running encoder uses
ANSWER_S = 40.0              # webrtcd waits up to 30 s for its answer

_lock = threading.Lock()     # one offer at a time sets up the encoder


def _err(code, error):
  return code, {"ok": False, "error": error}


def parse(d):
  """(sdp, camera, timeout_s) from the phone's JSON body; ValueError when it is not usable."""
  if not isinstance(d, dict):
    raise ValueError("body must be an object")
  sdp = d.get("sdp")
  if not isinstance(sdp, str) or not sdp.strip():
    raise ValueError("sdp missing")
  camera = d.get("camera") or "road"
  if camera not in CAMERAS:
    raise ValueError("camera must be road or wideRoad")
  return sdp, camera, cap_timeout(d.get("timeout_s"))


def cap_timeout(t):
  """The session length asked for, capped at 4 h; None (webrtcd's 5 minute default) when not given."""
  if t is None:
    return None
  if isinstance(t, bool) or not isinstance(t, (int, float)) or t <= 0:
    raise ValueError("timeout_s must be a positive number")
  return min(int(t), MAX_TIMEOUT_S)


def bind_address(sockname):
  """The local address the phone reached hudd on (getsockname()[0]), as webrtcd's ICE bind address."""
  addr = sockname[0] if isinstance(sockname, (tuple, list)) else sockname
  addr = str(addr or "")
  if addr.startswith("::ffff:"):
    addr = addr[len("::ffff:"):]
  return addr if addr and addr not in ("0.0.0.0", "::") else None


def stream_body(sdp, camera, bind, timeout_s):
  """webrtcd's POST /stream body: one camera, video on, no cereal bridge."""
  return {"sdp": sdp, "cameras": [camera], "enabled": True, "bridge_services_in": [], "bridge_services_out": [],
          "bind_address": bind, "timeout_s": timeout_s}


def needs_bounce(streaming, newest_hevc):
  """The encoder must reopen only when it is running and running HEVC; a stopped one starts as H.264 anyway."""
  return bool(streaming) and bool(newest_hevc)


def _str(v):
  return v.decode() if isinstance(v, bytes) else v


def running_hevc(live, streaming, prev_codec, probe_s=PROBE_S):
  """Whether the running live encoder sends HEVC: the next frame through the live hub says. No frame in probe_s: the
  codec param as it was before this offer."""
  if not streaming:
    return False
  seq = live.hub.newest_seq()
  live.start()
  f = live.hub.after(seq, probe_s)
  if f is None:
    return prev_codec == "hevc"
  return bool(getattr(f, "hevc", False))


def bounce(params, live, clock=time.monotonic, bounce_s=BOUNCE_S, quiet_s=QUIET_S):
  """IsLiveStreaming off until the encoder's frames stop (at most about bounce_s), then on. True when they stopped."""
  params.put_bool("IsLiveStreaming", False)
  end = clock() + bounce_s
  last = live.hub.newest_seq()
  stopped = False
  while clock() < end:
    live.hub.touch()
    f = live.hub.after(last, quiet_s)
    if f is None:   # quiet for quiet_s: stream_encoderd is gone
      stopped = True
      break
    last = f.seq
  params.put_bool("IsLiveStreaming", True)
  return stopped


def ensure_h264(params, live, clock=time.monotonic, probe_s=PROBE_S, bounce_s=BOUNCE_S, quiet_s=QUIET_S):
  """LivestreamCodec h264, and the running encoder bounced if it is HEVC. False when it would not stop."""
  prev = _str(params.get("LivestreamCodec"))
  if prev != "h264":
    params.put("LivestreamCodec", "h264")
  streaming = params.get_bool("IsLiveStreaming")
  if needs_bounce(streaming, running_hevc(live, streaming, prev, probe_s)):
    return bounce(params, live, clock, bounce_s, quiet_s)
  return True


def _connect(addr, timeout=0.5):
  try:
    with socket.create_connection(addr, timeout=timeout):
      return True
  except OSError:
    return False


def wait_ready(connect=_connect, clock=time.monotonic, sleep=time.sleep, ready_s=READY_S):
  """True once webrtcd accepts a connection, within ready_s."""
  end = clock() + ready_s
  while True:
    if connect(WEBRTCD):
      return True
    if clock() >= end:
      return False
    sleep(0.25)


def _post(body, timeout=ANSWER_S):
  req = urllib.request.Request("http://%s:%d/stream" % WEBRTCD, data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"}, method="POST")
  try:
    with urllib.request.urlopen(req, timeout=timeout) as r:
      return r.status, r.read()
  except urllib.error.HTTPError as e:
    return e.code, e.read()


def handle_offer(client_addr, local_addr, raw, params, live, off, connect=_connect, post=_post,
                 clock=time.monotonic, sleep=time.sleep):
  """POST /webrtc. (status, json). The phone must come over the hotspot: loopback (which is also how Tailscale
  arrives) is refused, since webrtcd's candidates would be on an address the caller cannot reach."""
  if locallink.is_local(client_addr):
    return _err(403, "local only")
  if off:
    return _err(503, "off")
  try:
    sdp, camera, timeout_s = parse(json.loads(raw or b"{}"))
  except (ValueError, TypeError) as e:
    return _err(400, str(e)[:120])
  bind = bind_address(local_addr)
  if bind is None:
    return _err(500, "no local address")
  live.webrtc_viewer()   # first, so a head unit's want_hevc() cannot flip the codec back while this sets it up
  with _lock:
    if not ensure_h264(params, live, clock):
      return _err(503, "starting")
    live.start()
  if not wait_ready(connect, clock, sleep):
    return _err(503, "starting")
  try:
    status, data = post(stream_body(sdp, camera, bind, timeout_s))
  except OSError as e:
    return _err(502, "webrtcd: " + type(e).__name__)
  try:
    return status, json.loads(data)
  except ValueError:
    return _err(502, "webrtcd: bad reply")


def handle_keep(client_addr, live, off):
  """POST /webrtc/keep, every 5 s from the phone: keeps the encoder on and marks a WebRTC viewer as active."""
  if locallink.is_local(client_addr):
    return _err(403, "local only")
  if off:
    return _err(503, "off")
  live.webrtc_viewer()
  live.hub.touch()
  if not live.running():
    live.start()
  return 200, {"ok": True}
