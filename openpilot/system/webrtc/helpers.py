import time
import requests
from dataclasses import asdict, dataclass, field


WEBRTCD_PORT = 5001
SESSION_TIMEOUT_SECONDS = 300
MAX_SESSION_TIMEOUT_SECONDS = 4 * 3600   # Dec 19 canopy: the longest a caller may ask for (a drive's road view)

@dataclass
class StreamRequestBody:
  sdp: str
  cameras: list[str]
  enabled: bool
  bridge_services_in: list[str] = field(default_factory=list)
  bridge_services_out: list[str] = field(default_factory=list)
  # Dec 19 canopy: a phone on the comma's hotspot (canopy/webrtc_proxy.py) passes the hotspot address to bind ICE to
  # (the default route may be LTE) and a session length for a whole drive. None keeps comma connect's behaviour.
  bind_address: str | None = None
  timeout_s: int | None = None


def session_timeout_s(requested) -> int:
  """The session length: the caller's timeout_s capped at 4 h, else the 5 minute default."""
  try:
    t = int(requested) if requested is not None else 0
  except (TypeError, ValueError):
    t = 0
  return min(t, MAX_SESSION_TIMEOUT_SECONDS) if t > 0 else SESSION_TIMEOUT_SECONDS


def post_stream_request(body: StreamRequestBody) -> dict:
  t_start = time.monotonic()
  try:
    resp = requests.post(f"http://localhost:{WEBRTCD_PORT}/stream", json=asdict(body), timeout=10)
    t_end = time.monotonic()
    ret = resp.json()
    ret["time"] = (t_end - t_start) * 1000
    return ret
  except requests.ConnectTimeout as e:
    raise Exception("device took too long to respond.") from e
  except requests.ConnectionError as e:
    raise Exception("turn car ignition off to use livestreaming.") from e


def wait_for_webrtcd(max_retries: float = 10) -> None:
  attempts = 0
  while attempts < max_retries:
    try:
      if requests.get(f"http://localhost:{WEBRTCD_PORT}/schema", timeout=1).ok:
        return
    except requests.ConnectionError:
      attempts += 1
      time.sleep(0.5)
  raise TimeoutError("livestreaming service did not initialize in time.")
