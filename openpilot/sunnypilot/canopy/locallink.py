"""The head unit reaches hudd straight over the phone's hotspot, not only through Tailscale (Dec 2).

Tailscale on the comma is userspace (gVisor netstack), so every packet of the live video is wrapped and copied on the
car's CPU. When the phone and the comma share a network (the hotspot), the app can talk to hudd directly:

  - hudd listens on every interface, but a client that is not loopback (Tailscale arrives as loopback) must send the
    header X-Canopy-Token with the token in TOKEN_FILE. The app learns the token over Tailscale (GET /local, loopback only).
  - A beacon goes out as a UDP broadcast on BEACON_PORT every BEACON_S seconds: {"canopy": 1, "port": 8870, "id": ...}.
    id is a hash of the token, so the app only trusts the comma it paired with. The sender's address is the comma's.
"""
import hashlib
import json
import os
import secrets
import socket
import threading
import time

TOKEN_FILE = "/data/canopy/local_token"
BEACON_PORT = 8871
BEACON_S = 2.0
HEADER = "X-Canopy-Token"


def token(path=TOKEN_FILE):
  """The local token, made once and kept."""
  try:
    with open(path) as f:
      t = f.read().strip()
      if len(t) >= 32:
        return t
  except OSError:
    pass
  t = secrets.token_hex(24)
  try:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
      f.write(t)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
  except OSError:
    pass
  return t


def token_id(t):
  return hashlib.sha256(("canopy-local:" + t).encode()).hexdigest()[:12]


def is_local(addr):
  return addr in ("127.0.0.1", "::1", "localhost") or str(addr).startswith("127.")


def allowed(client_addr, headers, t):
  """Loopback (hudd itself, Tailscale's userspace forwarder) always; anyone else only with the token."""
  if is_local(client_addr):
    return True
  got = (headers.get(HEADER) or "").strip()
  return bool(got) and secrets.compare_digest(got, t)


def beacon_payload(port, t):
  return json.dumps({"canopy": 1, "port": int(port), "id": token_id(t)}, separators=(",", ":")).encode()


def beacon_loop(port, t, stop=lambda: False, sleep=time.sleep, make_sock=None):
  """Broadcast the beacon until stop(). Errors (no network yet) are waited out."""
  payload = beacon_payload(port, t)
  sock = None
  while not stop():
    try:
      if sock is None:
        sock = make_sock() if make_sock else socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
      sock.sendto(payload, ("255.255.255.255", BEACON_PORT))
    except OSError:
      try:
        if sock is not None:
          sock.close()
      except OSError:
        pass
      sock = None
    sleep(BEACON_S)


def start_beacon(port, t):
  th = threading.Thread(target=beacon_loop, args=(port, t), name="canopy-beacon", daemon=True)
  th.start()
  return th
