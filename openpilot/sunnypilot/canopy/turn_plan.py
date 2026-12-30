"""Canopy turn plan: the turn from a stop, planned while the car waits. TOUCHES STEERING when a plan is live.

Mark's idea (Dec 27): at a stop with a turn coming, plan the turn from how he has driven this corner before, and
follow that line by distance, not time, until the camera can see the exit. The simulator on Forge
(/opt/scratch/leaf-sim/loop) made 17 of 17 such turns with it against 9 for the camera alone.
A plan is LIVE (modeld sends its curvature in place of the camera's) only when all of this holds; every other plan
is shadow, computed and logged the same way but never sent:
  - his turn signal is on that way as it starts (a turn asked for only by the route or his habits stays shadow);
  - it started below LIVE_START_MS (now the same as START_MAX_MS, so a start from a stop and a rolling one both count);
  - it rests on at least LIVE_MIN_PASSES of his passes from LIVE_MIN_DRIVES drives, and the GPS fit held to LIVE_FIT_M;
  - the middle of the turn is within LIVE_AHEAD_M (creeping in a queue farther back, the camera keeps the lane);
  - /data/canopy/turn_plan_steer_off does not exist.
A live plan ends at once, and the camera has the car again, when his hand pushes against it (HAND_NM for HAND_S) or when
the car is more than LIVE_OFF_DEG off the plan's heading; above LIVE_MAX_MS it fades out over FAST_FADE_S. It is blind to traffic, people and
anything in the road: his foot decides when and how fast, and his hand always wins. On a rolling start it takes the
wheel while the car is moving at up to START_MAX_MS; the simulator had 6 such turns (6 made, 3 by the camera alone).

Forge builds the passes from every recorded drive (/opt/scratch/leaf-sim/loop/tp_lib.py) and pushes
/data/canopy/turn_plans.json (canopy_sync):
  {"v":1, "asof":s, "la0":deg, "lo0":deg, "ds":0.5,
   "passes":[{"r":route tag, "mid":index, "tot":mrad, "xy":[[dm east, dm north],...], "h":[mrad,...]}]}
(written with one pass per line, still one JSON document, so the car can read it a line at a time)
One pass is one of his turns: the car's track on a 0.5 m grid (metres east and north of la0, lo0, in tenths) and its
heading there (radians, left positive, 0 = east, in thousandths), from 45 m before the middle of the turn to 40 m
after. mid is the grid point half way through the turn and tot the whole heading change (left positive).

The plan. When a turn is asked for (the lane turn direction modeld already has, from the blinker, the route or his
habits) below START_MAX_MS, the car's place and heading are taken as it moves off from a stop, or at once if it is
rolling; a car that then stops before it has turned starts over when it moves again. Every pass on that
side that runs within NEAR_M of that place, pointing within HEAD_DEG of the car, with its middle still ahead, is a
candidate (the place comes from laying the last FIT_M of the car's own track, from speed and heading, on its GPS
fixes, the way the passes themselves were made, because one fix alone is off by metres along the road and every metre
is 6 degrees of turn); candidates are grouped by how far ahead their middle is and how far they turn, the biggest group wins, and
the plan is the median of their headings by distance from here. From then on only the distance driven and the heading
turned since the start are used:
  curvature = -(plan's bend LOOK ahead + GAIN * (plan heading here - heading turned))
(the command is left negative). The plan keeps the car through the exit (EXIT_HOLD, Dec 29): EXIT_M past the point where
the line's own bend drops under EXIT_K, and with the camera asking within EXIT_AGREE of the line, it fades out over FADE_S and the camera has the car again. Before that the camera
took over past HANDOVER_DEG of turn once its curvature agreed in sign and was at least half as big, and at the El Marino
right the wheel then came back late (EXIT_HOLD False puts that rule back). It also fades out at the end of the line. No pass, no plan: the camera drives as it does today.

The same file runs in the simulator (simfast.py mode 5), so what is logged on the car can be laid next to it.

On the car modeld calls TurnPlanner.frame() once per model frame, right after the camera's own action is worked out,
and sends what it returns in place of the camera's curvature; None (no live plan, lateral off, any doubt or error)
leaves the camera's untouched. It never raises. The passes load in their own thread; while a plan runs, one line per frame is kept in memory and handed
to a writer thread when the plan ends, so modeld's loop never waits on a file. LOG_PATH, JSON lines:
  {"k":"ev","wall":s,"t":s,"e":"start","side":1,"v":..,"n":passes,"drives":..,"ahead":m,"off":m,"tot":deg,"others":..,"fit":m}
  {"k":"ev",..,"e":"no_line"|"no_place"|"stopped"|"end","why":"camera"|"end"|"dropped",..}
  ("ms" on an event line is the longest one frame of this has taken modeld so far this drive)
  {"k":"f","t0":s,"f":[[dt s, d m, turned deg, plan curvature, weight, camera curvature, speed, hand Nm, lateral on, sent],...]}
"""
import json
import math
import os
import queue
import threading
import time

import numpy as np

LIB_PATH = "/data/canopy/turn_plans.json"
LOG_PATH = "/data/canopy/turn_plan_shadow.jsonl"
OFF_PATH = "/data/canopy/turn_plan_off"      # touch it and none of this runs
STEER_OFF_PATH = "/data/canopy/turn_plan_steer_off"   # touch it and plans are only logged, never sent (read at drive start)
MAX_BYTES = 8_000_000                        # the log stops growing here

START_MAX_MS = 4.0      # a turn asked for above this speed is left to the camera (it makes 71 of 76 of those)
MOVE_MS = 0.3           # "moving off"
NEAR_M = 6.0            # a pass must run this close to where the car is
HEAD_DEG = 25.0         # and point this close to where the car points
MIN_AHEAD_PTS = 30      # with at least 15 m of it still ahead
GROUP_M = 8.0           # passes whose middle is this close together ahead are one turn
GROUP_DEG = 25.0        # and that turn about as far
REACH_M = 70.0          # passes whose middle is farther than this from the car are not looked at
MAX_PTS = 150           # 75 m of plan
GAIN = 0.12             # 1/m of curvature per radian of heading error
LOOK_M = 0.5            # the bend is read this far ahead, plus speed * the steering delay
CURV_MAX = 0.22         # 1/m, a 4.5 m radius
HANDOVER_DEG = 35.0
FADE_S = 1.0
QUIT_S = 3.0            # a turn no longer asked for, with under QUIT_DEG turned, ends the plan after this long
QUIT_DEG = 20.0
FIT_M = 80.0            # the car's track over this distance is laid on its GPS fixes to place it
FIT_MIN = 8             # fixes needed, spread over at least FIT_SPAN_M
FIT_SPAN_M = 12.0
FIT_EVERY_M = 0.5       # one fix kept per this distance

LIVE_START_MS = START_MAX_MS   # rolling starts steer too (Mark's choice, Dec 29, over Claude's from-a-stop-only 1.5); lower it to hold them back
LIVE_MIN_PASSES = 3     # on unseen drives, lines from one or two passes were the weak ones (1.5 m against 1.0 m)
LIVE_MIN_DRIVES = 2
LIVE_FIT_M = 1.5
LIVE_AHEAD_M = 25.0     # and only with the middle of the turn this close: a queue farther back is not "at the corner"
LIVE_OFF_DEG = 30.0
LIVE_MAX_MS = 8.0
HAND_NM = 1.5           # hand torque against the plan (his own steering is 1.9 Nm at the median)
HAND_S = 0.2
EXIT_HOLD = True      # keep the line through the exit: the camera gets the car back once the line has straightened, not at HANDOVER_DEG
                      # (Dec 29: at El Marino the camera took over mid-turn and the wheel came back 0.75 s late; False = the old rule)
EXIT_K = 0.015        # the line counts as straight under this bend (1/m)
EXIT_AGREE = 0.03     # and the camera gets the car only while it asks for about what the line does (1/m); else the line runs on to its end
EXIT_M = 2.0          # and this far past that point the fade to the camera begins
FAST_FADE_S = 0.5     # over LIVE_MAX_MS the plan fades out this quickly instead of cutting, so the command never steps


def wrap(a):
  return (a + math.pi) % (2 * math.pi) - math.pi


class Library:
  """His past turns, ready to search."""

  def __init__(self, passes, la0=33.38, lo0=-111.88, ds=0.5):
    self.la0, self.lo0, self.ds = la0, lo0, ds
    self.mx = math.cos(math.radians(la0)) * 111320.
    self.my = 110922.
    self.passes = passes
    self.mids = np.array([p["xy"][p["mid"]] for p in passes], dtype=float).reshape(-1, 2)

  @classmethod
  def load(cls, path=LIB_PATH):
    try:
      with open(path, encoding="utf-8") as f:
        text = f.read()
      lines = text.split("\n")
      if len(lines) > 2 and lines[0].endswith('"passes":['):
        # one pass per line: parsed a line at a time so this thread never holds modeld up for the whole 4 MB
        d = json.loads(lines[0] + "]}")
        d["passes"] = [json.loads(ln.rstrip(",")) for ln in lines[1:] if ln.startswith("{")]
      else:
        d = json.loads(text)
      if d.get("v") != 1:
        return None
      passes = [dict(r=p["r"], mid=int(p["mid"]), tot=p["tot"] / 1000.,
                     xy=np.array(p["xy"], dtype=float) / 10., h=np.array(p["h"], dtype=float) / 1000.)
                for p in d["passes"]]
      return cls(passes, d["la0"], d["lo0"], d["ds"])
    except Exception:
      return None

  def xy(self, lat, lon):
    return np.array([(lon - self.lo0) * self.mx, (lat - self.la0) * self.my])

  def pick(self, p0, h0, side, skip=None):
    """The plan from here: heading (rad, relative to h0) by distance on the ds grid, or None."""
    if not len(self.passes):
      return None
    cand = []
    for i in np.flatnonzero(np.hypot(*(self.mids - p0).T) < REACH_M):
      q = self.passes[i]
      if q["r"] == skip or q["tot"] * side <= 0:
        continue
      d = np.hypot(*(q["xy"] - p0).T)
      k = int(d.argmin())
      if d[k] > NEAR_M or len(q["h"]) - k < MIN_AHEAD_PTS or k > q["mid"]:
        continue
      if abs(wrap(q["h"][k] - h0)) > math.radians(HEAD_DEG):
        continue
      cand.append((q, k, (q["mid"] - k) * self.ds, float(d[k])))
    if not cand:
      return None
    ahead = np.array([c[2] for c in cand])
    tot = np.array([c[0]["tot"] for c in cand])
    same = (np.abs(ahead[:, None] - ahead[None]) < GROUP_M) & (np.abs(tot[:, None] - tot[None]) < math.radians(GROUP_DEG))
    size = same.sum(1)
    lead = min(np.flatnonzero(size == size.max()), key=lambda i: ahead[i])     # the biggest group, the nearer one on a tie
    best = [cand[i] for i in np.flatnonzero(same[lead])]
    n = min(max(len(q["h"]) - k for q, k, _, _ in best), MAX_PTS)
    hh = np.full((len(best), n), np.nan)
    for a, (q, k, _, _) in enumerate(best):
      u = (q["h"][k:] - q["h"][k] + h0 + wrap(q["h"][k] - h0))[:n]
      hh[a, :len(u)] = u
    h = np.nanmedian(hh, 0) - h0
    return dict(h=h, n=len(best), drives=len({q["r"] for q, _, _, _ in best}), ahead=float(np.median([c[2] for c in best])),
                off=float(np.median([c[3] for c in best])), tot=float(np.median([c[0]["tot"] for c in best])),
                others=len(cand) - len(best))


class TurnPlan:
  """One per drive. step() once per model frame; .ev is a dict to log when something happened on this frame."""

  def __init__(self, lib=None, skip=None, handover=True, steer=False):
    self.lib = lib
    self.skip = skip
    self.handover = handover
    self.steer = steer      # may a plan go live at all
    self.live = False       # is this plan the one steering
    self.cmd = None         # what to send this frame (1/m, left negative): set only while live
    self.hand_t = None
    self.state = "idle"     # idle, armed, run, done (waiting for the turn request to clear)
    self.t = None
    self.d = 0.             # odometer, m
    self.h = None           # heading, rad, unwrapped
    self.x = self.y = 0.    # the car's own track from speed and heading, m
    self.fixes = []         # (odometer, track x, track y, GPS east, GPS north)
    self.ev = None
    self.plan = None
    self.out = None         # what it would ask for this frame (1/m, left negative), None when not running

  def place(self):
    """Where the car is and points (east, north, heading), with how well the fit held (m rms), or None."""
    f = np.array([q for q in self.fixes if q[0] > self.d - FIT_M])
    if len(f) < FIT_MIN:
      return None
    P, G = f[:, 1:3], f[:, 3:5]
    for _ in range(3):
      pc, gc = P.mean(0), G.mean(0)
      A, B = P - pc, G - gc
      rot = math.atan2(float((A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]).sum()), float((A * B).sum()))
      R = np.array([[math.cos(rot), -math.sin(rot)], [math.sin(rot), math.cos(rot)]])
      e = np.hypot(*((A @ R.T) - B).T)
      keep = e < max(3 * np.median(e), 1.5)
      if keep.all() or keep.sum() < FIT_MIN:
        break
      P, G = P[keep], G[keep]
    if np.hypot(*np.ptp(P, axis=0)) < FIT_SPAN_M:
      return None
    p = (np.array([self.x, self.y]) - pc) @ R.T + gc
    return p, self.h + rot, float(np.sqrt((e ** 2).mean()))

  def _start(self, t, side, v, signal=None):
    self.d0, self.h0, self.side, self.t0 = self.d, self.h, side, t
    self.w, self.go, self.go_why, self.quit_t = 1., False, "camera", None
    at = self.place() if self.lib is not None else None
    self.plan = self.lib.pick(at[0], at[1], side, self.skip) if at is not None else None
    if self.plan is None:
      self.state = "wait"
      self.ev = dict(e="no_line" if at is not None else "no_place", side=side, v=round(v, 2))
      return
    self.rms = at[2]
    why = None
    if signal is not None and signal != side:
      why = "no_signal"
    elif v >= LIVE_START_MS:
      why = "rolling"
    elif self.plan["n"] < LIVE_MIN_PASSES or self.plan["drives"] < LIVE_MIN_DRIVES:
      why = "few"
    elif self.rms > LIVE_FIT_M:
      why = "fit"
    elif self.plan["ahead"] > LIVE_AHEAD_M:
      why = "far"
    self.live, self.shadow_why, self.hand_t = bool(self.steer and why is None), why, None
    h = self.plan["h"]
    self.q = np.arange(len(h)) * self.lib.ds
    self.sm = np.convolve(np.pad(h, 3, "edge"), np.ones(7) / 7, "valid")
    self.k = np.gradient(self.sm, self.lib.ds)
    pk = int(np.abs(self.k).argmax())
    flat = np.flatnonzero(np.abs(self.k[pk:]) < EXIT_K)
    self.exit_d = float(self.q[pk + flat[0]] + EXIT_M) if len(flat) else float(self.q[-1])   # where the turn's own bend is over
    self.state = "run"
    self.ev = dict(e="start", side=side, v=round(v, 2), n=self.plan["n"], drives=self.plan["drives"],
                   ahead=round(self.plan["ahead"], 1), off=round(self.plan["off"], 1),
                   tot=round(math.degrees(self.plan["tot"])), others=self.plan["others"], fit=round(self.rms, 2),
                   live=self.live, shadow=self.shadow_why)

  def step(self, t, v, lat, lon, bearing_deg, fix, side, model_curv, lat_delay, torque=0., signal=None):
    """side: +1 a left is asked for, -1 a right, 0 none. model_curv: the camera's own command (left negative).
    torque: his hand on the wheel, Nm, left positive. signal: his turn signal, +1 left, -1 right, 0 off (None: not
    looked at). Returns the curvature the plan would ask for, or None when it
    has nothing to say; self.cmd is that same number only while the plan is live, else None."""
    self.ev = None
    self.cmd = None
    dt = 0. if self.t is None else min(max(t - self.t, 0.), .1)
    self.t = t
    if fix:
      h = math.pi / 2 - math.radians(bearing_deg)
      self.h = h if self.h is None else self.h + wrap(h - self.h)
    if self.h is not None:
      step = max(v, 0.) * dt
      self.d += step
      self.x += step * math.cos(self.h)
      self.y += step * math.sin(self.h)
      if fix and self.lib is not None and (not self.fixes or self.d - self.fixes[-1][0] >= FIT_EVERY_M):
        self.fixes.append((self.d, self.x, self.y, *self.lib.xy(lat, lon)))
        if len(self.fixes) > 400:
          del self.fixes[:100]
    self.out = None
    if side == 0 and self.state != "run":
      self.state = "idle"
      return None
    if self.state == "done":
      return None
    if self.state == "run" and v < MOVE_MS and abs(self.h - self.h0) < math.radians(QUIT_DEG) and self.w >= 1.:
      self.state, self.live = "armed", False      # stopped before the turn: plan again from here when it moves
      self.ev = dict(e="stopped", d=round(self.d - self.d0, 1))
      return None
    if self.state in ("idle", "armed", "wait"):
      if self.h is None or v >= START_MAX_MS:
        return None
      if v < MOVE_MS:
        self.state = "armed"
        return None
      if self.state == "wait":
        return None
      self._start(t, side, v, signal)
      if self.state != "run":
        return None
    d = self.d - self.d0
    a = self.h - self.h0
    la = v * lat_delay + LOOK_M
    c = -(float(np.interp(d + la, self.q, self.k, right=0.)) + GAIN * (float(np.interp(d, self.q, self.sm)) - a))
    c = min(max(c, -CURV_MAX), CURV_MAX)
    why = None
    if d > self.q[-1] - 2:
      self.w = max(0., self.w - dt / FADE_S)
      why = "end"
    elif self.go or (self.handover and (d > self.exit_d and abs(model_curv - c) < EXIT_AGREE if EXIT_HOLD else
                                        (abs(a) > math.radians(HANDOVER_DEG) and model_curv * c > 0 and abs(model_curv) > .5 * abs(c)))):
      self.go = True
      self.w = max(0., self.w - dt / (FAST_FADE_S if self.go_why == "fast" else FADE_S))
      why = self.go_why
    if side != self.side and abs(a) < math.radians(QUIT_DEG):
      self.quit_t = t if self.quit_t is None else self.quit_t
      if t - self.quit_t > QUIT_S:
        self.w, why = 0., "dropped"
    else:
      self.quit_t = None
    if self.live:
      if torque * c > 0 and abs(torque) >= HAND_NM:     # left is a positive torque and a negative curvature
        self.hand_t = t if self.hand_t is None else self.hand_t
        if t - self.hand_t >= HAND_S:
          self.w, why = 0., "hand"
      else:
        self.hand_t = None
      if abs(float(np.interp(d, self.q, self.sm)) - a) > math.radians(LIVE_OFF_DEG):
        self.w, why = 0., "off_line"
      if v > LIVE_MAX_MS and not (self.go and self.go_why == "fast"):
        self.go, self.go_why = True, "fast"      # fades from the next frame; his hand or a wrong line still cut at once
    self.out = self.w * c + (1 - self.w) * model_curv
    self.last = (round(d, 2), round(math.degrees(a), 1), round(c, 4), round(self.w, 2))
    if self.w <= 0.:
      self.state = "done"
      self.ev = dict(e="end", why=why, d=round(d, 1), a=round(math.degrees(a), 1), s=round(t - self.t0, 1), live=self.live)
      self.out, self.live = None, False
      return None
    if self.live:
      self.cmd = self.out
    return self.out


class TurnPlanner:
  """modeld's side of it: frame() returns the curvature to send while a plan is live, else None. Logs every plan."""

  def __init__(self, lib_path=LIB_PATH, log_path=LOG_PATH, off_path=OFF_PATH, steer_off_path=STEER_OFF_PATH,
               clock=time.monotonic, wall=time.time, threads=True):
    self.log_path, self.clock, self.wall = log_path, clock, wall
    self.off = os.path.exists(off_path)
    self.plan = TurnPlan(None, steer=not self.off and not os.path.exists(steer_off_path))
    self.errors = 0
    self.frames, self.f_t0 = [], None
    self.slowest = 0.
    self.q = queue.Queue(maxsize=64) if threads else None
    if self.off:
      return
    if threads:
      threading.Thread(target=self._load, args=(lib_path,), daemon=True).start()
      threading.Thread(target=self._writer, daemon=True).start()
    else:
      self._load(lib_path)

  def _load(self, path):
    self.plan.lib = Library.load(path)
    self._put(dict(k="ev", wall=round(self.wall(), 1), e="loaded" if self.plan.lib is not None else "no_file",
                   n=len(self.plan.lib.passes) if self.plan.lib is not None else 0))

  def _write(self, rec):
    try:
      if os.path.exists(self.log_path) and os.path.getsize(self.log_path) > MAX_BYTES:
        return
      parent = os.path.dirname(self.log_path)
      if parent:
        os.makedirs(parent, exist_ok=True)
      with open(self.log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    except Exception:
      pass

  def _writer(self):
    while True:
      self._write(self.q.get())

  def _put(self, rec):
    if self.q is None:
      self._write(rec)
      return
    try:
      self.q.put_nowait(rec)
    except queue.Full:
      pass

  def frame(self, v, gps, side, model_curv, lat_delay, torque=0., lat_active=False, signal=0):
    """gps: the gpsLocationSP message (or None when it is stale). side: +1 a left is asked for, -1 a right, 0 none.
    Returns the curvature modeld should send this frame, or None to leave the camera's alone. Never raises."""
    if self.off or self.errors > 3:
      return None
    try:
      t = self.clock()
      fix = bool(gps is not None and getattr(gps, "hasFix", False) and getattr(gps, "fused", False))
      lat, lon, brg = (float(gps.latitude), float(gps.longitude), float(gps.bearingDeg)) if fix else (0., 0., 0.)
      out = self.plan.step(t, float(v), lat, lon, brg, fix, int(side), float(model_curv), float(lat_delay), float(torque), int(signal))
      cmd = self.plan.cmd
      ev = self.plan.ev
      if ev is not None:
        if ev["e"] == "start":
          self.frames, self.f_t0 = [], t
        self.slowest = max(self.slowest, self.clock() - t)
        self._put(dict(k="ev", wall=round(self.wall(), 1), t=round(t, 2), ms=round(self.slowest * 1000, 1), **ev))
      if out is not None and self.f_t0 is not None and len(self.frames) < 1200:
        d, a, c, w = self.plan.last
        self.frames.append([round(t - self.f_t0, 2), d, a, c, w, round(float(model_curv), 4), round(float(v), 2), round(float(torque), 2),
                            int(bool(lat_active)), int(cmd is not None and bool(lat_active))])
      if ev is not None and ev["e"] in ("end", "stopped") and self.frames:
        self._put(dict(k="f", t0=round(self.f_t0, 2), f=self.frames))
        self.frames = []
      self.slowest = max(self.slowest, self.clock() - t)
      if cmd is None or not lat_active or not math.isfinite(cmd) or abs(cmd) > CURV_MAX:
        return None
      return float(cmd)
    except Exception:
      self.errors += 1
      return None


TurnPlanShadow = TurnPlanner   # its name while it only logged (Dec 28)
