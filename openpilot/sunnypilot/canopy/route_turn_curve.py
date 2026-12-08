"""Canopy route turn curve: the route's curvature through a maneuver against the model plan's. Shadow only.

Inside a turn or keep window (route_turn), every frame: curvature (1/m, left positive) at STATIONS_M
ahead of the car, from the route polyline and from the plan's path (modelV2.position x/y, car frame).
Each station is the circle through the path HALF_M before it, at it and HALF_M after; a station whose
window runs off the end of either path is None. The plan is taken to come in straight from behind the
car, so its station 0 reads the curve the plan starts with.

Per maneuver the largest gap |route - plan| over the stations is kept with where it was: metres ahead of
the car and the car's metres to the maneuver point. When the window ends that goes to the decision log
and onto the canopy bus as "route_turn_curve", with both profiles at that frame. No coordinates.

Nothing here feeds back: not the desire, not curvature, not any actuator. It is data to decide later
whether map geometry should shape the path.
"""
import bisect
import math

BUS_TOPIC = "route_turn_curve"
STATIONS_M = (0., 10., 20., 30., 40., 50., 60.)
HALF_M = 10.


def menger(a, b, c):
  """Signed curvature (1/m) of the circle through a, b, c; left (counter-clockwise) positive.
  None when two of them coincide."""
  ab, bc, ca = math.dist(a, b), math.dist(b, c), math.dist(c, a)
  if min(ab, bc, ca) < 1e-6:
    return None
  cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
  return 2. * cross / (ab * bc * ca)


def arc_lengths(pts):
  cum = [0.]
  for a, b in zip(pts, pts[1:]):
    cum.append(cum[-1] + math.dist(a, b))
  return cum


def point_at(pts, cum, s):
  """(x, y) s metres along the polyline, held to its ends."""
  s = min(max(s, 0.), cum[-1])
  k = min(max(bisect.bisect_right(cum, s) - 1, 0), len(cum) - 2)
  seg = cum[k + 1] - cum[k]
  t = (s - cum[k]) / seg if seg > 0. else 0.
  (ax, ay), (bx, by) = pts[k], pts[k + 1]
  return ax + t * (bx - ax), ay + t * (by - ay)


def profile(pts, cum, s0, stations=STATIONS_M, half=HALF_M):
  """Curvature at s0 + each station along the polyline; None where its window leaves the path."""
  out = []
  for st in stations:
    s = s0 + st
    if len(pts) < 2 or s - half < 0. or s + half > cum[-1]:
      out.append(None)
      continue
    out.append(menger(point_at(pts, cum, s - half), point_at(pts, cum, s), point_at(pts, cum, s + half)))
  return out


def plan_profile(xs, ys, stations=STATIONS_M, half=HALF_M):
  """The plan's curvature profile from its path in the car frame (x forward, y left), the car at 0."""
  pts = [(-half, 0.)] + [(float(x), float(y)) for x, y in zip(xs, ys)]
  return profile(pts, arc_lengths(pts), half, stations, half)


def fmt(prof):
  return ",".join("-" if k is None else f"{k:.4f}" for k in prof)


class Shadow:
  """The largest route-vs-plan gap through one maneuver at a time."""

  def __init__(self):
    self.key = None
    self.peak = None
    self.frames = 0

  def frame(self, key, info, route, plan, dist):
    """Add one frame of maneuver `key`; returns the record of the one it closed, else None."""
    rec = self.close() if key != self.key else None
    self.key = key
    self.frames += 1
    for st, r, p in zip(STATIONS_M, route, plan):
      if r is None or p is None:
        continue
      gap = abs(r - p)
      if self.peak is None or gap > self.peak["max_gap"]:
        self.peak = dict(info, max_gap=round(gap, 5), at_m=st, dist=round(dist, 1), route=fmt(route), plan=fmt(plan))
    return rec

  def close(self):
    """The record of the open maneuver if any frame compared, else None; the shadow is empty after."""
    rec = dict(self.peak, frames=self.frames) if self.peak is not None else None
    self.key, self.peak, self.frames = None, None, 0
    return rec


def _publish(rec):
  try:
    from openpilot.sunnypilot.canopy import bus as canopy_bus
    canopy_bus.bus().publish(BUS_TOPIC, rec)
  except Exception:
    pass  # telemetry only
