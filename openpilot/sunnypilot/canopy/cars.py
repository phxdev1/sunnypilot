"""The cars the model can see, as places on the ground, for the head unit's map.

Pure: no messaging, no params, stdlib only. hudd calls this on its frame loop and puts the answer on
the bus (topic "cars"); the map draws one box or mesh per entry. Display only: nothing here drives.

Absolute positions, not camera pixels, because the car already knows where it is: the lead's forward
and lateral offsets in the ego frame plus the car's own fix and bearing are enough, and the page never
has to project a camera frame or guess a calibration.
"""
import math

MS_TO_MPH = 2.23694
MAX_N = 3            # the map shows the three nearest; more than that is clutter at car scale
MAX_AHEAD_M = 120.0  # beyond this the model's lead is a guess, not a car
MAX_SIDE_M = 12.0    # wider than a few lanes is not a car in this lane


def car_positions(leads, lat, lon, hdg_deg, max_n=MAX_N):
  """leads as (x forward, y right, v_lead m/s) in the ego frame, to [{id, lat, lon, hdg, mph, kind}].

  A car keeps the ego's heading: seen from behind there is no way to tell where it is pointed, and in
  traffic it is pointed the same way we are. Anything outside the sane window is dropped, not clamped.
  """
  keep = [(x, y, v) for (x, y, v) in leads
          if 0.0 < x <= MAX_AHEAD_M and abs(y) <= MAX_SIDE_M][:max_n]
  h = math.radians(hdg_deg)
  cos_lat = math.cos(math.radians(lat))
  out = []
  for i, (x, y, v) in enumerate(keep):
    dn = x * math.cos(h) + y * math.sin(h)
    de = x * math.sin(h) - y * math.cos(h)
    out.append({"id": str(i),
                "lat": round(lat + dn / 111320.0, 6),
                "lon": round(lon + de / (111320.0 * cos_lat), 6),
                "hdg": round(float(hdg_deg) % 360.0, 1),
                "mph": round(max(0.0, float(v)) * MS_TO_MPH, 1),
                "kind": "car"})
  return out


def with_body(cars, leads, lead_drel, lead_yrel, kind, conf=0.0, within=3.0):
  """Tag the car that is the classified lead with its body type (sedan, suv, pickup, van, ...).

  The classifier works on the lead's crop only, so the kind belongs to whichever car sits where the
  radar lead is. No match within `within` metres leaves every car generic, which is honest.
  """
  if not kind or kind == "unknown" or not cars:
    return cars
  k = {"semi": "truck"}.get(str(kind), str(kind))
  best, bd = None, within
  for c, (x, y, _v) in zip(cars, leads):
    d = math.hypot(x - lead_drel, y - lead_yrel)
    if d < bd:
      bd, best = d, c
  if best is not None:
    best["kind"] = k[:12]
    best["conf"] = round(float(conf or 0.0), 2)
  return cars
